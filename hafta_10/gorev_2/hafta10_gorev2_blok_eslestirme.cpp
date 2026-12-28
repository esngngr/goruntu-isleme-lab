#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool loadTsukuba13(cv::Mat& img1, cv::Mat& img3, fs::path& p1, fs::path& p3) {
    std::vector<fs::path> imgs;
    for (const auto& p : fs::recursive_directory_iterator("/content/tsukuba_data")) {
        if (!p.is_regular_file()) continue;
        std::string ext = p.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".ppm" || ext == ".pgm" || ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
            std::string lower = p.path().filename().string();
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            if (lower.find("disp") != std::string::npos || lower.find("gt") != std::string::npos) {
                continue;
            }
            imgs.push_back(p.path());
        }
    }
    std::sort(imgs.begin(), imgs.end());
    if (imgs.size() < 3) return false;

    p1 = imgs[0];
    p3 = imgs[2];
    img1 = cv::imread(p1.string(), cv::IMREAD_GRAYSCALE);
    img3 = cv::imread(p3.string(), cv::IMREAD_GRAYSCALE);
    if (img1.empty() || img3.empty()) return false;
    if (img3.size() != img1.size()) cv::resize(img3, img3, img1.size());
    return true;
}

// StereoBM kullanmadan SAD tabanli blok eslestirme
cv::Mat computeBlockMatchingDisparity(const cv::Mat& left, const cv::Mat& right,
                                      int blockSize, int maxDisp) {
    const int half = blockSize / 2;
    cv::Mat disp = cv::Mat::zeros(left.rows, left.cols, CV_32F);

    for (int y = half; y < left.rows - half; ++y) {
        for (int x = half + maxDisp; x < left.cols - half; ++x) {
            double bestCost = 1e30;
            double secondCost = 1e30;
            int bestD = 0;

            for (int d = 0; d <= maxDisp; ++d) {
                double sad = 0.0;
                for (int dy = -half; dy <= half; ++dy) {
                    const uchar* pL = left.ptr<uchar>(y + dy);
                    const uchar* pR = right.ptr<uchar>(y + dy);
                    for (int dx = -half; dx <= half; ++dx) {
                        sad += std::abs(static_cast<int>(pL[x + dx]) -
                                        static_cast<int>(pR[x - d + dx]));
                    }
                }
                if (sad < bestCost) {
                    secondCost = bestCost;
                    bestCost = sad;
                    bestD = d;
                } else if (sad < secondCost) {
                    secondCost = sad;
                }
            }

            // Zayif / kararsiz eslesmeleri ele
            bool uniqueEnough = (secondCost <= 1e29) &&
                                (bestCost <= secondCost * 0.92 || bestD == 0);
            if (bestD > 0 && uniqueEnough) {
                disp.at<float>(y, x) = static_cast<float>(bestD);
            }
        }
    }
    return disp;
}

cv::Mat colorizeValidDisp(const cv::Mat& disp32) {
    cv::Mat validMask = (disp32 > 0.0f);
    int validCount = cv::countNonZero(validMask);
    std::cout << "Gecerli (disp > 0) piksel sayisi: " << validCount
              << " / " << (disp32.rows * disp32.cols) << "\n";

    if (validCount == 0) {
        return cv::Mat::zeros(disp32.size(), CV_8UC3);
    }

    std::vector<float> vals;
    vals.reserve(validCount);
    for (int y = 0; y < disp32.rows; ++y) {
        const float* row = disp32.ptr<float>(y);
        for (int x = 0; x < disp32.cols; ++x) {
            if (row[x] > 0.0f) vals.push_back(row[x]);
        }
    }
    std::sort(vals.begin(), vals.end());
    float lo = vals[static_cast<size_t>(vals.size() * 0.02)];
    float hi = vals[static_cast<size_t>(vals.size() * 0.98)];
    if (hi <= lo) { lo = vals.front(); hi = vals.back(); }

    cv::Mat clipped;
    disp32.copyTo(clipped);
    clipped.setTo(lo, disp32 < lo);
    clipped.setTo(hi, disp32 > hi);

    cv::Mat u8 = cv::Mat::zeros(disp32.size(), CV_8U);
    double scale = (hi > lo) ? (255.0 / (hi - lo)) : 0.0;
    clipped.convertTo(u8, CV_8U, scale, -lo * scale);
    u8.setTo(0, ~validMask);

    cv::Mat colored;
    cv::applyColorMap(u8, colored, cv::COLORMAP_JET);
    colored.setTo(cv::Vec3b(0, 0, 0), ~validMask);
    return colored;
}

}  // namespace

int main() {
    cv::Mat img1, img3;
    fs::path p1, p3;
    if (!loadTsukuba13(img1, img3, p1, p3)) {
        std::cerr << "[HATA] Tsukuba 1. ve 3. resimler yuklenemedi.\n";
        return 1;
    }

    const int blockSize = 9;
    const int maxDisp = 48;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat disp = computeBlockMatchingDisparity(img1, img3, blockSize, maxDisp);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    cv::Mat dispColor = colorizeValidDisp(disp);
    cv::imwrite("/content/w10_gorev2_out/gorev2_blok_eslestirme.png", dispColor);

    cv::Mat img1Color;
    cv::cvtColor(img1, img1Color, cv::COLOR_GRAY2BGR);
    cv::Mat sideBySide;
    cv::hconcat(img1Color, dispColor, sideBySide);
    cv::imwrite("/content/w10_gorev2_out/gorev2_karsilastirma.png", sideBySide);

    std::cout << "[Gorev 2] Tamam (" << p1.filename() << " ve " << p3.filename()
              << ", sure: " << ms << " ms)\n";
    return 0;
}
