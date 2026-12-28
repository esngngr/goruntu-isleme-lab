#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Ortak parametre imzasi (Gorev 3: fonksiyon pointer)
using MetricFn = double (*)(const cv::Mat& left, const cv::Mat& right,
                          int cx, int cy, int d, int half);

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

double metricSAD(const cv::Mat& left, const cv::Mat& right, int cx, int cy, int d, int half) {
    double sum = 0.0;
    for (int dy = -half; dy <= half; ++dy) {
        const uchar* pL = left.ptr<uchar>(cy + dy);
        const uchar* pR = right.ptr<uchar>(cy + dy);
        for (int dx = -half; dx <= half; ++dx) {
            sum += std::abs(static_cast<int>(pL[cx + dx]) - static_cast<int>(pR[cx - d + dx]));
        }
    }
    return sum;
}

double metricSSD(const cv::Mat& left, const cv::Mat& right, int cx, int cy, int d, int half) {
    double sum = 0.0;
    for (int dy = -half; dy <= half; ++dy) {
        const uchar* pL = left.ptr<uchar>(cy + dy);
        const uchar* pR = right.ptr<uchar>(cy + dy);
        for (int dx = -half; dx <= half; ++dx) {
            int diff = static_cast<int>(pL[cx + dx]) - static_cast<int>(pR[cx - d + dx]);
            sum += static_cast<double>(diff * diff);
        }
    }
    return sum;
}

double metricZNCC(const cv::Mat& left, const cv::Mat& right, int cx, int cy, int d, int half) {
    const int n = (2 * half + 1) * (2 * half + 1);
    double meanL = 0.0, meanR = 0.0;
    for (int dy = -half; dy <= half; ++dy) {
        const uchar* pL = left.ptr<uchar>(cy + dy);
        const uchar* pR = right.ptr<uchar>(cy + dy);
        for (int dx = -half; dx <= half; ++dx) {
            meanL += pL[cx + dx];
            meanR += pR[cx - d + dx];
        }
    }
    meanL /= n;
    meanR /= n;

    double num = 0.0, varL = 0.0, varR = 0.0;
    for (int dy = -half; dy <= half; ++dy) {
        const uchar* pL = left.ptr<uchar>(cy + dy);
        const uchar* pR = right.ptr<uchar>(cy + dy);
        for (int dx = -half; dx <= half; ++dx) {
            double a = pL[cx + dx] - meanL;
            double b = pR[cx - d + dx] - meanR;
            num += a * b;
            varL += a * a;
            varR += b * b;
        }
    }
    double denom = std::sqrt(varL * varR);
    if (denom < 1e-6) return 1.0;
    return 1.0 - (num / denom);  // Dusuk maliyet = yuksek benzerlik
}

cv::Mat computeWithMetric(const cv::Mat& left, const cv::Mat& right,
                          int blockSize, int maxDisp, MetricFn fn) {
    const int half = blockSize / 2;
    cv::Mat disp = cv::Mat::zeros(left.rows, left.cols, CV_32F);

    for (int y = half; y < left.rows - half; ++y) {
        for (int x = half + maxDisp; x < left.cols - half; ++x) {
            double bestCost = 1e30;
            double secondCost = 1e30;
            int bestD = 0;

            for (int d = 0; d <= maxDisp; ++d) {
                double c = fn(left, right, x, y, d, half);
                if (c < bestCost) {
                    secondCost = bestCost;
                    bestCost = c;
                    bestD = d;
                } else if (c < secondCost) {
                    secondCost = c;
                }
            }
            bool uniqueEnough = (secondCost <= 1e29) &&
                                (bestCost <= secondCost * 0.94 || bestD == 0);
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
    if (validCount == 0) return cv::Mat::zeros(disp32.size(), CV_8UC3);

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

cv::Mat addLabel(const cv::Mat& src, const std::string& label) {
    cv::Mat out = src.clone();
    cv::rectangle(out, cv::Rect(0, 0, out.cols, 26), cv::Scalar(15, 15, 18), -1);
    cv::putText(out, label, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX,
                0.55, cv::Scalar(240, 240, 240), 1);
    return out;
}

}  // namespace

int main() {
    cv::Mat img1, img3;
    fs::path p1, p3;
    if (!loadTsukuba13(img1, img3, p1, p3)) {
        std::cerr << "[HATA] Tsukuba 1. ve 3. resimler yuklenemedi.\n";
        return 1;
    }

    struct MetricEntry {
        const char* tag;
        MetricFn fn;
    };

    MetricEntry entries[] = {
        {"sad",  &metricSAD},
        {"ssd",  &metricSSD},
        {"zncc", &metricZNCC},
    };

    const int blockSize = 9;
    const int maxDisp = 48;

    std::ofstream report("/content/w10_gorev3_out/sure_karsilastirma.txt");
    report << "Gorseller: " << p1.filename() << " ve " << p3.filename() << "\n";

    std::vector<cv::Mat> panels;
    for (const auto& entry : entries) {
        MetricFn activePtr = entry.fn;
        auto t0 = std::chrono::steady_clock::now();
        cv::Mat disp = computeWithMetric(img1, img3, blockSize, maxDisp, activePtr);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        cv::Mat colored = colorizeValidDisp(disp);
        std::string outPath = std::string("/content/w10_gorev3_out/gorev3_") + entry.tag + ".png";
        cv::imwrite(outPath, colored);

        std::string upper(entry.tag);
        std::transform(upper.begin(), upper.end(), upper.begin(), ::toupper);
        report << upper << ": " << ms << " ms\n";
        std::cout << "[Gorev 3] " << upper << " -> " << ms << " ms\n";
        panels.push_back(addLabel(colored, upper));
    }
    report.close();

    cv::Mat grid;
    cv::hconcat(panels, grid);
    cv::imwrite("/content/w10_gorev3_out/gorev3_karsilastirma.png", grid);
    return 0;
}
