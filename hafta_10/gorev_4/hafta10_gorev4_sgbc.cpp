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

float sadBlockCost(const cv::Mat& left, const cv::Mat& right,
                   int x, int y, int d, int half) {
    float sad = 0.0f;
    for (int dy = -half; dy <= half; ++dy) {
        const uchar* pL = left.ptr<uchar>(y + dy);
        const uchar* pR = right.ptr<uchar>(y + dy);
        for (int dx = -half; dx <= half; ++dx) {
            sad += static_cast<float>(std::abs(static_cast<int>(pL[x + dx]) -
                                              static_cast<int>(pR[x - d + dx])));
        }
    }
    return sad / static_cast<float>((2 * half + 1) * (2 * half + 1));
}

// 2 yonlu (soldan saga + sagdan sola) SGBC maliyet toplama
cv::Mat computeSGBC(const cv::Mat& left, const cv::Mat& right,
                    int blockSize, int maxDisp, float P1, float P2) {
    const int h = left.rows;
    const int w = left.cols;
    const int half = blockSize / 2;
    const int D = maxDisp + 1;

    cv::Mat disp = cv::Mat::zeros(h, w, CV_32F);
    std::vector<float> aggLR(static_cast<size_t>(w) * D, 0.0f);
    std::vector<float> aggRL(static_cast<size_t>(w) * D, 0.0f);

    for (int y = half; y < h - half; ++y) {
        std::vector<float> prev(D, 0.0f);
        std::vector<float> curr(D, 0.0f);

        // 1) Soldan saga tarama
        for (int x = half + maxDisp; x < w - half; ++x) {
            float minPrev = *std::min_element(prev.begin(), prev.end());
            for (int d = 0; d < D; ++d) {
                float dataCost = sadBlockCost(left, right, x, y, d, half);
                float bestPrev = prev[d];
                if (d > 0) bestPrev = std::min(bestPrev, prev[d - 1] + P1);
                if (d + 1 < D) bestPrev = std::min(bestPrev, prev[d + 1] + P1);
                bestPrev = std::min(bestPrev, minPrev + P2);
                curr[d] = dataCost + bestPrev - minPrev;
                aggLR[static_cast<size_t>(x) * D + d] = curr[d];
            }
            prev.swap(curr);
        }

        // 2) Sagdan sola tarama
        std::fill(prev.begin(), prev.end(), 0.0f);
        for (int x = w - half - 1; x >= half + maxDisp; --x) {
            float minPrev = *std::min_element(prev.begin(), prev.end());
            for (int d = 0; d < D; ++d) {
                float dataCost = sadBlockCost(left, right, x, y, d, half);
                float bestPrev = prev[d];
                if (d > 0) bestPrev = std::min(bestPrev, prev[d - 1] + P1);
                if (d + 1 < D) bestPrev = std::min(bestPrev, prev[d + 1] + P1);
                bestPrev = std::min(bestPrev, minPrev + P2);
                curr[d] = dataCost + bestPrev - minPrev;
                aggRL[static_cast<size_t>(x) * D + d] = curr[d];
            }
            prev.swap(curr);
        }

        // Toplam maliyetten en iyi disparity secimi
        for (int x = half + maxDisp; x < w - half; ++x) {
            float bestCost = 1e30f;
            int bestD = 0;
            for (int d = 0; d < D; ++d) {
                float total = 0.5f * (aggLR[static_cast<size_t>(x) * D + d] +
                                      aggRL[static_cast<size_t>(x) * D + d]);
                if (total < bestCost) {
                    bestCost = total;
                    bestD = d;
                }
            }
            if (bestD > 0) {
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

    const int blockSize = 9;
    const int maxDisp = 48;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dispLow = computeSGBC(img1, img3, blockSize, maxDisp, 4.0f, 16.0f);
    cv::Mat dispMid = computeSGBC(img1, img3, blockSize, maxDisp, 12.0f, 48.0f);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    cv::Mat cLow = colorizeValidDisp(dispLow);
    cv::Mat cMid = colorizeValidDisp(dispMid);

    cv::imwrite("/content/w10_gorev4_out/gorev4_sgbc.png", cMid);

    cv::Mat grid;
    cv::hconcat(addLabel(cLow, "SGBC P1=4, P2=16"),
                addLabel(cMid, "SGBC P1=12, P2=48"), grid);
    cv::imwrite("/content/w10_gorev4_out/gorev4_karsilastirma.png", grid);

    std::cout << "[Gorev 4] Tamam (" << p1.filename() << " ve " << p3.filename()
              << ", toplam sure: " << ms << " ms)\n";
    return 0;
}
