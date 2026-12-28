#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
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

cv::Mat colorizeSparseDisp(const cv::Mat& disp32, const cv::Mat& mask) {
    int count = cv::countNonZero(mask);
    if (count == 0) return cv::Mat::zeros(disp32.size(), CV_8UC3);

    std::vector<float> vals;
    vals.reserve(count);
    for (int y = 0; y < disp32.rows; ++y) {
        const float* dRow = disp32.ptr<float>(y);
        const uchar* mRow = mask.ptr<uchar>(y);
        for (int x = 0; x < disp32.cols; ++x) {
            if (mRow[x] > 0 && dRow[x] > 0.0f) vals.push_back(dRow[x]);
        }
    }
    if (vals.empty()) return cv::Mat::zeros(disp32.size(), CV_8UC3);

    std::sort(vals.begin(), vals.end());
    float lo = vals[static_cast<size_t>(vals.size() * 0.02)];
    float hi = vals[static_cast<size_t>(vals.size() * 0.98)];
    if (hi <= lo) { lo = vals.front(); hi = vals.back(); }

    cv::Mat u8 = cv::Mat::zeros(disp32.size(), CV_8U);
    for (int y = 0; y < disp32.rows; ++y) {
        const float* dRow = disp32.ptr<float>(y);
        const uchar* mRow = mask.ptr<uchar>(y);
        uchar* oRow = u8.ptr<uchar>(y);
        for (int x = 0; x < disp32.cols; ++x) {
            if (mRow[x] > 0 && dRow[x] > 0.0f) {
                float v = std::clamp(dRow[x], lo, hi);
                float norm = (hi > lo) ? ((v - lo) / (hi - lo)) : 0.0f;
                oRow[x] = static_cast<uchar>(std::round(norm * 255.0f));
            }
        }
    }

    cv::Mat colored;
    cv::applyColorMap(u8, colored, cv::COLORMAP_JET);
    colored.setTo(cv::Vec3b(0, 0, 0), ~mask);
    return colored;
}

cv::Mat addLabel(const cv::Mat& src, const std::string& label) {
    cv::Mat out = src.clone();
    if (out.channels() == 1) cv::cvtColor(out, out, cv::COLOR_GRAY2BGR);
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
    const int half = blockSize / 2;
    const int maxDisp = 48;

    // 1) Kenar tespiti (Canny)
    cv::Mat edges;
    cv::Canny(img1, edges, 60.0, 150.0);

    // 2) Seyrek (sadece kenar pikselleri) stereo fark haritasi
    cv::Mat dispSparse = cv::Mat::zeros(img1.rows, img1.cols, CV_32F);
    cv::Mat validMask = cv::Mat::zeros(img1.rows, img1.cols, CV_8U);

    auto t0 = std::chrono::steady_clock::now();
    int edgePixels = 0;
    for (int y = half; y < img1.rows - half; ++y) {
        const uchar* eRow = edges.ptr<uchar>(y);
        for (int x = half + maxDisp; x < img1.cols - half; ++x) {
            if (eRow[x] == 0) continue;
            ++edgePixels;

            double bestCost = 1e30;
            double secondCost = 1e30;
            int bestD = 0;

            for (int d = 0; d <= maxDisp; ++d) {
                double sad = 0.0;
                for (int dy = -half; dy <= half; ++dy) {
                    const uchar* pL = img1.ptr<uchar>(y + dy);
                    const uchar* pR = img3.ptr<uchar>(y + dy);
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

            if (bestD > 0 && bestCost <= secondCost * 0.95) {
                dispSparse.at<float>(y, x) = static_cast<float>(bestD);
                validMask.at<uchar>(y, x) = 255;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sparseMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 3) Kiyas icin yogun (dense) blok eslestirme suresi
    cv::Mat dispDense = cv::Mat::zeros(img1.rows, img1.cols, CV_32F);
    auto d0 = std::chrono::steady_clock::now();
    for (int y = half; y < img1.rows - half; ++y) {
        for (int x = half + maxDisp; x < img1.cols - half; ++x) {
            double bestCost = 1e30;
            int bestD = 0;
            for (int d = 0; d <= maxDisp; ++d) {
                double sad = 0.0;
                for (int dy = -half; dy <= half; ++dy) {
                    const uchar* pL = img1.ptr<uchar>(y + dy);
                    const uchar* pR = img3.ptr<uchar>(y + dy);
                    for (int dx = -half; dx <= half; ++dx) {
                        sad += std::abs(static_cast<int>(pL[x + dx]) -
                                        static_cast<int>(pR[x - d + dx]));
                    }
                }
                if (sad < bestCost) {
                    bestCost = sad;
                    bestD = d;
                }
            }
            dispDense.at<float>(y, x) = static_cast<float>(bestD);
        }
    }
    auto d1 = std::chrono::steady_clock::now();
    double denseMs = std::chrono::duration<double, std::milli>(d1 - d0).count();

    int totalPixels = img1.rows * img1.cols;
    int matchedEdges = cv::countNonZero(validMask);
    double densityPct = 100.0 * static_cast<double>(edgePixels) / totalPixels;

    // Kenar piksellerinde seyrek vs yogun ortalama mutlak fark (MAE)
    double absDiffSum = 0.0;
    for (int y = 0; y < img1.rows; ++y) {
        const float* sRow = dispSparse.ptr<float>(y);
        const float* dnRow = dispDense.ptr<float>(y);
        const uchar* mRow = validMask.ptr<uchar>(y);
        for (int x = 0; x < img1.cols; ++x) {
            if (mRow[x] > 0) absDiffSum += std::abs(sRow[x] - dnRow[x]);
        }
    }
    double maeEdges = (matchedEdges > 0) ? (absDiffSum / matchedEdges) : 0.0;

    cv::Mat sparseColor = colorizeSparseDisp(dispSparse, validMask);
    cv::imwrite("/content/w10_gorev5_out/gorev5_kenarlar.png", edges);
    cv::imwrite("/content/w10_gorev5_out/gorev5_seyrek_fark.png", sparseColor);

    cv::Mat grid;
    cv::hconcat(addLabel(edges, "Canny Kenarlar"),
                addLabel(sparseColor, "Seyrek Stereo Fark"), grid);
    cv::imwrite("/content/w10_gorev5_out/gorev5_karsilastirma.png", grid);

    std::ofstream log("/content/w10_gorev5_out/kiyas_raporu.txt");
    log << std::fixed << std::setprecision(2);
    log << "Gorseller: " << p1.filename() << " ve " << p3.filename() << "\n";
    log << "Kenar piksel sayisi: " << edgePixels << " / " << totalPixels
        << " (" << densityPct << "%)\n";
    log << "Eslenen kenar pikseli: " << matchedEdges << "\n";
    log << "Seyrek stereo suresi: " << sparseMs << " ms\n";
    log << "Yogun (dense) blok eslestirme suresi: " << denseMs << " ms\n";
    log << "Hizlanma carpani (Dense / Sparse): "
        << (sparseMs > 0.0 ? denseMs / sparseMs : 0.0) << "x\n";
    log << "Kenarlarda MAE (Seyrek vs Yogun): " << maeEdges << " px\n";
    log.close();

    std::ifstream in("/content/w10_gorev5_out/kiyas_raporu.txt");
    std::cout << in.rdbuf();
    return 0;
}
