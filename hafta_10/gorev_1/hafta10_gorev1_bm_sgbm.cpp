#include <algorithm>
#include <filesystem>
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

cv::Mat colorizeValidDisp(const cv::Mat& disp32) {
    cv::Mat validMask = (disp32 > 0.0f);
    int validCount = cv::countNonZero(validMask);
    std::cout << "Gecerli (disp > 0) piksel sayisi: " << validCount
              << " / " << (disp32.rows * disp32.cols) << "\n";

    if (validCount == 0) {
        return cv::Mat::zeros(disp32.size(), CV_8UC3);
    }

    // Aykiri sicramalari (percentile yerine 1-99% araligini) kirpmak icin sirala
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
    colored.setTo(cv::Vec3b(0, 0, 0), ~validMask);  // gecersiz pikseller siyah
    return colored;
}

bool loadTsukuba13(cv::Mat& img1, cv::Mat& img3, std::string& info) {
    std::vector<fs::path> imgs;
    for (const auto& p : fs::recursive_directory_iterator("/content/tsukuba_data")) {
        if (!p.is_regular_file()) continue;
        std::string ext = p.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".ppm" || ext == ".pgm" || ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
            std::string name = p.path().filename().string();
            std::string lower = name;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            if (lower.find("disp") != std::string::npos || lower.find("gt") != std::string::npos) {
                continue;
            }
            imgs.push_back(p.path());
        }
    }
    std::sort(imgs.begin(), imgs.end());
    std::cout << "Bulunan Tsukuba kareleri (" << imgs.size() << "):\n";
    for (size_t i = 0; i < imgs.size(); ++i) {
        std::cout << "  [" << i << "] " << imgs[i].string() << "\n";
    }
    if (imgs.size() < 3) return false;

    img1 = cv::imread(imgs[0].string(), cv::IMREAD_GRAYSCALE);
    img3 = cv::imread(imgs[2].string(), cv::IMREAD_GRAYSCALE);
    if (img1.empty() || img3.empty()) return false;
    if (img3.size() != img1.size()) cv::resize(img3, img3, img1.size());
    info = imgs[0].filename().string() + " ve " + imgs[2].filename().string();
    return true;
}

}  // namespace

int main() {
    cv::Mat img1, img3;
    std::string info;
    if (!loadTsukuba13(img1, img3, info)) {
        std::cerr << "[HATA] Tsukuba 1. ve 3. resimler yuklenemedi.\n";
        return 1;
    }

    const int numDisp = 64;
    const int blockSize = 11;

    // 1) StereoBM
    auto bm = cv::StereoBM::create(numDisp, blockSize);
    bm->setMinDisparity(0);
    bm->setTextureThreshold(10);
    bm->setUniquenessRatio(10);
    bm->setSpeckleWindowSize(50);
    bm->setSpeckleRange(16);

    cv::Mat dBM16, dBM;
    bm->compute(img1, img3, dBM16);
    dBM16.convertTo(dBM, CV_32F, 1.0 / 16.0);
    cv::imwrite("/content/w10_gorev1_out/gorev1_stereobm.png", colorizeValidDisp(dBM));

    // 2) StereoSGBM
    auto sgbm = cv::StereoSGBM::create(
        0, numDisp, blockSize,
        8 * blockSize * blockSize,
        32 * blockSize * blockSize,
        1, 63, 10, 100, 32, cv::StereoSGBM::MODE_SGBM_3WAY);
    cv::Mat dSGBM16, dSGBM;
    sgbm->compute(img1, img3, dSGBM16);
    dSGBM16.convertTo(dSGBM, CV_32F, 1.0 / 16.0);
    cv::imwrite("/content/w10_gorev1_out/gorev1_stereosgbm.png", colorizeValidDisp(dSGBM));

    // Yan yana karsilastirma gorseli de uret
    cv::Mat bmImg = cv::imread("/content/w10_gorev1_out/gorev1_stereobm.png");
    cv::Mat sgbmImg = cv::imread("/content/w10_gorev1_out/gorev1_stereosgbm.png");
    cv::Mat sideBySide;
    cv::hconcat(bmImg, sgbmImg, sideBySide);
    cv::imwrite("/content/w10_gorev1_out/gorev1_karsilastirma.png", sideBySide);

    std::cout << "[Gorev 1] Tamam (" << info << ")\n";
    return 0;
}
