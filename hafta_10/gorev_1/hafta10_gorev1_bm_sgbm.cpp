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

cv::Mat colorizeDisp(const cv::Mat& disp32) {
    double mn = 0.0, mx = 1.0;
    cv::minMaxLoc(disp32, &mn, &mx);
    cv::Mat u8, out;
    if (mx > mn) {
        disp32.convertTo(u8, CV_8U, 255.0 / (mx - mn), -mn * 255.0 / (mx - mn));
    } else {
        u8 = cv::Mat::zeros(disp32.size(), CV_8U);
    }
    cv::applyColorMap(u8, out, cv::COLORMAP_TURBO);
    return out;
}

bool loadTsukuba13(cv::Mat& img1, cv::Mat& img3, std::string& info) {
    std::vector<fs::path> imgs;
    for (const auto& p : fs::recursive_directory_iterator("/content/tsukuba_data")) {
        if (!p.is_regular_file()) continue;
        std::string ext = p.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".ppm" || ext == ".pgm" || ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
            imgs.push_back(p.path());
        }
    }
    std::sort(imgs.begin(), imgs.end());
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
    const int blockSize = 9;

    // 1) StereoBM
    auto bm = cv::StereoBM::create(numDisp, blockSize);
    cv::Mat dBM16, dBM;
    bm->compute(img1, img3, dBM16);
    dBM16.convertTo(dBM, CV_32F, 1.0 / 16.0);
    cv::Mat bmColor = colorizeDisp(dBM);
    cv::imwrite("/content/w10_gorev1_out/gorev1_stereobm.png", bmColor);

    // 2) StereoSGBM
    auto sgbm = cv::StereoSGBM::create(
        0, numDisp, blockSize,
        8 * blockSize * blockSize,
        32 * blockSize * blockSize);
    cv::Mat dSGBM16, dSGBM;
    sgbm->compute(img1, img3, dSGBM16);
    dSGBM16.convertTo(dSGBM, CV_32F, 1.0 / 16.0);
    cv::Mat sgbmColor = colorizeDisp(dSGBM);
    cv::imwrite("/content/w10_gorev1_out/gorev1_stereosgbm.png", sgbmColor);

    std::cout << "[Gorev 1] Tamam (" << info << ")\n";
    return 0;
}
