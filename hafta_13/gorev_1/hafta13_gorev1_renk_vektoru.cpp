#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace {

std::vector<float> extractColorHistVector(const cv::Mat& roiBgr,
                                          int binsPerChannel,
                                          cv::Mat& outHistMat) {
    cv::Mat hsv;
    cv::cvtColor(roiBgr, hsv, cv::COLOR_BGR2HSV);

    const int histSize[] = {binsPerChannel, binsPerChannel, binsPerChannel};
    const float hRange[] = {0.0f, 180.0f};
    const float sRange[] = {0.0f, 256.0f};
    const float vRange[] = {0.0f, 256.0f};
    const float* ranges[] = {hRange, sRange, vRange};
    const int channels[] = {0, 1, 2};

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);
    cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L1);
    outHistMat = hist.clone();

    std::vector<float> vec;
    vec.reserve(static_cast<size_t>(hist.total()));
    const float* p = hist.ptr<float>();
    for (size_t i = 0; i < hist.total(); ++i) {
        vec.push_back(p[i]);
    }
    return vec;
}

cv::Mat buildHueBar(const cv::Mat& roiBgr) {
    cv::Mat hsv, hHist;
    cv::cvtColor(roiBgr, hsv, cv::COLOR_BGR2HSV);
    const int histSize[] = {36};
    const float hRange[] = {0.0f, 180.0f};
    const float* ranges[] = {hRange};
    const int channels[] = {0};
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hHist, 1, histSize, ranges, true, false);
    cv::normalize(hHist, hHist, 0.0, 1.0, cv::NORM_MINMAX);

    const int W = 540, H = 220;
    cv::Mat canvas(H, W, CV_8UC3, cv::Scalar(24, 24, 28));
    double bw = static_cast<double>(W) / 36.0;

    for (int i = 0; i < 36; ++i) {
        float val = hHist.at<float>(i);
        int bh = static_cast<int>(val * (H - 55));
        int x0 = static_cast<int>(i * bw);
        int x1 = static_cast<int>((i + 1) * bw) - 1;
        cv::Mat chip(1, 1, CV_8UC3, cv::Scalar(static_cast<uchar>(i * 5), 220, 220));
        cv::cvtColor(chip, chip, cv::COLOR_HSV2BGR);
        cv::Scalar col(chip.at<cv::Vec3b>(0, 0)[0],
                     chip.at<cv::Vec3b>(0, 0)[1],
                     chip.at<cv::Vec3b>(0, 0)[2]);
        cv::rectangle(canvas, cv::Point(x0, H - 25 - bh), cv::Point(x1, H - 25), col, -1);
    }
    cv::putText(canvas, "ROI_A HSV Hue Histogram (36-bin)", cv::Point(14, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(245, 245, 245), 2);
    return canvas;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string imgPath = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w13_gorev1_out";

    cv::Mat bgr = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << imgPath << "\n";
        return 1;
    }

    const int w = bgr.cols;
    const int h = bgr.rows;
    const int rw = std::max(64, static_cast<int>(w * 0.24));
    const int rh = std::max(64, static_cast<int>(h * 0.34));
    cv::Rect roiA(static_cast<int>(w * 0.04), static_cast<int>(h * 0.28), rw, rh);
    roiA &= cv::Rect(0, 0, w, h);

    cv::Mat roiCrop = bgr(roiA).clone();
    cv::Mat histMat;
    std::vector<float> vec = extractColorHistVector(roiCrop, 8, histMat);

    double sumVal = 0.0;
    for (float v : vec) sumVal += v;

    std::ofstream csv(outDir + "/gorev1_color_hist_vec.csv");
    for (size_t i = 0; i < vec.size(); ++i) {
        if (i > 0) csv << ",";
        csv << std::setprecision(6) << vec[i];
    }
    csv << "\n";
    csv.close();

    std::ofstream rep(outDir + "/gorev1_rapor.txt");
    rep << "Girdi: " << imgPath << " (" << w << "x" << h << ")\n"
        << "ROI_A: x=" << roiA.x << ", y=" << roiA.y << ", w=" << roiA.width << ", h=" << roiA.height << "\n"
        << "Vektor boyutu (8x8x8 HSV): " << vec.size() << "\n"
        << "L1 toplami: " << std::fixed << std::setprecision(6) << sumVal << "\n";
    rep.close();

    cv::Mat vis = bgr.clone();
    cv::rectangle(vis, roiA, cv::Scalar(0, 255, 120), 3);
    cv::putText(vis, "ROI_A", cv::Point(roiA.x, std::max(24, roiA.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 120), 2);

    cv::imwrite(outDir + "/gorev1_roi.png", vis);
    cv::imwrite(outDir + "/gorev1_hue_hist.png", buildHueBar(roiCrop));

    std::cout << "[Gorev 1] vektor boyutu=" << vec.size()
              << " | L1 toplam=" << std::fixed << std::setprecision(4) << sumVal << "\n";
    return 0;
}
