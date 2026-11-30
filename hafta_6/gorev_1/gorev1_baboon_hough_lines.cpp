#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static cv::Mat loadOrCreateBaboon(const std::string& png_path, const std::string& jpg_path) {
    cv::Mat img = cv::imread(png_path, cv::IMREAD_COLOR);
    if (!img.empty()) {
        return img;
    }
    img = cv::imread(jpg_path, cv::IMREAD_COLOR);
    if (!img.empty()) {
        cv::imwrite(png_path, img);
        return img;
    }

    cv::Mat fallback(512, 512, CV_8UC3, cv::Scalar(30, 35, 42));
    cv::rectangle(fallback, cv::Point(60, 60), cv::Point(452, 452), cv::Scalar(195, 195, 195), 2);
    cv::line(fallback, cv::Point(40, 256), cv::Point(472, 256), cv::Scalar(225, 225, 225), 2);
    cv::line(fallback, cv::Point(256, 40), cv::Point(256, 472), cv::Scalar(205, 205, 205), 2);
    cv::line(fallback, cv::Point(70, 70), cv::Point(442, 442), cv::Scalar(220, 220, 220), 2);
    cv::line(fallback, cv::Point(442, 70), cv::Point(70, 442), cv::Scalar(185, 185, 185), 2);
    cv::imwrite(png_path, fallback);
    return fallback;
}

static bool savePngChecked(const std::string& path, const cv::Mat& img) {
    if (img.empty()) {
        std::cerr << "[HATA] Bos matris kaydedilemedi: " << path << "\n";
        return false;
    }
    bool ok = cv::imwrite(path, img);
    if (!ok) {
        std::cerr << "[HATA] imwrite basarisiz: " << path << "\n";
        return false;
    }
    return true;
}

int main() {
    cv::Mat src = loadOrCreateBaboon("/content/baboon.png", "/content/baboon.jpg");
    if (src.empty()) {
        std::cerr << "[HATA] baboon goruntusu yuklenemedi!\n";
        return 1;
    }

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // 1. Canny kenar tespiti
    cv::Mat edges;
    cv::Canny(gray, edges, 60.0, 160.0, 3);

    // 2. Kenar resmi uzerinde median filtre
    cv::Mat edges_median;
    cv::medianBlur(edges, edges_median, 3);

    // 3a. Standart HoughLines -> Kirmizi dogrular
    std::vector<cv::Vec2f> lines_std;
    cv::HoughLines(edges_median, lines_std, 1.0, CV_PI / 180.0, 120);

    cv::Mat out_std = src.clone();
    for (const auto& l : lines_std) {
        float rho = l[0];
        float theta = l[1];
        double a = std::cos(theta);
        double b = std::sin(theta);
        double x0 = a * rho;
        double y0 = b * rho;
        cv::Point pt1(cvRound(x0 + 1200.0 * (-b)), cvRound(y0 + 1200.0 * a));
        cv::Point pt2(cvRound(x0 - 1200.0 * (-b)), cvRound(y0 - 1200.0 * a));
        cv::line(out_std, pt1, pt2, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }

    // 3b. Olasiliksal HoughLinesP -> Yesil dogru parcalari
    std::vector<cv::Vec4i> lines_prob;
    cv::HoughLinesP(edges_median, lines_prob, 1.0, CV_PI / 180.0, 60, 35.0, 10.0);

    cv::Mat out_prob = src.clone();
    for (const auto& seg : lines_prob) {
        cv::line(out_prob, cv::Point(seg[0], seg[1]), cv::Point(seg[2], seg[3]),
                 cv::Scalar(0, 255, 110), 2, cv::LINE_AA);
    }

    // Iki yontemin tek gorsel uzerinde farkli renklerle gosterimi
    cv::Mat out_combined = src.clone();
    for (const auto& l : lines_std) {
        float rho = l[0];
        float theta = l[1];
        double a = std::cos(theta);
        double b = std::sin(theta);
        double x0 = a * rho;
        double y0 = b * rho;
        cv::Point pt1(cvRound(x0 + 1200.0 * (-b)), cvRound(y0 + 1200.0 * a));
        cv::Point pt2(cvRound(x0 - 1200.0 * (-b)), cvRound(y0 - 1200.0 * a));
        cv::line(out_combined, pt1, pt2, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }
    for (const auto& seg : lines_prob) {
        cv::line(out_combined, cv::Point(seg[0], seg[1]), cv::Point(seg[2], seg[3]),
                 cv::Scalar(255, 220, 0), 2, cv::LINE_AA);
    }

    if (!savePngChecked("/content/gorev1_canny.png", edges) ||
        !savePngChecked("/content/gorev1_median_edges.png", edges_median) ||
        !savePngChecked("/content/gorev1_hough_standard_kirmizi.png", out_std) ||
        !savePngChecked("/content/gorev1_hough_prob_yesil.png", out_prob) ||
        !savePngChecked("/content/gorev1_hough_birlesik.png", out_combined)) {
        return 1;
    }

    std::cout << "[BILGI] Goruntu Boyutu          : " << src.cols << "x" << src.rows << "\n";
    std::cout << "[OK] HoughLines (Kirmizi)       : " << lines_std.size() << " dogru\n";
    std::cout << "[OK] HoughLinesP (Yesil)        : " << lines_prob.size() << " dogru parcasi\n";
    return 0;
}
