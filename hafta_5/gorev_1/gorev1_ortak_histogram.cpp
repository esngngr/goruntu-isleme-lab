#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <opencv2/opencv.hpp>

int main() {
    cv::Mat bgr = cv::imread("/content/baboon.png", cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "[HATA] /content/baboon.png bulunamadi!" << std::endl;
        return 1;
    }

    std::vector<cv::Mat> ch;
    cv::split(bgr, ch); // ch[0]=B, ch[1]=G, ch[2]=R

    const int histSize = 256;
    float range[] = {0.0f, 256.0f};
    const float* histRange = {range};

    cv::Mat hist_b, hist_g, hist_r;

    cv::TickMeter tm;
    tm.start();
    cv::calcHist(&ch[0], 1, nullptr, cv::Mat(), hist_b, 1, &histSize, &histRange, true, false);
    cv::calcHist(&ch[1], 1, nullptr, cv::Mat(), hist_g, 1, &histSize, &histRange, true, false);
    cv::calcHist(&ch[2], 1, nullptr, cv::Mat(), hist_r, 1, &histSize, &histRange, true, false);
    tm.stop();

    double max_b = 0.0, max_g = 0.0, max_r = 0.0;
    cv::minMaxLoc(hist_b, nullptr, &max_b);
    cv::minMaxLoc(hist_g, nullptr, &max_g);
    cv::minMaxLoc(hist_r, nullptr, &max_r);
    double max_val = std::max({max_b, max_g, max_r, 1.0});

    const int width = 640;
    const int height = 380;
    const int margin_x = 40;
    const int margin_top = 45;
    const int margin_bot = 35;

    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(24, 24, 24));

    const int plot_w = width - 2 * margin_x;
    const int plot_h = height - margin_top - margin_bot;

    // Tablo çerçevesi ve yatay kılavuz çizgileri
    cv::rectangle(canvas, cv::Point(margin_x, margin_top),
                  cv::Point(margin_x + plot_w, margin_top + plot_h),
                  cv::Scalar(110, 110, 110), 1);

    for (int g = 1; g <= 3; ++g) {
        int gy = margin_top + (plot_h * g) / 4;
        cv::line(canvas, cv::Point(margin_x, gy), cv::Point(margin_x + plot_w, gy),
                 cv::Scalar(50, 50, 50), 1);
    }

    auto drawCurve = [&](const cv::Mat& hist, const cv::Scalar& col) {
        for (int i = 1; i < histSize; ++i) {
            double v0 = hist.at<float>(i - 1);
            double v1 = hist.at<float>(i);

            int x0 = margin_x + static_cast<int>(std::lround(((i - 1) * plot_w) / static_cast<double>(histSize - 1)));
            int y0 = margin_top + plot_h - static_cast<int>(std::lround((v0 / max_val) * plot_h));

            int x1 = margin_x + static_cast<int>(std::lround((i * plot_w) / static_cast<double>(histSize - 1)));
            int y1 = margin_top + plot_h - static_cast<int>(std::lround((v1 / max_val) * plot_h));

            cv::line(canvas, cv::Point(x0, y0), cv::Point(x1, y1), col, 2, cv::LINE_AA);
        }
    };

    // Tek tablo icinde R, G ve B histogram egrileri
    drawCurve(hist_b, cv::Scalar(255, 90, 90));
    drawCurve(hist_g, cv::Scalar(90, 255, 90));
    drawCurve(hist_r, cv::Scalar(90, 90, 255));

    cv::putText(canvas, "RGB Histogram (0 - 255)", cv::Point(margin_x, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(235, 235, 235), 2);
    cv::putText(canvas, "R", cv::Point(width - 120, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(90, 90, 255), 2);
    cv::putText(canvas, "G", cv::Point(width - 85, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(90, 255, 90), 2);
    cv::putText(canvas, "B", cv::Point(width - 50, 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 90, 90), 2);

    cv::imwrite("/content/gorev1_ortak_histogram.png", canvas);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[BILGI] Goruntu Boyutu        : " << bgr.cols << "x" << bgr.rows << "\n";
    std::cout << "[OK] OpenCV calcHist Suresi   : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Tek Tablo Ciktisi        : gorev1_ortak_histogram.png\n";
    return 0;
}
