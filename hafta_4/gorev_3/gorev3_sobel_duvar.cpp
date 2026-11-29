#include <iostream>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class SobelEdgeDetector {
public:
    using Kernel3x3 = std::array<std::array<double, 3>, 3>;

    static cv::Mat convolveRaw(const cv::Mat& src, const Kernel3x3& kernel) {
        CV_Assert(src.type() == CV_8UC1);
        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_64FC1);

        auto worker = [&](int r_begin, int r_end) {
            for (int r = r_begin; r < r_end; ++r) {
                double* out_row = dst.ptr<double>(r);
                for (int c = 0; c < cols; ++c) {
                    double acc = 0.0;
                    for (int kr = -1; kr <= 1; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const uint8_t* in_row = src.ptr<uint8_t>(sr);
                        for (int kc = -1; kc <= 1; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            acc += static_cast<double>(in_row[sc]) * kernel[kr + 1][kc + 1];
                        }
                    }
                    out_row[c] = acc;
                }
            }
        };

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        int chunk = (rows + n_threads - 1) / n_threads;

        for (unsigned int t = 0; t < n_threads; ++t) {
            int s = t * chunk;
            int e = std::min(rows, s + chunk);
            if (s < e) pool.emplace_back(worker, s, e);
        }
        for (auto& th : pool) th.join();

        return dst;
    }

    static cv::Mat to8U(const cv::Mat& raw, bool use_abs) {
        cv::Mat dst(raw.rows, raw.cols, CV_8UC1);
        for (int r = 0; r < raw.rows; ++r) {
            const double* in_row = raw.ptr<double>(r);
            uint8_t* out_row = dst.ptr<uint8_t>(r);
            for (int c = 0; c < raw.cols; ++c) {
                double val = use_abs ? std::abs(in_row[c]) : in_row[c];
                out_row[c] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
            }
        }
        return dst;
    }

    static cv::Mat magnitude8U(const cv::Mat& gx_raw, const cv::Mat& gy_raw) {
        cv::Mat dst(gx_raw.rows, gx_raw.cols, CV_8UC1);
        for (int r = 0; r < gx_raw.rows; ++r) {
            const double* rx = gx_raw.ptr<double>(r);
            const double* ry = gy_raw.ptr<double>(r);
            uint8_t* out_row = dst.ptr<uint8_t>(r);
            for (int c = 0; c < gx_raw.cols; ++c) {
                out_row[c] = static_cast<uint8_t>(std::clamp(std::lround(std::hypot(rx[c], ry[c])), 0L, 255L));
            }
        }
        return dst;
    }
};

int main() {
    cv::Mat gray = cv::imread("/content/duvar.jpeg", cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        gray = cv::imread("/content/duvar.jpg", cv::IMREAD_GRAYSCALE);
    }
    if (gray.empty()) {
        std::cerr << "[HATA] /content/duvar.jpeg bulunamadi!" << std::endl;
        return 1;
    }

    const SobelEdgeDetector::Kernel3x3 gauss_3x3 = {{
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}},
        {{2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0}},
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}}
    }};

    const SobelEdgeDetector::Kernel3x3 sobel_gx = {{
        {{-1.0, 0.0, 1.0}},
        {{-2.0, 0.0, 2.0}},
        {{-1.0, 0.0, 1.0}}
    }};

    const SobelEdgeDetector::Kernel3x3 sobel_gy = {{
        {{-1.0, -2.0, -1.0}},
        {{ 0.0,  0.0,  0.0}},
        {{ 1.0,  2.0,  1.0}}
    }};

    cv::TickMeter tm;
    tm.start();
    cv::Mat smoothed_raw = SobelEdgeDetector::convolveRaw(gray, gauss_3x3);
    cv::Mat smoothed_8u  = SobelEdgeDetector::to8U(smoothed_raw, false);
    cv::Mat gx_raw       = SobelEdgeDetector::convolveRaw(smoothed_8u, sobel_gx);
    cv::Mat gy_raw       = SobelEdgeDetector::convolveRaw(smoothed_8u, sobel_gy);
    cv::Mat sobel_x_8u   = SobelEdgeDetector::to8U(gx_raw, true);
    cv::Mat sobel_y_8u   = SobelEdgeDetector::to8U(gy_raw, true);
    cv::Mat sobel_mag_8u = SobelEdgeDetector::magnitude8U(gx_raw, gy_raw);
    tm.stop();

    cv::imwrite("/content/gorev3_1_duvar_gauss.png", smoothed_8u);
    cv::imwrite("/content/gorev3_2_duvar_sobel_dikey_gx.png", sobel_x_8u);
    cv::imwrite("/content/gorev3_3_duvar_sobel_yatay_gy.png", sobel_y_8u);
    cv::imwrite("/content/gorev3_4_duvar_sobel_gradyan_buyuklugu.png", sobel_mag_8u);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Boyutu              : " << gray.cols << "x" << gray.rows << "\n";
    std::cout << "[OK] Gauss + Sobel (Gx/Gy/Mag)   : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Uretilen Gorseller           : gorev3_1_duvar_gauss.png, gorev3_2_duvar_sobel_dikey_gx.png, gorev3_3_duvar_sobel_yatay_gy.png, gorev3_4_duvar_sobel_gradyan_buyuklugu.png\n";
    return 0;
}
