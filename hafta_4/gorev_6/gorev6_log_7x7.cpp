#include <iostream>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class LoG7x7Detector {
public:
    using Kernel7x7 = std::array<std::array<double, 7>, 7>;
    using Kernel3x3 = std::array<std::array<double, 3>, 3>;

    static Kernel7x7 buildLoGKernel(double sigma) {
        Kernel7x7 k{};
        constexpr int R = 3;
        const double s2 = sigma * sigma;
        const double s4 = s2 * s2;
        const double norm = -1.0 / (M_PI * s4);

        double sum = 0.0;
        for (int y = -R; y <= R; ++y) {
            for (int x = -R; x <= R; ++x) {
                double r2 = static_cast<double>(x * x + y * y);
                double val = norm * (1.0 - (r2 / (2.0 * s2))) * std::exp(-r2 / (2.0 * s2));
                k[y + R][x + R] = val;
                sum += val;
            }
        }

        double mean_err = sum / 49.0;
        for (int y = 0; y < 7; ++y) {
            for (int x = 0; x < 7; ++x) {
                k[y][x] -= mean_err;
            }
        }
        return k;
    }

    template <int N>
    static cv::Mat convolve(const cv::Mat& src, const std::array<std::array<double, N>, N>& kernel, bool abs_out) {
        CV_Assert(src.type() == CV_8UC1);
        constexpr int R = N / 2;
        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_8UC1);

        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                uint8_t* out_row = dst.ptr<uint8_t>(r);
                for (int c = 0; c < cols; ++c) {
                    double acc = 0.0;
                    for (int kr = -R; kr <= R; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const uint8_t* in_row = src.ptr<uint8_t>(sr);
                        for (int kc = -R; kc <= R; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            acc += static_cast<double>(in_row[sc]) * kernel[kr + R][kc + R];
                        }
                    }
                    double val = abs_out ? std::abs(acc) : acc;
                    out_row[c] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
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

    const LoG7x7Detector::Kernel3x3 gauss_3x3 = {{
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}},
        {{2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0}},
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}}
    }};

    const LoG7x7Detector::Kernel3x3 sobel_gx = {{
        {{-1.0, 0.0, 1.0}},
        {{-2.0, 0.0, 2.0}},
        {{-1.0, 0.0, 1.0}}
    }};

    const LoG7x7Detector::Kernel7x7 log_7x7 = LoG7x7Detector::buildLoGKernel(1.2);

    cv::TickMeter tm_log;
    tm_log.start();
    cv::Mat edges_log = LoG7x7Detector::convolve<7>(gray, log_7x7, true);
    tm_log.stop();

    cv::TickMeter tm_raw;
    tm_raw.start();
    cv::Mat edges_raw_sobel = LoG7x7Detector::convolve<3>(gray, sobel_gx, true);
    tm_raw.stop();

    cv::TickMeter tm_smooth;
    tm_smooth.start();
    cv::Mat smoothed = LoG7x7Detector::convolve<3>(gray, gauss_3x3, false);
    cv::Mat edges_smooth_sobel = LoG7x7Detector::convolve<3>(smoothed, sobel_gx, true);
    tm_smooth.stop();

    cv::imwrite("/content/gorev6_1_log_7x7.png", edges_log);
    cv::imwrite("/content/gorev6_2_sobel_gauss_siz.png", edges_raw_sobel);
    cv::imwrite("/content/gorev6_3_sobel_gauss_lu.png", edges_smooth_sobel);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Boyutu            : " << gray.cols << "x" << gray.rows << "\n";
    std::cout << "[OK] 7x7 LoG Sure               : " << tm_log.getTimeMilli() << " ms\n";
    std::cout << "[OK] Gauss'suz Sobel Sure       : " << tm_raw.getTimeMilli() << " ms\n";
    std::cout << "[OK] Gauss'lu Sobel Sure        : " << tm_smooth.getTimeMilli() << " ms\n";
    std::cout << "[OK] Uretilen Gorseller         : gorev6_1_log_7x7.png, gorev6_2_sobel_gauss_siz.png, gorev6_3_sobel_gauss_lu.png\n";
    return 0;
}
