#include <iostream>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class BenchmarkFilters {
public:
    using Kernel3x3 = std::array<std::array<double, 3>, 3>;
    using Kernel7x7 = std::array<std::array<double, 7>, 7>;

    template <int N>
    static cv::Mat convolveAbs(const cv::Mat& src, const std::array<std::array<double, N>, N>& kernel, bool abs_out) {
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

    static Kernel7x7 buildLoG7x7(double sigma) {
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

    const BenchmarkFilters::Kernel3x3 gauss_3x3 = {{
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}},
        {{2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0}},
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}}
    }};

    const BenchmarkFilters::Kernel3x3 prewitt_gx = {{
        {{-1.0, 0.0, 1.0}},
        {{-1.0, 0.0, 1.0}},
        {{-1.0, 0.0, 1.0}}
    }};

    const BenchmarkFilters::Kernel3x3 sobel_gx = {{
        {{-1.0, 0.0, 1.0}},
        {{-2.0, 0.0, 2.0}},
        {{-1.0, 0.0, 1.0}}
    }};

    const BenchmarkFilters::Kernel3x3 laplacian_3x3 = {{
        {{ 0.0,  1.0,  0.0}},
        {{ 1.0, -4.0,  1.0}},
        {{ 0.0,  1.0,  0.0}}
    }};

    const BenchmarkFilters::Kernel7x7 log_7x7 = BenchmarkFilters::buildLoG7x7(1.2);

    cv::TickMeter tm;

    tm.reset(); tm.start();
    cv::Mat smooth = BenchmarkFilters::convolveAbs<3>(gray, gauss_3x3, false);
    cv::Mat out_prewitt = BenchmarkFilters::convolveAbs<3>(smooth, prewitt_gx, true);
    tm.stop();
    double ms_prewitt = tm.getTimeMilli();

    tm.reset(); tm.start();
    cv::Mat out_sobel = BenchmarkFilters::convolveAbs<3>(smooth, sobel_gx, true);
    tm.stop();
    double ms_sobel = tm.getTimeMilli();

    tm.reset(); tm.start();
    cv::Mat out_lap = BenchmarkFilters::convolveAbs<3>(smooth, laplacian_3x3, true);
    tm.stop();
    double ms_lap = tm.getTimeMilli();

    tm.reset(); tm.start();
    cv::Mat out_log = BenchmarkFilters::convolveAbs<7>(gray, log_7x7, true);
    tm.stop();
    double ms_log = tm.getTimeMilli();

    cv::Mat canny_blur, out_canny;
    tm.reset(); tm.start();
    cv::GaussianBlur(gray, canny_blur, cv::Size(5, 5), 1.4);
    cv::Canny(canny_blur, out_canny, 60.0, 150.0, 3);
    tm.stop();
    double ms_canny = tm.getTimeMilli();

    cv::imwrite("/content/gorev7_1_canny_opencv.png", out_canny);
    cv::imwrite("/content/gorev7_2_sobel_karsilastirma.png", out_sobel);
    cv::imwrite("/content/gorev7_3_log_karsilastirma.png", out_log);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[BILGI] Girdi Boyutu         : " << gray.cols << "x" << gray.rows << "\n";
    std::cout << "[SURE] Prewitt (Gauss+3x3)   : " << ms_prewitt << " ms\n";
    std::cout << "[SURE] Sobel (Gauss+3x3)     : " << ms_sobel << " ms\n";
    std::cout << "[SURE] Laplacian (Gauss+3x3) : " << ms_lap << " ms\n";
    std::cout << "[SURE] LoG (7x7)             : " << ms_log << " ms\n";
    std::cout << "[SURE] OpenCV Canny          : " << ms_canny << " ms\n";
    return 0;
}
