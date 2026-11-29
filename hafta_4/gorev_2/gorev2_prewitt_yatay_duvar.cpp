#include <iostream>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class PrewittHorizontalDetector {
public:
    using Kernel3x3 = std::array<std::array<double, 3>, 3>;

    static cv::Mat applyFilter(const cv::Mat& src, const Kernel3x3& kernel, bool abs_output) {
        CV_Assert(src.type() == CV_8UC1);
        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_8UC1);

        auto worker = [&](int r_begin, int r_end) {
            for (int r = r_begin; r < r_end; ++r) {
                uint8_t* out_row = dst.ptr<uint8_t>(r);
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
                    double val = abs_output ? std::abs(acc) : acc;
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
        std::cerr << "[HATA] /content/duvar.jpeg bulunamadi! Sol menuden dosyayi yukleyin." << std::endl;
        return 1;
    }

    const PrewittHorizontalDetector::Kernel3x3 gauss_3x3 = {{
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}},
        {{2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0}},
        {{1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0}}
    }};

    const PrewittHorizontalDetector::Kernel3x3 prewitt_horizontal = {{
        {{-1.0, -1.0, -1.0}},
        {{ 0.0,  0.0,  0.0}},
        {{ 1.0,  1.0,  1.0}}
    }};

    cv::TickMeter tm;
    tm.start();
    cv::Mat smoothed = PrewittHorizontalDetector::applyFilter(gray, gauss_3x3, false);
    cv::Mat edges_h  = PrewittHorizontalDetector::applyFilter(smoothed, prewitt_horizontal, true);
    tm.stop();

    cv::imwrite("/content/gorev2_1_duvar_gri.png", gray);
    cv::imwrite("/content/gorev2_2_duvar_gauss.png", smoothed);
    cv::imwrite("/content/gorev2_3_duvar_prewitt_yatay.png", edges_h);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Boyutu             : " << gray.cols << "x" << gray.rows << "\n";
    std::cout << "[OK] Gauss + 3x3 Prewitt Gy Sure : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Uretilen Gorseller          : gorev2_1_duvar_gri.png, gorev2_2_duvar_gauss.png, gorev2_3_duvar_prewitt_yatay.png\n";
    return 0;
}
