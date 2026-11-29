#include <iostream>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class CustomSpatialFilter {
public:
    using Kernel3x3 = std::array<std::array<double, 3>, 3>;

    static cv::Mat apply2D(const cv::Mat& src, const Kernel3x3& kernel) {
        CV_Assert(src.type() == CV_8UC1);

        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_8UC1);

        auto worker = [&](int r_begin, int r_end) {
            for (int r = r_begin; r < r_end; ++r) {
                uint8_t* out_row = dst.ptr<uint8_t>(r);

                for (int c = 0; c < cols; ++c) {
                    double weighted_sum = 0.0;

                    for (int kr = -1; kr <= 1; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const uint8_t* in_row = src.ptr<uint8_t>(sr);

                        for (int kc = -1; kc <= 1; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            weighted_sum += static_cast<double>(in_row[sc]) * kernel[kr + 1][kc + 1];
                        }
                    }

                    out_row[c] = static_cast<uint8_t>(std::clamp(std::lround(weighted_sum), 0L, 255L));
                }
            }
        };

        unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        int chunk = (rows + num_threads - 1) / num_threads;

        for (unsigned int t = 0; t < num_threads; ++t) {
            int start_r = t * chunk;
            int end_r = std::min(rows, start_r + chunk);
            if (start_r < end_r) {
                pool.emplace_back(worker, start_r, end_r);
            }
        }
        for (auto& th : pool) th.join();

        return dst;
    }
};

int main() {
    cv::Mat src = cv::imread("/content/charlie.jpeg", cv::IMREAD_GRAYSCALE);
    if (src.empty()) {
        std::cerr << "[HATA] /content/charlie.jpeg bulunamadi veya okunamadi!" << std::endl;
        return 1;
    }

    const CustomSpatialFilter::Kernel3x3 box_kernel = {{
        {{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0}},
        {{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0}},
        {{1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0}}
    }};

    const CustomSpatialFilter::Kernel3x3 weighted_kernel = {{
        {{0.025, 0.100, 0.025}},
        {{0.100, 0.500, 0.100}},
        {{0.025, 0.100, 0.025}}
    }};

    cv::TickMeter tm;

    tm.start();
    cv::Mat res_box = CustomSpatialFilter::apply2D(src, box_kernel);
    tm.stop();
    double ms_box = tm.getTimeMilli();

    tm.reset();
    tm.start();
    cv::Mat res_weighted = CustomSpatialFilter::apply2D(src, weighted_kernel);
    tm.stop();
    double ms_weighted = tm.getTimeMilli();

    cv::imwrite("/content/gorev4_1_giris.png", src);
    cv::imwrite("/content/gorev4_2_kutu_ortalama.png", res_box);
    cv::imwrite("/content/gorev4_3_merkez_agirlikli.png", res_weighted);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Boyutu         : " << src.cols << "x" << src.rows << " (Tek Kanal)\n";
    std::cout << "[OK] 1/9 Ortalama Filtre     : " << ms_box << " ms -> /content/gorev4_2_kutu_ortalama.png\n";
    std::cout << "[OK] Merkez Agirlikli 0.5    : " << ms_weighted << " ms -> /content/gorev4_3_merkez_agirlikli.png\n";
    return 0;
}
