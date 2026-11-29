#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class CustomMedianFilter5x5 {
public:
    static constexpr int KERNEL_SIZE = 5;
    static constexpr int RADIUS = KERNEL_SIZE / 2;
    static constexpr int WINDOW_SIZE = KERNEL_SIZE * KERNEL_SIZE;

    static cv::Mat apply(const cv::Mat& src) {
        CV_Assert(src.type() == CV_8UC1);

        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_8UC1);

        auto worker = [&](int r_begin, int r_end) {
            std::array<uint8_t, WINDOW_SIZE> window{};

            for (int r = r_begin; r < r_end; ++r) {
                uint8_t* out_row = dst.ptr<uint8_t>(r);

                for (int c = 0; c < cols; ++c) {
                    int idx = 0;

                    for (int kr = -RADIUS; kr <= RADIUS; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const uint8_t* in_row = src.ptr<uint8_t>(sr);

                        for (int kc = -RADIUS; kc <= RADIUS; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            window[idx++] = in_row[sc];
                        }
                    }

                    std::nth_element(window.begin(), window.begin() + (WINDOW_SIZE / 2), window.end());
                    out_row[c] = window[WINDOW_SIZE / 2];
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
    cv::Mat noisy = cv::imread("/content/saltpepperlena.jpeg", cv::IMREAD_GRAYSCALE);
    if (noisy.empty()) {
        std::cerr << "[HATA] /content/saltpepperlena.jpeg bulunamadi! Sol menudeki Dosyalar paneline yukleyin." << std::endl;
        return 1;
    }

    cv::TickMeter tm;
    tm.start();
    cv::Mat filtered = CustomMedianFilter5x5::apply(noisy);
    tm.stop();

    cv::Mat comparison;
    cv::hconcat(std::vector<cv::Mat>{noisy, filtered}, comparison);

    cv::imwrite("/content/gorev5_1_giris_tuz_biber.png", noisy);
    cv::imwrite("/content/gorev5_2_median_5x5.png", filtered);
    cv::imwrite("/content/gorev5_3_karsilastirma.png", comparison);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Dosyasi        : /content/saltpepperlena.jpeg (" << noisy.cols << "x" << noisy.rows << ")\n";
    std::cout << "[OK] 5x5 Median Filtre       : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Olusturulan Gorseller   : gorev5_1_giris_tuz_biber.png, gorev5_2_median_5x5.png, gorev5_3_karsilastirma.png\n";
    return 0;
}
