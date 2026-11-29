#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

class GrayConverter {
public:
    static cv::Mat toGrayscaleManual(const cv::Mat& bgr) {
        CV_Assert(bgr.type() == CV_8UC3);
        const int rows = bgr.rows;
        const int cols = bgr.cols;
        cv::Mat gray(rows, cols, CV_8UC1);

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                const cv::Vec3b* in_row = bgr.ptr<cv::Vec3b>(r);
                uint8_t* out_row = gray.ptr<uint8_t>(r);
                for (int c = 0; c < cols; ++c) {
                    double b = static_cast<double>(in_row[c][0]);
                    double g = static_cast<double>(in_row[c][1]);
                    double r_ch = static_cast<double>(in_row[c][2]);

                    double lum = 0.299 * r_ch + 0.587 * g + 0.114 * b;
                    long rounded = std::lround(lum);
                    out_row[c] = static_cast<uint8_t>(std::clamp(rounded, 0L, 255L));
                }
            }
        };

        std::vector<std::thread> pool;
        int chunk = (rows + static_cast<int>(n_threads) - 1) / static_cast<int>(n_threads);
        for (unsigned int t = 0; t < n_threads; ++t) {
            int s = static_cast<int>(t) * chunk;
            int e = std::min(rows, s + chunk);
            if (s < e) {
                pool.emplace_back(worker, s, e);
            }
        }
        for (auto& th : pool) {
            th.join();
        }

        return gray;
    }

    static long long computeTotalAbsDiff(const cv::Mat& img_a, const cv::Mat& img_b) {
        CV_Assert(img_a.type() == CV_8UC1 && img_b.type() == CV_8UC1);
        CV_Assert(img_a.size() == img_b.size());

        const int rows = img_a.rows;
        const int cols = img_a.cols;

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<long long> partial_sums(n_threads, 0LL);

        auto worker = [&](unsigned int tid, int r_start, int r_end) {
            long long local_sum = 0LL;
            for (int r = r_start; r < r_end; ++r) {
                const uint8_t* row_a = img_a.ptr<uint8_t>(r);
                const uint8_t* row_b = img_b.ptr<uint8_t>(r);
                for (int c = 0; c < cols; ++c) {
                    int diff = static_cast<int>(row_a[c]) - static_cast<int>(row_b[c]);
                    local_sum += std::abs(diff);
                }
            }
            partial_sums[tid] = local_sum;
        };

        std::vector<std::thread> pool;
        int chunk = (rows + static_cast<int>(n_threads) - 1) / static_cast<int>(n_threads);
        for (unsigned int t = 0; t < n_threads; ++t) {
            int s = static_cast<int>(t) * chunk;
            int e = std::min(rows, s + chunk);
            if (s < e) {
                pool.emplace_back(worker, t, s, e);
            }
        }
        for (auto& th : pool) {
            th.join();
        }

        long long total_error = 0LL;
        for (long long v : partial_sums) {
            total_error += v;
        }
        return total_error;
    }
};

int main() {
    cv::Mat bgr = cv::imread("/content/baboon.png", cv::IMREAD_COLOR);
    if (bgr.empty()) {
        bgr = cv::imread("/content/baboon.jpg", cv::IMREAD_COLOR);
    }
    if (bgr.empty()) {
        std::cerr << "[HATA] baboon.png veya baboon.jpg bulunamadi!" << std::endl;
        return 1;
    }

    cv::Mat gray_opencv;
    cv::TickMeter tm_cv;
    tm_cv.start();
    cv::cvtColor(bgr, gray_opencv, cv::COLOR_BGR2GRAY);
    tm_cv.stop();

    cv::TickMeter tm_manual;
    tm_manual.start();
    cv::Mat gray_manual = GrayConverter::toGrayscaleManual(bgr);
    tm_manual.stop();

    long long total_abs_diff = GrayConverter::computeTotalAbsDiff(gray_opencv, gray_manual);
    double mean_abs_diff = static_cast<double>(total_abs_diff) /
                           static_cast<double>(bgr.rows * bgr.cols);

    cv::Mat diff_vis;
    cv::absdiff(gray_opencv, gray_manual, diff_vis);

    cv::imwrite("/content/gorev3_gray_opencv.png", gray_opencv);
    cv::imwrite("/content/gorev3_gray_manual.png", gray_manual);
    cv::imwrite("/content/gorev3_abs_diff.png", diff_vis);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[BILGI] Goruntu Boyutu          : " << bgr.cols << "x" << bgr.rows << "\n";
    std::cout << "[SURE] OpenCV cvtColor         : " << tm_cv.getTimeMilli() << " ms\n";
    std::cout << "[SURE] Manuel Gri Donusum       : " << tm_manual.getTimeMilli() << " ms\n";
    std::cout << "[HATA] Toplam Mutlak Fark      : " << total_abs_diff << "\n";
    std::cout << "[HATA] Piksel Basi Ort. Fark   : " << mean_abs_diff << "\n";
    return 0;
}
