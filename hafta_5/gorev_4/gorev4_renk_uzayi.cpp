#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

using PixelConvertFn = cv::Vec3b (*)(const cv::Vec3b&);

class ColorSpaceTransformer {
public:
    static cv::Vec3b bgrToRgbPixel(const cv::Vec3b& bgr) {
        return cv::Vec3b(bgr[2], bgr[1], bgr[0]);
    }

    static cv::Vec3b bgrToHsvPixel(const cv::Vec3b& bgr) {
        double b = static_cast<double>(bgr[0]) / 255.0;
        double g = static_cast<double>(bgr[1]) / 255.0;
        double r = static_cast<double>(bgr[2]) / 255.0;

        double max_c = std::max({r, g, b});
        double min_c = std::min({r, g, b});
        double delta = max_c - min_c;

        double h = 0.0;
        if (delta > 1e-12) {
            if (max_c == r) {
                h = 60.0 * std::fmod(((g - b) / delta), 6.0);
            } else if (max_c == g) {
                h = 60.0 * (((b - r) / delta) + 2.0);
            } else {
                h = 60.0 * (((r - g) / delta) + 4.0);
            }
            if (h < 0.0) {
                h += 360.0;
            }
        }

        double s = (max_c <= 1e-12) ? 0.0 : (delta / max_c);
        double v = max_c;

        // OpenCV CV_8U HSV: H in [0..180], S in [0..255], V in [0..255]
        uint8_t h_8u = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(h * 0.5 + 0.5)), 0, 180));
        uint8_t s_8u = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(s * 255.0 + 0.5)), 0, 255));
        uint8_t v_8u = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(v * 255.0 + 0.5)), 0, 255));

        return cv::Vec3b(h_8u, s_8u, v_8u);
    }

    static cv::Vec3b bgrToYCrCbPixel(const cv::Vec3b& bgr) {
        double b = static_cast<double>(bgr[0]);
        double g = static_cast<double>(bgr[1]);
        double r = static_cast<double>(bgr[2]);

        constexpr double delta = 128.0;
        double y  = 0.299 * r + 0.587 * g + 0.114 * b;
        double cr = (r - y) * 0.713 + delta;
        double cb = (b - y) * 0.564 + delta;

        uint8_t y_8u  = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(y + 0.5)), 0, 255));
        uint8_t cr_8u = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(cr + 0.5)), 0, 255));
        uint8_t cb_8u = static_cast<uint8_t>(std::clamp(static_cast<int>(std::floor(cb + 0.5)), 0, 255));

        return cv::Vec3b(y_8u, cr_8u, cb_8u);
    }

    static cv::Mat applyConversion(const cv::Mat& src_bgr, PixelConvertFn fn) {
        CV_Assert(src_bgr.type() == CV_8UC3);
        const int rows = src_bgr.rows;
        const int cols = src_bgr.cols;
        cv::Mat dst(rows, cols, CV_8UC3);

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                const cv::Vec3b* in_row = src_bgr.ptr<cv::Vec3b>(r);
                cv::Vec3b* out_row = dst.ptr<cv::Vec3b>(r);
                for (int c = 0; c < cols; ++c) {
                    out_row[c] = fn(in_row[c]);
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
        return dst;
    }

    static long long totalAbsDiff3C(const cv::Mat& a, const cv::Mat& b) {
        CV_Assert(a.type() == CV_8UC3 && b.type() == CV_8UC3);
        CV_Assert(a.size() == b.size());
        const int rows = a.rows;
        const int cols = a.cols;

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<long long> partial(n_threads, 0LL);

        auto worker = [&](unsigned int tid, int r_start, int r_end) {
            long long sum = 0LL;
            for (int r = r_start; r < r_end; ++r) {
                const cv::Vec3b* ra = a.ptr<cv::Vec3b>(r);
                const cv::Vec3b* rb = b.ptr<cv::Vec3b>(r);
                for (int c = 0; c < cols; ++c) {
                    for (int k = 0; k < 3; ++k) {
                        sum += std::abs(static_cast<int>(ra[c][k]) - static_cast<int>(rb[c][k]));
                    }
                }
            }
            partial[tid] = sum;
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

        long long total = 0LL;
        for (long long v : partial) {
            total += v;
        }
        return total;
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

    struct TaskSpec {
        std::string name;
        std::string out_file;
        PixelConvertFn fn;
        int cv_code;
    };

    std::vector<TaskSpec> tasks = {
        {"BGR -> RGB",   "/content/gorev4_rgb.png",   &ColorSpaceTransformer::bgrToRgbPixel,   cv::COLOR_BGR2RGB},
        {"BGR -> HSV",   "/content/gorev4_hsv.png",   &ColorSpaceTransformer::bgrToHsvPixel,   cv::COLOR_BGR2HSV},
        {"BGR -> YCrCb", "/content/gorev4_ycrcb.png", &ColorSpaceTransformer::bgrToYCrCbPixel, cv::COLOR_BGR2YCrCb}
    };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "[BILGI] Goruntu Boyutu: " << bgr.cols << "x" << bgr.rows << "\n";

    for (const auto& t : tasks) {
        cv::Mat cv_ref;
        cv::cvtColor(bgr, cv_ref, t.cv_code);

        cv::TickMeter tm;
        tm.start();
        cv::Mat custom_out = ColorSpaceTransformer::applyConversion(bgr, t.fn);
        tm.stop();

        long long abs_err = ColorSpaceTransformer::totalAbsDiff3C(custom_out, cv_ref);
        double mean_err = static_cast<double>(abs_err) /
                          static_cast<double>(bgr.rows * bgr.cols * 3);

        cv::imwrite(t.out_file, custom_out);

        std::cout << "[" << t.name << "] Sure: " << tm.getTimeMilli()
                  << " ms | Toplam Mutlak Fark: " << abs_err
                  << " | Kanal Ort. Fark: " << mean_err << "\n";
    }

    return 0;
}
