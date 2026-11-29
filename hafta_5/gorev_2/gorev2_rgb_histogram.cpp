#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <thread>
#include <iomanip>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

class HistEngine {
public:
    static constexpr int BINS = 256;
    using HistVec = std::array<int, BINS>;

    static HistVec calcHist(const cv::Mat& channel) {
        CV_Assert(channel.type() == CV_8UC1);
        const int rows = channel.rows;
        const int cols = channel.cols;

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<HistVec> partials(n_threads);
        for (auto& p : partials) {
            p.fill(0);
        }

        auto worker = [&](unsigned int tid, int r_start, int r_end) {
            HistVec& loc = partials[tid];
            for (int r = r_start; r < r_end; ++r) {
                const uchar* row_ptr = channel.ptr<uchar>(r);
                for (int c = 0; c < cols; ++c) {
                    loc[row_ptr[c]]++;
                }
            }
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

        HistVec total{};
        total.fill(0);
        for (unsigned int t = 0; t < n_threads; ++t) {
            for (int i = 0; i < BINS; ++i) {
                total[i] += partials[t][i];
            }
        }
        return total;
    }

    static cv::Mat drawRgbHistogram(const HistVec& b_hist,
                                    const HistVec& g_hist,
                                    const HistVec& r_hist) {
        int max_val = 0;
        for (int i = 0; i < BINS; ++i) {
            if (b_hist[i] > max_val) max_val = b_hist[i];
            if (g_hist[i] > max_val) max_val = g_hist[i];
            if (r_hist[i] > max_val) max_val = r_hist[i];
        }
        if (max_val <= 0) max_val = 1;

        const int hist_w = 512;
        const int hist_h = 400;
        const int bin_w = cvRound(static_cast<double>(hist_w) / BINS);
        cv::Mat histImage(hist_h, hist_w, CV_8UC3, cv::Scalar(0, 0, 0));

        for (int i = 1; i < BINS; ++i) {
            int b_prev = hist_h - cvRound(static_cast<double>(b_hist[i - 1]) / max_val * (hist_h - 20));
            int b_curr = hist_h - cvRound(static_cast<double>(b_hist[i]) / max_val * (hist_h - 20));

            int g_prev = hist_h - cvRound(static_cast<double>(g_hist[i - 1]) / max_val * (hist_h - 20));
            int g_curr = hist_h - cvRound(static_cast<double>(g_hist[i]) / max_val * (hist_h - 20));

            int r_prev = hist_h - cvRound(static_cast<double>(r_hist[i - 1]) / max_val * (hist_h - 20));
            int r_curr = hist_h - cvRound(static_cast<double>(r_hist[i]) / max_val * (hist_h - 20));

            cv::line(histImage,
                     cv::Point(bin_w * (i - 1), b_prev),
                     cv::Point(bin_w * i, b_curr),
                     cv::Scalar(255, 0, 0), 2);

            cv::line(histImage,
                     cv::Point(bin_w * (i - 1), g_prev),
                     cv::Point(bin_w * i, g_curr),
                     cv::Scalar(0, 255, 0), 2);

            cv::line(histImage,
                     cv::Point(bin_w * (i - 1), r_prev),
                     cv::Point(bin_w * i, r_curr),
                     cv::Scalar(0, 0, 255), 2);
        }

        return histImage;
    }
};

int main() {
    cv::Mat src = cv::imread("/content/baboon.png", cv::IMREAD_COLOR);
    if (src.empty()) {
        src = cv::imread("/content/baboon.jpg", cv::IMREAD_COLOR);
    }
    if (src.empty()) {
        std::cerr << "[HATA] baboon.png veya baboon.jpg bulunamadi!" << std::endl;
        return 1;
    }

    std::vector<cv::Mat> ch;
    cv::split(src, ch);

    cv::TickMeter tm;
    tm.start();
    auto b_hist = HistEngine::calcHist(ch[0]);
    auto g_hist = HistEngine::calcHist(ch[1]);
    auto r_hist = HistEngine::calcHist(ch[2]);
    tm.stop();

    cv::Mat out_img = HistEngine::drawRgbHistogram(b_hist, g_hist, r_hist);
    cv::imwrite("/content/baboon_custom_rgb_histogram.png", out_img);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[BILGI] Girdi Boyutu        : " << src.cols << "x" << src.rows << "\n";
    std::cout << "[OK] Manuel calcHist Suresi   : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Cikti Dosyasi              : baboon_custom_rgb_histogram.png\n";
    return 0;
}
