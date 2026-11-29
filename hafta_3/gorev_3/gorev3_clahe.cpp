#include <iostream>
#include <vector>
#include <array>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <opencv2/opencv.hpp>

struct ClaheParameters {
    double clip_factor = 2.0;
    int grid_rows = 8;
    int grid_cols = 8;
};

class ParallelClaheEngine {
public:
    explicit ParallelClaheEngine(ClaheParameters params) : params_(params) {}

    cv::Mat transform(const cv::Mat& gray) const {
        CV_Assert(gray.type() == CV_8UC1);

        const int rows = gray.rows;
        const int cols = gray.cols;
        const double cell_h = static_cast<double>(rows) / params_.grid_rows;
        const double cell_w = static_cast<double>(cols) / params_.grid_cols;

        std::vector<std::array<uint8_t, 256>> luts(params_.grid_rows * params_.grid_cols);

        for (int r_idx = 0; r_idx < params_.grid_rows; ++r_idx) {
            int y_start = static_cast<int>(std::floor(r_idx * cell_h));
            int y_end   = (r_idx == params_.grid_rows - 1) ? rows : static_cast<int>(std::floor((r_idx + 1) * cell_h));

            for (int c_idx = 0; c_idx < params_.grid_cols; ++c_idx) {
                int x_start = static_cast<int>(std::floor(c_idx * cell_w));
                int x_end   = (c_idx == params_.grid_cols - 1) ? cols : static_cast<int>(std::floor((c_idx + 1) * cell_w));

                cv::Mat patch = gray(cv::Range(y_start, y_end), cv::Range(x_start, x_end));
                luts[r_idx * params_.grid_cols + c_idx] = buildLocalLut(patch);
            }
        }

        cv::Mat out(rows, cols, CV_8UC1);

        auto worker = [&](int row_begin, int row_end) {
            for (int r = row_begin; r < row_end; ++r) {
                const uint8_t* in_row = gray.ptr<uint8_t>(r);
                uint8_t* out_row = out.ptr<uint8_t>(r);

                double pos_y = (r + 0.5) / cell_h - 0.5;
                int y0 = std::clamp(static_cast<int>(std::floor(pos_y)), 0, params_.grid_rows - 1);
                int y1 = std::clamp(y0 + 1, 0, params_.grid_rows - 1);
                double wy = (y0 == y1) ? 0.0 : std::clamp(pos_y - std::floor(pos_y), 0.0, 1.0);

                for (int c = 0; c < cols; ++c) {
                    double pos_x = (c + 0.5) / cell_w - 0.5;
                    int x0 = std::clamp(static_cast<int>(std::floor(pos_x)), 0, params_.grid_cols - 1);
                    int x1 = std::clamp(x0 + 1, 0, params_.grid_cols - 1);
                    double wx = (x0 == x1) ? 0.0 : std::clamp(pos_x - std::floor(pos_x), 0.0, 1.0);

                    uint8_t val = in_row[c];

                    double q00 = luts[y0 * params_.grid_cols + x0][val];
                    double q01 = luts[y0 * params_.grid_cols + x1][val];
                    double q10 = luts[y1 * params_.grid_cols + x0][val];
                    double q11 = luts[y1 * params_.grid_cols + x1][val];

                    double top_mix = q00 * (1.0 - wx) + q01 * wx;
                    double bot_mix = q10 * (1.0 - wx) + q11 * wx;
                    double blended = top_mix * (1.0 - wy) + bot_mix * wy;

                    out_row[c] = static_cast<uint8_t>(std::clamp(std::lround(blended), 0L, 255L));
                }
            }
        };

        unsigned int num_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        int chunk = (rows + num_threads - 1) / num_threads;

        for (unsigned int t = 0; t < num_threads; ++t) {
            int start_r = t * chunk;
            int end_r   = std::min(rows, start_r + chunk);
            if (start_r < end_r) {
                pool.emplace_back(worker, start_r, end_r);
            }
        }
        for (auto& th : pool) th.join();

        return out;
    }

private:
    ClaheParameters params_;

    std::array<uint8_t, 256> buildLocalLut(const cv::Mat& tile) const {
        std::array<uint32_t, 256> counts{};
        const uint32_t area = static_cast<uint32_t>(tile.rows * tile.cols);

        for (int r = 0; r < tile.rows; ++r) {
            const uint8_t* row = tile.ptr<uint8_t>(r);
            for (int c = 0; c < tile.cols; ++c) {
                ++counts[row[c]];
            }
        }

        const uint32_t limit = std::max<uint32_t>(
            1, static_cast<uint32_t>(std::round(params_.clip_factor * (static_cast<double>(area) / 256.0)))
        );

        uint32_t overflow = 0;
        for (uint32_t& count : counts) {
            if (count > limit) {
                overflow += (count - limit);
                count = limit;
            }
        }

        const uint32_t base_share = overflow / 256;
        uint32_t extra = overflow % 256;

        for (uint32_t& count : counts) {
            count += base_share;
        }
        if (extra > 0) {
            size_t step = std::max<size_t>(1, 256 / extra);
            for (size_t i = 0; i < 256 && extra > 0; i += step) {
                ++counts[i];
                --extra;
            }
        }

        std::array<uint32_t, 256> cdf{};
        std::partial_sum(counts.begin(), counts.end(), cdf.begin());

        uint32_t first_cdf = 0;
        for (uint32_t v : cdf) {
            if (v > 0) {
                first_cdf = v;
                break;
            }
        }

        std::array<uint8_t, 256> table{};
        const double denom = static_cast<double>(area - first_cdf);

        for (int idx = 0; idx < 256; ++idx) {
            if (denom <= 0.0 || cdf[idx] <= first_cdf) {
                table[idx] = 0;
            } else {
                double scaled = (static_cast<double>(cdf[idx] - first_cdf) / denom) * 255.0;
                table[idx] = static_cast<uint8_t>(std::clamp(std::lround(scaled), 0L, 255L));
            }
        }
        return table;
    }
};

int main(int argc, char** argv) {
    std::vector<std::string> sources = {"/content/image2_stretched.jpg", "/content/dusuk_kontrast.jpg", "/content/giris.jpg"};
    if (argc > 1) sources.insert(sources.begin(), argv[1]);

    cv::Mat src;
    std::string active_file;
    for (const auto& s : sources) {
        src = cv::imread(s, cv::IMREAD_GRAYSCALE);
        if (!src.empty()) {
            active_file = s;
            break;
        }
    }

    if (src.empty()) {
        active_file = "sentetik_dusuk_kontrast";
        src = cv::Mat(512, 512, CV_8UC1);
        for (int r = 0; r < src.rows; ++r) {
            for (int c = 0; c < src.cols; ++c) {
                double wave = std::sin(r * 0.04) * std::cos(c * 0.04);
                src.at<uint8_t>(r, c) = static_cast<uint8_t>(110 + wave * 25 + (r + c) * 20 / 1024);
            }
        }
    }

    double min_val, max_val;
    cv::minMaxLoc(src, &min_val, &max_val);
    if (min_val < 10.0 && max_val > 245.0) {
        for (int r = 0; r < src.rows; ++r) {
            uint8_t* ptr = src.ptr<uint8_t>(r);
            for (int c = 0; c < src.cols; ++c) {
                ptr[c] = static_cast<uint8_t>(85 + (ptr[c] * 80 / 255));
            }
        }
    }

    ClaheParameters params{2.0, 8, 8};

    cv::TickMeter tm_cv;
    cv::Mat out_opencv;
    tm_cv.start();
    cv::Ptr<cv::CLAHE> builtin_clahe = cv::createCLAHE(params.clip_factor, cv::Size(params.grid_cols, params.grid_rows));
    builtin_clahe->apply(src, out_opencv);
    tm_cv.stop();

    cv::TickMeter tm_custom;
    ParallelClaheEngine engine(params);
    tm_custom.start();
    cv::Mat out_custom = engine.transform(src);
    tm_custom.stop();

    cv::Mat abs_diff;
    cv::absdiff(out_opencv, out_custom, abs_diff);
    double mae  = cv::mean(abs_diff)[0];
    double psnr = cv::PSNR(out_opencv, out_custom);

    cv::imwrite("/content/clahe_giris.png", src);
    cv::imwrite("/content/clahe_opencv_sonuc.png", out_opencv);
    cv::imwrite("/content/clahe_ozel_sonuc.png", out_custom);

    std::cout << "Kaynak Gorsel : " << active_file << " (" << src.cols << "x" << src.rows << ")" << std::endl;
    std::cout << "OpenCV Sure   : " << tm_cv.getTimeMilli() << " ms" << std::endl;
    std::cout << "Ozel Sure     : " << tm_custom.getTimeMilli() << " ms" << std::endl;
    std::cout << "MAE / PSNR    : " << mae << " / " << psnr << " dB" << std::endl;

    return 0;
}
