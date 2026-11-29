#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <thread>
#include <iomanip>
#include <opencv2/opencv.hpp>

class ManualCannyDetector {
public:
    static cv::Mat gaussianBlur5x5(const cv::Mat& src) {
        CV_Assert(src.type() == CV_8UC1);
        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat dst(rows, cols, CV_32FC1);

        const std::array<std::array<double, 5>, 5> kernel = {{
            {{1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0}},
            {{4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0}},
            {{6.0 / 256.0, 24.0 / 256.0, 36.0 / 256.0, 24.0 / 256.0, 6.0 / 256.0}},
            {{4.0 / 256.0, 16.0 / 256.0, 24.0 / 256.0, 16.0 / 256.0, 4.0 / 256.0}},
            {{1.0 / 256.0,  4.0 / 256.0,  6.0 / 256.0,  4.0 / 256.0, 1.0 / 256.0}}
        }};

        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                float* out_row = dst.ptr<float>(r);
                for (int c = 0; c < cols; ++c) {
                    double acc = 0.0;
                    for (int kr = -2; kr <= 2; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const uint8_t* in_row = src.ptr<uint8_t>(sr);
                        for (int kc = -2; kc <= 2; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            acc += static_cast<double>(in_row[sc]) * kernel[kr + 2][kc + 2];
                        }
                    }
                    out_row[c] = static_cast<float>(acc);
                }
            }
        };

        runParallelRows(rows, worker);
        return dst;
    }

    static void sobelGradient(const cv::Mat& blurred, cv::Mat& magnitude, cv::Mat& angle_deg) {
        CV_Assert(blurred.type() == CV_32FC1);
        const int rows = blurred.rows;
        const int cols = blurred.cols;
        magnitude = cv::Mat(rows, cols, CV_32FC1);
        angle_deg = cv::Mat(rows, cols, CV_32FC1);

        const std::array<std::array<double, 3>, 3> gx_k = {{
            {{-1.0, 0.0, 1.0}},
            {{-2.0, 0.0, 2.0}},
            {{-1.0, 0.0, 1.0}}
        }};

        const std::array<std::array<double, 3>, 3> gy_k = {{
            {{-1.0, -2.0, -1.0}},
            {{ 0.0,  0.0,  0.0}},
            {{ 1.0,  2.0,  1.0}}
        }};

        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                float* mag_row = magnitude.ptr<float>(r);
                float* ang_row = angle_deg.ptr<float>(r);
                for (int c = 0; c < cols; ++c) {
                    double gx = 0.0;
                    double gy = 0.0;
                    for (int kr = -1; kr <= 1; ++kr) {
                        int sr = std::clamp(r + kr, 0, rows - 1);
                        const float* in_row = blurred.ptr<float>(sr);
                        for (int kc = -1; kc <= 1; ++kc) {
                            int sc = std::clamp(c + kc, 0, cols - 1);
                            double val = static_cast<double>(in_row[sc]);
                            gx += val * gx_k[kr + 1][kc + 1];
                            gy += val * gy_k[kr + 1][kc + 1];
                        }
                    }
                    mag_row[c] = static_cast<float>(std::hypot(gx, gy));
                    double deg = std::atan2(gy, gx) * (180.0 / CV_PI);
                    if (deg < 0.0) deg += 180.0;
                    ang_row[c] = static_cast<float>(deg);
                }
            }
        };

        runParallelRows(rows, worker);
    }

    static cv::Mat nonMaxSuppression(const cv::Mat& magnitude, const cv::Mat& angle_deg) {
        CV_Assert(magnitude.type() == CV_32FC1 && angle_deg.type() == CV_32FC1);
        const int rows = magnitude.rows;
        const int cols = magnitude.cols;
        cv::Mat out = cv::Mat::zeros(rows, cols, CV_32FC1);

        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                float* out_row = out.ptr<float>(r);
                for (int c = 0; c < cols; ++c) {
                    float ang = angle_deg.at<float>(r, c);
                    float mag = magnitude.at<float>(r, c);
                    float n1 = 0.0f;
                    float n2 = 0.0f;

                    if ((ang >= 0.0f && ang < 22.5f) || (ang >= 157.5f && ang <= 180.0f)) {
                        int c_prev = std::max(0, c - 1);
                        int c_next = std::min(cols - 1, c + 1);
                        n1 = magnitude.at<float>(r, c_prev);
                        n2 = magnitude.at<float>(r, c_next);
                    } else if (ang >= 22.5f && ang < 67.5f) {
                        int r_up = std::max(0, r - 1);
                        int r_dn = std::min(rows - 1, r + 1);
                        int c_lt = std::max(0, c - 1);
                        int c_rt = std::min(cols - 1, c + 1);
                        n1 = magnitude.at<float>(r_up, c_rt);
                        n2 = magnitude.at<float>(r_dn, c_lt);
                    } else if (ang >= 67.5f && ang < 112.5f) {
                        int r_up = std::max(0, r - 1);
                        int r_dn = std::min(rows - 1, r + 1);
                        n1 = magnitude.at<float>(r_up, c);
                        n2 = magnitude.at<float>(r_dn, c);
                    } else {
                        int r_up = std::max(0, r - 1);
                        int r_dn = std::min(rows - 1, r + 1);
                        int c_lt = std::max(0, c - 1);
                        int c_rt = std::min(cols - 1, c + 1);
                        n1 = magnitude.at<float>(r_up, c_lt);
                        n2 = magnitude.at<float>(r_dn, c_rt);
                    }

                    out_row[c] = (mag >= n1 && mag >= n2) ? mag : 0.0f;
                }
            }
        };

        runParallelRows(rows, worker);
        return out;
    }

    static cv::Mat hysteresisThresholding(const cv::Mat& nms, float low_thresh, float high_thresh) {
        CV_Assert(nms.type() == CV_32FC1);
        const int rows = nms.rows;
        const int cols = nms.cols;

        constexpr uint8_t STRONG = 255;
        constexpr uint8_t WEAK = 80;

        cv::Mat map(rows, cols, CV_8UC1, cv::Scalar(0));
        for (int r = 0; r < rows; ++r) {
            const float* in_row = nms.ptr<float>(r);
            uint8_t* m_row = map.ptr<uint8_t>(r);
            for (int c = 0; c < cols; ++c) {
                float v = in_row[c];
                if (v >= high_thresh) {
                    m_row[c] = STRONG;
                } else if (v >= low_thresh) {
                    m_row[c] = WEAK;
                }
            }
        }

        bool changed = true;
        while (changed) {
            changed = false;
            for (int r = 1; r < rows - 1; ++r) {
                uint8_t* m_row = map.ptr<uint8_t>(r);
                for (int c = 1; c < cols - 1; ++c) {
                    if (m_row[c] == WEAK) {
                        bool connected = false;
                        for (int dr = -1; dr <= 1 && !connected; ++dr) {
                            const uint8_t* nb_row = map.ptr<uint8_t>(r + dr);
                            for (int dc = -1; dc <= 1; ++dc) {
                                if (dr == 0 && dc == 0) continue;
                                if (nb_row[c + dc] == STRONG) {
                                    connected = true;
                                    break;
                                }
                            }
                        }
                        if (connected) {
                            m_row[c] = STRONG;
                            changed = true;
                        }
                    }
                }
            }
        }

        cv::Mat edges(rows, cols, CV_8UC1, cv::Scalar(0));
        for (int r = 0; r < rows; ++r) {
            const uint8_t* m_row = map.ptr<uint8_t>(r);
            uint8_t* e_row = edges.ptr<uint8_t>(r);
            for (int c = 0; c < cols; ++c) {
                e_row[c] = (m_row[c] == STRONG) ? 255 : 0;
            }
        }
        return edges;
    }

private:
    template <typename Func>
    static void runParallelRows(int rows, Func&& fn) {
        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> pool;
        int chunk = (rows + static_cast<int>(n_threads) - 1) / static_cast<int>(n_threads);

        for (unsigned int t = 0; t < n_threads; ++t) {
            int s = static_cast<int>(t) * chunk;
            int e = std::min(rows, s + chunk);
            if (s < e) {
                pool.emplace_back(fn, s, e);
            }
        }
        for (auto& th : pool) {
            th.join();
        }
    }
};

int main() {
    cv::Mat src = cv::imread("/content/charlie.jpeg", cv::IMREAD_GRAYSCALE);
    if (src.empty()) {
        std::cerr << "[HATA] /content/charlie.jpeg bulunamadi!" << std::endl;
        return 1;
    }

    cv::TickMeter tm;
    tm.start();

    cv::Mat blurred = ManualCannyDetector::gaussianBlur5x5(src);
    cv::Mat magnitude, angle_deg;
    ManualCannyDetector::sobelGradient(blurred, magnitude, angle_deg);
    cv::Mat suppressed = ManualCannyDetector::nonMaxSuppression(magnitude, angle_deg);
    cv::Mat final_edges = ManualCannyDetector::hysteresisThresholding(suppressed, 45.0f, 130.0f);

    tm.stop();

    cv::Mat blurred_8u, mag_8u, nms_8u;
    blurred.convertTo(blurred_8u, CV_8UC1);
    cv::normalize(magnitude, mag_8u, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::normalize(suppressed, nms_8u, 0, 255, cv::NORM_MINMAX, CV_8UC1);

    cv::imwrite("/content/canny_1_gauss5x5.png", blurred_8u);
    cv::imwrite("/content/canny_2_sobel_mag.png", mag_8u);
    cv::imwrite("/content/canny_3_nms.png", nms_8u);
    cv::imwrite("/content/canny_4_final.png", final_edges);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[BILGI] Girdi Boyutu            : " << src.cols << "x" << src.rows << "\n";
    std::cout << "[OK] Manuel Canny Suresi        : " << tm.getTimeMilli() << " ms\n";
    std::cout << "[OK] Cikti Dosyalari            : canny_1_gauss5x5.png, canny_2_sobel_mag.png, canny_3_nms.png, canny_4_final.png\n";
    return 0;
}
