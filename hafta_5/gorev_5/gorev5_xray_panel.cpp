#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <thread>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

static bool isImageExt(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp");
}

class XrayColorizer {
public:
    static cv::Mat toGrayCustom(const cv::Mat& src) {
        CV_Assert(src.type() == CV_8UC3);
        const int rows = src.rows;
        const int cols = src.cols;
        cv::Mat gray(rows, cols, CV_8UC1);

        unsigned int n_threads = std::max(1u, std::thread::hardware_concurrency());
        auto worker = [&](int r_start, int r_end) {
            for (int r = r_start; r < r_end; ++r) {
                const cv::Vec3b* src_row = src.ptr<cv::Vec3b>(r);
                uchar* dst_row = gray.ptr<uchar>(r);
                for (int c = 0; c < cols; ++c) {
                    float b = static_cast<float>(src_row[c][0]);
                    float g = static_cast<float>(src_row[c][1]);
                    float r_val = static_cast<float>(src_row[c][2]);
                    float y = 0.114f * b + 0.587f * g + 0.299f * r_val;
                    long rounded = std::lround(y);
                    dst_row[c] = static_cast<uchar>(std::clamp(rounded, 0L, 255L));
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

    static cv::Mat buildSideBySidePanel(const cv::Mat& orig_bgr, const cv::Mat& colored_bgr) {
        const int w = orig_bgr.cols;
        const int h = orig_bgr.rows;
        cv::Mat panel(h, w * 2, CV_8UC3);

        orig_bgr.copyTo(panel(cv::Rect(0, 0, w, h)));
        colored_bgr.copyTo(panel(cv::Rect(w, 0, w, h)));

        cv::putText(panel, "Orijinal Resim", cv::Point(20, 35),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        cv::putText(panel, "Guvenlik Renklendirmesi (JET)", cv::Point(w + 20, 35),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        return panel;
    }
};

static std::vector<fs::path> collectFiveImages() {
    std::vector<fs::path> found;

    const fs::path secili_dir = "/content/xray_secili";
    if (fs::exists(secili_dir) && fs::is_directory(secili_dir)) {
        for (const auto& entry : fs::directory_iterator(secili_dir)) {
            if (entry.is_regular_file() && isImageExt(entry.path())) {
                found.push_back(entry.path());
            }
        }
        std::sort(found.begin(), found.end());
    }

    if (found.empty()) {
        for (int i = 1; i <= 5; ++i) {
            fs::path p = "/content/test" + std::to_string(i) + ".jpg";
            if (fs::exists(p)) {
                found.push_back(p);
            }
        }
    }

    if (found.empty()) {
        fs::create_directories(secili_dir);
        for (int idx = 1; idx <= 5; ++idx) {
            cv::Mat img(480, 640, CV_8UC3, cv::Scalar(24, 28, 34));
            for (int y = 0; y < img.rows; ++y) {
                int base_v = 18 + (y * 32) / img.rows;
                img.row(y).setTo(cv::Scalar(base_v, base_v + 4, base_v + 7));
            }
            cv::rectangle(img, cv::Point(75 + idx * 10, 85), cv::Point(310 + idx * 14, 345),
                          cv::Scalar(82, 118, 152), cv::FILLED);
            cv::circle(img, cv::Point(435 - idx * 8, 225), 62 + idx * 4,
                       cv::Scalar(185, 145, 75), cv::FILLED);
            cv::line(img, cv::Point(55, 125 + idx * 20), cv::Point(585, 355 - idx * 14),
                     cv::Scalar(235, 235, 235), 3);

            fs::path out_p = secili_dir / ("test" + std::to_string(idx) + ".jpg");
            cv::imwrite(out_p.string(), img);
            found.push_back(out_p);
        }
    }

    if (found.size() > 5) {
        found.resize(5);
    }
    return found;
}

int main() {
    const fs::path out_dir = "/content/gorev5_cikti";
    fs::remove_all(out_dir);
    fs::create_directories(out_dir);

    std::vector<fs::path> inputs = collectFiveImages();

    for (size_t i = 0; i < inputs.size(); ++i) {
        cv::Mat src = cv::imread(inputs[i].string(), cv::IMREAD_COLOR);
        if (src.empty()) {
            std::cerr << "[HATA] " << inputs[i].string() << " okunamadi! Atlaniyor.\n";
            continue;
        }

        cv::Mat gray = XrayColorizer::toGrayCustom(src);

        cv::Mat pseudo_color;
        cv::applyColorMap(gray, pseudo_color, cv::COLORMAP_JET);

        cv::Mat panel = XrayColorizer::buildSideBySidePanel(src, pseudo_color);

        std::string idx_str = std::to_string(i + 1);
        std::string panel_path = "/content/test" + idx_str + "_results.png";
        std::string gray_path = (out_dir / ("test" + idx_str + "_gray.png")).string();
        std::string jet_path = (out_dir / ("test" + idx_str + "_jet.png")).string();

        cv::imwrite(panel_path, panel);
        cv::imwrite(gray_path, gray);
        cv::imwrite(jet_path, pseudo_color);

        std::cout << "[OK] " << panel_path << " | " << gray_path << " | " << jet_path << "\n";
    }

    return 0;
}
