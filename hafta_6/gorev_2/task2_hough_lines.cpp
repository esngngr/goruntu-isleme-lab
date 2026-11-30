#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

struct DetectedLine {
    double rho;
    double theta;
    int votes;
};

static cv::Mat createSyntheticLinesInput() {
    cv::Mat img(512, 512, CV_8UC3, cv::Scalar(245, 245, 245));

    // Yatay ve dikey belirgin dogrular
    std::vector<int> coords = {64, 160, 256, 352, 448};
    for (size_t i = 0; i < coords.size(); ++i) {
        int c = coords[i];
        int thick = (i == 0 || i == 2 || i == 4) ? 4 : 2;
        cv::line(img, cv::Point(40, c), cv::Point(472, c), cv::Scalar(20, 20, 20), thick);
        cv::line(img, cv::Point(c, 40), cv::Point(c, 472), cv::Scalar(20, 20, 20), thick);
    }

    // Capraz dogrular
    cv::line(img, cv::Point(64, 64), cv::Point(448, 448), cv::Scalar(35, 35, 35), 2);
    cv::line(img, cv::Point(448, 64), cv::Point(64, 448), cv::Scalar(35, 35, 35), 2);

    return img;
}

int main() {
    const std::string input_path = "/content/task2_hough_lines_input.png";
    cv::Mat src = createSyntheticLinesInput();
    cv::imwrite(input_path, src);

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // 1. Canny kenar bulma + 3x3 median filtre
    cv::Mat edges_raw, edges;
    cv::Canny(gray, edges_raw, 50.0, 150.0);
    cv::medianBlur(edges_raw, edges, 3);

    const int width = edges.cols;
    const int height = edges.rows;
    const int diag_len = static_cast<int>(std::ceil(std::hypot(width, height)));

    // 2. Sin ve cos degerlerini bastan hesaplayip bellekte tutma (0..179 derece)
    const int num_thetas = 180;
    std::vector<double> thetas(num_thetas);
    std::vector<double> cos_lut(num_thetas);
    std::vector<double> sin_lut(num_thetas);

    for (int t = 0; t < num_thetas; ++t) {
        double rad = static_cast<double>(t) * CV_PI / 180.0;
        thetas[t] = rad;
        cos_lut[t] = std::cos(rad);
        sin_lut[t] = std::sin(rad);
    }

    // 3. 2-Boyutlu Oylama Matrisi (rho x theta)
    const int num_rhos = 2 * diag_len + 1;
    cv::Mat accumulator = cv::Mat::zeros(num_rhos, num_thetas, CV_32SC1);

    // 4. Acik oylama islemi
    long long total_votes = 0;
    for (int y = 0; y < height; ++y) {
        const uchar* row = edges.ptr<uchar>(y);
        for (int x = 0; x < width; ++x) {
            if (row[x] > 0) {
                for (int t = 0; t < num_thetas; ++t) {
                    double rho = static_cast<double>(x) * cos_lut[t] +
                                 static_cast<double>(y) * sin_lut[t];
                    int rho_idx = static_cast<int>(std::lround(rho)) + diag_len;
                    if (rho_idx >= 0 && rho_idx < num_rhos) {
                        accumulator.at<int>(rho_idx, t) += 1;
                        ++total_votes;
                    }
                }
            }
        }
    }

    // 5. Oylama matrisini resim olarak kaydetme
    double min_v = 0.0, max_v = 0.0;
    cv::minMaxLoc(accumulator, &min_v, &max_v);

    cv::Mat acc_norm, acc_heatmap;
    cv::normalize(accumulator, acc_norm, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::applyColorMap(acc_norm, acc_heatmap, cv::COLORMAP_JET);

    // 6. Esik degere gore tepe noktalari (yerel maksimum bastirma ile)
    const int threshold = std::max(80, static_cast<int>(max_v * 0.45));
    std::vector<DetectedLine> lines;

    for (int r = 1; r < num_rhos - 1; ++r) {
        for (int t = 1; t < num_thetas - 1; ++t) {
            int v = accumulator.at<int>(r, t);
            if (v < threshold) {
                continue;
            }
            bool is_peak = true;
            for (int dr = -2; dr <= 2 && is_peak; ++dr) {
                for (int dt = -2; dt <= 2; ++dt) {
                    if (dr == 0 && dt == 0) continue;
                    int nr = r + dr;
                    int nt = t + dt;
                    if (nr >= 0 && nr < num_rhos && nt >= 0 && nt < num_thetas) {
                        if (accumulator.at<int>(nr, nt) > v) {
                            is_peak = false;
                            break;
                        }
                    }
                }
            }
            if (is_peak) {
                lines.push_back({static_cast<double>(r - diag_len), thetas[t], v});
            }
        }
    }

    // 7. Bulunan dogrulari orijinal resim uzerinde cizme
    cv::Mat drawn = src.clone();
    for (const auto& ln : lines) {
        double a = std::cos(ln.theta);
        double b = std::sin(ln.theta);
        double x0 = a * ln.rho;
        double y0 = b * ln.rho;
        cv::Point pt1(cvRound(x0 + 1200.0 * (-b)), cvRound(y0 + 1200.0 * a));
        cv::Point pt2(cvRound(x0 - 1200.0 * (-b)), cvRound(y0 - 1200.0 * a));
        cv::line(drawn, pt1, pt2, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }

    // 8. 3'lu karsilastirma paneli
    cv::Mat edges_bgr, acc_panel;
    cv::cvtColor(edges, edges_bgr, cv::COLOR_GRAY2BGR);
    cv::resize(acc_heatmap, acc_panel, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);

    cv::Mat panel(height, width * 3, CV_8UC3);
    edges_bgr.copyTo(panel(cv::Rect(0, 0, width, height)));
    acc_panel.copyTo(panel(cv::Rect(width, 0, width, height)));
    drawn.copyTo(panel(cv::Rect(width * 2, 0, width, height)));

    cv::putText(panel, "1. Kenar Goruntusu", cv::Point(15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    cv::putText(panel, "2. Oylama Matrisi", cv::Point(width + 15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
    cv::putText(panel, "3. Bulunan Dogrular", cv::Point(width * 2 + 15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

    cv::imwrite("/content/task2_edges.png", edges);
    cv::imwrite("/content/task2_accumulator_gray.png", acc_norm);
    cv::imwrite("/content/task2_accumulator_heatmap.png", acc_heatmap);
    cv::imwrite("/content/task2_detected_lines.png", drawn);
    cv::imwrite("/content/task2_hough_results.png", panel);

    std::cout << "==================================================\n";
    std::cout << "Oylama Matrisi Boyutu : " << num_rhos << " x " << num_thetas << "\n";
    std::cout << "Toplam Verilen Oy     : " << total_votes << "\n";
    std::cout << "Maksimum Oy           : " << static_cast<int>(max_v) << " | Esik: " << threshold << "\n";
    std::cout << "Tespit Edilen Dogru   : " << lines.size() << "\n";
    std::cout << "==================================================\n";
    return 0;
}
