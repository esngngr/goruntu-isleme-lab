#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct ConcentricCircleGroup {
    int a;
    int b;
    int total_center_votes;
    std::vector<int> radii;
};

int main() {
    // 1. Orijinal dart goruntusunu oku
    const std::string orig_path = "/content/task5_orijinal.png";
    cv::Mat src = cv::imread(orig_path, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "[HATA] /content/task5_orijinal.png okunamadi!" << std::endl;
        return 1;
    }

    // 2. Gri donusum, 3x3 hafif Gauss filtresi ve Canny(30, 90)
    cv::Mat gray, blurred, edges;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(3, 3), 1.0);
    cv::Canny(blurred, edges, 30, 90);

    const int width = edges.cols;
    const int height = edges.rows;

    const int min_r = 15;
    const int max_r = std::min(width, height) / 2;
    const int num_radii = max_r - min_r + 1;
    const int num_thetas = 360;

    // 3. Sin ve cos lookup tablolarini bastan hesaplayip bellekte tutma
    std::vector<double> cos_lut(num_thetas);
    std::vector<double> sin_lut(num_thetas);
    for (int t = 0; t < num_thetas; ++t) {
        double rad = static_cast<double>(t) * M_PI / 180.0;
        cos_lut[t] = std::cos(rad);
        sin_lut[t] = std::sin(rad);
    }

    // 4. 3D ve 2D Merkez Oylama Matrisleri
    const size_t plane_size = static_cast<size_t>(width) * height;
    std::vector<int> accum_3d(static_cast<size_t>(num_radii) * plane_size, 0);
    std::vector<int> accum_center(plane_size, 0);

    auto get_accum_3d = [&](int a, int b, int r_idx) -> int& {
        return accum_3d[static_cast<size_t>(r_idx) * plane_size + static_cast<size_t>(b) * width + a];
    };

    auto get_accum_center = [&](int a, int b) -> int& {
        return accum_center[static_cast<size_t>(b) * width + a];
    };

    // 5. Es merkezli oylama islemi
    std::cout << "[1/4] Dartboard uzerinde es merkezli Hough oylamasi yapiliyor..." << std::endl;
    int max_center_vote_found = 0;

    for (int y = 0; y < height; ++y) {
        const uchar* edge_row = edges.ptr<uchar>(y);
        for (int x = 0; x < width; ++x) {
            if (edge_row[x] > 0) {
                for (int r_idx = 0; r_idx < num_radii; ++r_idx) {
                    int r = min_r + r_idx;
                    for (int t = 0; t < num_thetas; t += 2) {
                        int a = static_cast<int>(std::round(x - r * cos_lut[t]));
                        int b = static_cast<int>(std::round(y - r * sin_lut[t]));

                        if (a >= 0 && a < width && b >= 0 && b < height) {
                            get_accum_3d(a, b, r_idx)++;
                            int current_votes = ++get_accum_center(a, b);
                            if (current_votes > max_center_vote_found) {
                                max_center_vote_found = current_votes;
                            }
                        }
                    }
                }
            }
        }
    }

    std::cout << "[BILGI] Akumulatorde kaydedilen EN YUKSEK merkez oyu: " << max_center_vote_found << std::endl;

    // 6. Dinamik esikleme (%50) ve 15x15 NMS penceresi (nms_window = 7)
    const int center_threshold = static_cast<int>(max_center_vote_found * 0.50);
    const int layer_threshold = 25;
    const int nms_window = 7;

    std::vector<ConcentricCircleGroup> candidate_groups;

    std::cout << "[2/4] Dinamik NMS ile merkezler tespit ediliyor..." << std::endl;
    for (int b = nms_window; b < height - nms_window; ++b) {
        for (int a = nms_window; a < width - nms_window; ++a) {
            int center_votes = get_accum_center(a, b);

            if (center_votes >= center_threshold) {
                bool is_center_max = true;
                for (int db = -nms_window; db <= nms_window && is_center_max; ++db) {
                    for (int da = -nms_window; da <= nms_window && is_center_max; ++da) {
                        if (da == 0 && db == 0) continue;
                        if (get_accum_center(a + da, b + db) > center_votes) {
                            is_center_max = false;
                        }
                    }
                }

                if (is_center_max) {
                    std::vector<int> valid_radii;
                    for (int r_idx = 0; r_idx < num_radii; ++r_idx) {
                        int r_votes = get_accum_3d(a, b, r_idx);
                        if (r_votes >= layer_threshold) {
                            bool is_r_max = true;
                            if (r_idx > 0 && get_accum_3d(a, b, r_idx - 1) > r_votes) is_r_max = false;
                            if (r_idx < num_radii - 1 && get_accum_3d(a, b, r_idx + 1) > r_votes) is_r_max = false;

                            if (is_r_max) {
                                int current_r = min_r + r_idx;
                                if (valid_radii.empty() || (current_r - valid_radii.back() > 8)) {
                                    valid_radii.push_back(current_r);
                                }
                            }
                        }
                    }

                    if (!valid_radii.empty()) {
                        candidate_groups.push_back({a, b, center_votes, valid_radii});
                    }
                }
            }
        }
    }

    std::sort(candidate_groups.begin(), candidate_groups.end(),
              [](const ConcentricCircleGroup& g1, const ConcentricCircleGroup& g2) {
                  return g1.total_center_votes > g2.total_center_votes;
              });

    std::vector<ConcentricCircleGroup> final_groups;
    if (!candidate_groups.empty()) {
        final_groups.push_back(candidate_groups[0]);
    }

    // 7. Ana merkez ve es merkezli halkalari cizme
    std::cout << "[3/4] Ana merkez ve es merkezli halkalar ciziliyor..." << std::endl;
    cv::Mat result_img = src.clone();

    int total_rings_drawn = 0;
    for (const auto& group : final_groups) {
        cv::circle(result_img, cv::Point(group.a, group.b), 5, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);

        for (size_t i = 0; i < group.radii.size(); ++i) {
            int r = group.radii[i];
            cv::Scalar color;
            if (i % 4 == 0) color = cv::Scalar(0, 255, 0);
            else if (i % 4 == 1) color = cv::Scalar(0, 255, 255);
            else if (i % 4 == 2) color = cv::Scalar(255, 255, 0);
            else color = cv::Scalar(255, 0, 255);

            cv::circle(result_img, cv::Point(group.a, group.b), r, color, 2, cv::LINE_AA);
            total_rings_drawn++;
        }
    }

    // Merkez oylama haritasi ciktisi
    cv::Mat center_mat(height, width, CV_32SC1, accum_center.data());
    cv::Mat center_norm, center_heatmap;
    cv::normalize(center_mat, center_norm, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::applyColorMap(center_norm, center_heatmap, cv::COLORMAP_JET);

    cv::imwrite("/content/task5_kenarlar.png", edges);
    cv::imwrite("/content/task5_oylama_merkezi.png", center_heatmap);
    cv::imwrite("/content/task5_sonuc.png", result_img);

    std::cout << "==================================================\n";
    std::cout << "  DINAMIK ESIKLI DARTBOARD ES MERKEZLI HOUGH\n";
    std::cout << "==================================================\n";
    std::cout << "Tespit Edilen Merkez Sayisi : " << final_groups.size() << "\n";
    if (!final_groups.empty()) {
        std::cout << "Ana Merkez Koordinati       : (" << final_groups[0].a << ", " << final_groups[0].b << ")\n";
        std::cout << "Merkezin Aldigi Toplam Oy   : " << final_groups[0].total_center_votes << "\n";
        std::cout << "Dinamik Merkez Esigi (%50)  : " << center_threshold << "\n";
    }
    std::cout << "Cizilen Halka Sayisi         : " << total_rings_drawn << "\n";
    std::cout << "[OK] Kaydedildi -> /content/task5_sonuc.png\n";
    std::cout << "==================================================\n";

    return 0;
}
