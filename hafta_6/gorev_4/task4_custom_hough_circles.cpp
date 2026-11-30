#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

struct CircleCandidate {
    int cx;
    int cy;
    int radius;
    int votes;
};

static cv::Mat createOriginalCirclesImage() {
    cv::Mat img(400, 400, CV_8UC3, cv::Scalar(242, 242, 242));

    cv::circle(img, cv::Point(120, 125), 48, cv::Scalar(25, 25, 25), 4, cv::LINE_AA);
    cv::circle(img, cv::Point(280, 140), 36, cv::Scalar(35, 35, 35), 4, cv::LINE_AA);
    cv::circle(img, cv::Point(200, 270), 60, cv::Scalar(20, 20, 20), 4, cv::LINE_AA);
    cv::circle(img, cv::Point(95, 315), 28, cv::Scalar(30, 30, 30), 3, cv::LINE_AA);

    return img;
}

int main() {
    // Orijinal goruntu (mevcutsa okunur, yoksa olusturulur ve kaydedilir)
    const std::string orig_path = "/content/task4_orijinal.png";
    cv::Mat src = cv::imread("/content/task3_circles_input.png", cv::IMREAD_COLOR);
    if (src.empty()) {
        src = createOriginalCirclesImage();
    }
    cv::imwrite(orig_path, src);

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // 1. Canny ile kenar bulma + 3x3 median filtre
    cv::Mat edges_raw, edges;
    cv::Canny(gray, edges_raw, 60.0, 160.0);
    cv::medianBlur(edges_raw, edges, 3);

    const int width = edges.cols;
    const int height = edges.rows;

    // 2. Sin ve cos degerlerini bastan hesaplayip bellekte tutma (0..359 derece)
    const int num_angles = 360;
    std::vector<double> cos_lut(num_angles);
    std::vector<double> sin_lut(num_angles);
    for (int deg = 0; deg < num_angles; ++deg) {
        double rad = static_cast<double>(deg) * CV_PI / 180.0;
        cos_lut[deg] = std::cos(rad);
        sin_lut[deg] = std::sin(rad);
    }

    // 3. 3-Boyutlu Oylama Matrisi: [radius_idx][cy][cx]
    const int r_min = 24;
    const int r_max = 88;
    const int r_step = 2;
    std::vector<int> radii;
    for (int r = r_min; r <= r_max; r += r_step) {
        radii.push_back(r);
    }
    const int num_r = static_cast<int>(radii.size());

    std::vector<std::vector<std::vector<int>>> acc3d(
        num_r, std::vector<std::vector<int>>(height, std::vector<int>(width, 0))
    );

    // Kenar piksellerini topla
    std::vector<cv::Point> edge_pixels;
    for (int y = 0; y < height; ++y) {
        const uchar* row = edges.ptr<uchar>(y);
        for (int x = 0; x < width; ++x) {
            if (row[x] > 0) {
                edge_pixels.emplace_back(x, y);
            }
        }
    }

    // 4. Acik 3B oylama islemi: a = x - r*cos(theta), b = y - r*sin(theta)
    long long total_votes = 0;
    for (int ri = 0; ri < num_r; ++ri) {
        const int r = radii[ri];
        const double rd = static_cast<double>(r);

        for (const auto& pt : edge_pixels) {
            const double xe = static_cast<double>(pt.x);
            const double ye = static_cast<double>(pt.y);

            for (int deg = 0; deg < num_angles; deg += 2) {
                int cx = static_cast<int>(std::lround(xe - rd * cos_lut[deg]));
                int cy = static_cast<int>(std::lround(ye - rd * sin_lut[deg]));
                if (cx >= 0 && cx < width && cy >= 0 && cy < height) {
                    acc3d[ri][cy][cx] += 1;
                    ++total_votes;
                }
            }
        }
    }

    // 5. Esik degere gore cember adaylarini secme (3x3 yerel maksimum bastirma ile)
    const int vote_threshold = 55;
    std::vector<CircleCandidate> candidates;

    int best_ri = 0;
    int best_slice_max = -1;

    for (int ri = 0; ri < num_r; ++ri) {
        const int r = radii[ri];
        int slice_max = 0;

        for (int cy = 0; cy < height; ++cy) {
            for (int cx = 0; cx < width; ++cx) {
                int v = acc3d[ri][cy][cx];
                if (v > slice_max) {
                    slice_max = v;
                }
            }
        }
        if (slice_max > best_slice_max) {
            best_slice_max = slice_max;
            best_ri = ri;
        }

        for (int cy = 1; cy < height - 1; ++cy) {
            for (int cx = 1; cx < width - 1; ++cx) {
                int v = acc3d[ri][cy][cx];
                if (v < vote_threshold) {
                    continue;
                }

                bool is_local_max = true;
                for (int dy = -1; dy <= 1 && is_local_max; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (acc3d[ri][cy + dy][cx + dx] > v) {
                            is_local_max = false;
                            break;
                        }
                    }
                }

                if (is_local_max) {
                    candidates.push_back({cx, cy, r, v});
                }
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const CircleCandidate& a, const CircleCandidate& b) {
                  return a.votes > b.votes;
              });

    std::vector<CircleCandidate> selected;
    const double min_center_dist = 30.0;
    for (const auto& cand : candidates) {
        bool too_close = false;
        for (const auto& kept : selected) {
            if (std::hypot(cand.cx - kept.cx, cand.cy - kept.cy) < min_center_dist) {
                too_close = true;
                break;
            }
        }
        if (!too_close) {
            selected.push_back(cand);
        }
    }

    // 6. En yuksek oya sahip yaricap diliminin 2B oylama matrisini kaydet
    cv::Mat slice_mat(height, width, CV_32SC1);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            slice_mat.at<int>(y, x) = acc3d[best_ri][y][x];
        }
    }
    cv::Mat slice_norm, slice_heatmap;
    cv::normalize(slice_mat, slice_norm, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::applyColorMap(slice_norm, slice_heatmap, cv::COLORMAP_JET);

    // 7. Bulunan cemberleri orijinal resim uzerine cizme
    cv::Mat drawn = src.clone();
    for (const auto& c : selected) {
        cv::circle(drawn, cv::Point(c.cx, c.cy), c.radius, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);
        cv::circle(drawn, cv::Point(c.cx, c.cy), 4, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
    }

    // 3'lu karsilastirma paneli
    cv::Mat edges_bgr;
    cv::cvtColor(edges, edges_bgr, cv::COLOR_GRAY2BGR);

    cv::Mat panel(height, width * 3, CV_8UC3);
    edges_bgr.copyTo(panel(cv::Rect(0, 0, width, height)));
    slice_heatmap.copyTo(panel(cv::Rect(width, 0, width, height)));
    drawn.copyTo(panel(cv::Rect(width * 2, 0, width, height)));

    cv::putText(panel, "1. Kenar Goruntusu", cv::Point(12, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);
    cv::putText(panel, "2. 3B Dilim (r=" + std::to_string(radii[best_ri]) + ")", cv::Point(width + 12, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2);
    cv::putText(panel, "3. Bulunan Cemberler", cv::Point(width * 2 + 12, 28),
                cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 0, 0), 2);

    cv::imwrite("/content/task4_edges.png", edges);
    cv::imwrite("/content/task4_acc3d_best_slice_heatmap.png", slice_heatmap);
    cv::imwrite("/content/task4_detected_circles.png", drawn);
    cv::imwrite("/content/task4_hough_circles_results.png", panel);

    std::cout << "==================================================\n";
    std::cout << "Kenar Piksel Sayisi   : " << edge_pixels.size() << "\n";
    std::cout << "3B Oylama Uzayi       : " << num_r << " x " << height << " x " << width << "\n";
    std::cout << "Toplam Verilen Oy     : " << total_votes << "\n";
    std::cout << "Esik Deger            : " << vote_threshold << "\n";
    std::cout << "Tespit Edilen Cember  : " << selected.size() << "\n";
    for (size_t i = 0; i < selected.size(); ++i) {
        const auto& c = selected[i];
        std::cout << "  Cember " << (i + 1)
                  << " -> Merkez: (" << c.cx << ", " << c.cy << ")"
                  << ", r: " << c.radius << ", Oy: " << c.votes << "\n";
    }
    std::cout << "==================================================\n";
    return 0;
}
