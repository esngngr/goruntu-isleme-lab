#include <algorithm>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace {

cv::Mat buildRedMaskHSV(const cv::Mat& bgr) {
    cv::Mat hsv, mask1, mask2, red_mask;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

    cv::inRange(hsv, cv::Scalar(0, 85, 60), cv::Scalar(10, 255, 255), mask1);
    cv::inRange(hsv, cv::Scalar(170, 85, 60), cv::Scalar(179, 255, 255), mask2);
    cv::bitwise_or(mask1, mask2, red_mask);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(red_mask, red_mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(red_mask, red_mask, cv::MORPH_OPEN, kernel);
    return red_mask;
}

cv::Mat fitToTile(const cv::Mat& src, const cv::Size& sz, const std::string& tag) {
    cv::Mat tile(sz, CV_8UC3, cv::Scalar(28, 28, 32));
    if (src.empty()) return tile;

    cv::Mat work = src.clone();
    if (work.channels() == 1) {
        cv::cvtColor(work, work, cv::COLOR_GRAY2BGR);
    }

    double scale = std::min(static_cast<double>(sz.width) / work.cols,
                            static_cast<double>(sz.height) / work.rows);
    int nw = std::max(1, static_cast<int>(work.cols * scale));
    int nh = std::max(1, static_cast<int>(work.rows * scale));

    cv::Mat resized;
    cv::resize(work, resized, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);

    int ox = (sz.width - nw) / 2;
    int oy = (sz.height - nh) / 2;
    resized.copyTo(tile(cv::Rect(ox, oy, nw, nh)));

    cv::rectangle(tile, cv::Rect(0, 0, sz.width, 26), cv::Scalar(15, 15, 18), -1);
    cv::putText(tile, tag, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(240, 240, 240), 1);
    return tile;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "[HATA] En az bir gorsel verilmeli.\n";
        return 1;
    }

    const std::string out_dir = "/content/w9_gorev7_out";
    const cv::Size tile_sz(320, 240);
    std::vector<cv::Mat> rows;

    for (int i = 1; i < argc; ++i) {
        cv::Mat src = cv::imread(argv[i], cv::IMREAD_COLOR);
        if (src.empty()) continue;

        cv::Mat red_mask = buildRedMaskHSV(src);
        cv::Mat masked_bgr;
        cv::bitwise_and(src, src, masked_bgr, red_mask);

        cv::Mat gray, blurred;
        cv::cvtColor(masked_bgr, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, blurred, cv::Size(9, 9), 2.0);

        std::vector<cv::Vec3f> circles;
        int min_dist = std::max(20, src.rows / 8);
        int min_r = std::max(10, std::min(src.rows, src.cols) / 28);
        int max_r = std::max(min_r + 16, std::min(src.rows, src.cols) / 3);

        cv::HoughCircles(blurred, circles, cv::HOUGH_GRADIENT, 1.2,
                         static_cast<double>(min_dist), 110.0, 22.0, min_r, max_r);

        cv::Mat detected = src.clone();
        cv::Mat roi_view(src.size(), CV_8UC3, cv::Scalar(20, 20, 24));
        bool any_roi = false;

        for (const auto& c : circles) {
            int cx = cvRound(c[0]);
            int cy = cvRound(c[1]);
            int r = cvRound(c[2]);
            cv::circle(detected, cv::Point(cx, cy), r, cv::Scalar(0, 255, 0), 3);
            cv::circle(detected, cv::Point(cx, cy), 4, cv::Scalar(255, 0, 0), -1);

            cv::Rect roi(cx - r, cy - r, r * 2, r * 2);
            roi &= cv::Rect(0, 0, src.cols, src.rows);
            if (roi.width > 6 && roi.height > 6) {
                src(roi).copyTo(roi_view(roi));
                any_roi = true;
            }
        }
        if (!any_roi) {
            roi_view = masked_bgr.clone();
        }

        cv::Mat t1 = fitToTile(src, tile_sz, "#" + std::to_string(i) + " 1-Orijinal");
        cv::Mat t2 = fitToTile(red_mask, tile_sz, "#" + std::to_string(i) + " 2-Maske");
        cv::Mat t3 = fitToTile(detected, tile_sz, "#" + std::to_string(i) + " 3-Tespit");
        cv::Mat t4 = fitToTile(roi_view, tile_sz, "#" + std::to_string(i) + " 4-ROI");

        cv::Mat row;
        cv::hconcat(std::vector<cv::Mat>{t1, t2, t3, t4}, row);
        rows.push_back(row);
    }

    if (rows.empty()) {
        std::cerr << "[HATA] Islenebilir gorsel bulunamadi.\n";
        return 1;
    }

    cv::Mat all_in_one;
    cv::vconcat(rows, all_in_one);
    cv::imwrite(out_dir + "/tum_gorseller_4lu_toplu.png", all_in_one);

    std::cout << "Kaydedildi: " << out_dir << "/tum_gorseller_4lu_toplu.png (" << rows.size() << " gorsel)\n";
    return 0;
}
