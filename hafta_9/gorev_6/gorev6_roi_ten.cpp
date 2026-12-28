#include <algorithm>
#include <fstream>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

namespace {

struct AppConfig {
    int cam_index = 0;
    cv::Size blur_ksize{5, 5};
    double delta_thresh = 24.0;
    double blob_min_area = 160.0;
    double active_min_area = 1600.0;
    cv::Scalar ycrcb_lo{0.0, 132.0, 76.0};
    cv::Scalar ycrcb_hi{255.0, 174.0, 128.0};
    cv::Vec3b mark_red{0, 0, 255};
    cv::Scalar frame_green{0.0, 255.0, 0.0};
};

cv::Mat make_blurred_gray(const cv::Mat& bgr, const cv::Size& ksize) {
    cv::Mat gray, blurred;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, ksize, 0.0);
    return blurred;
}

cv::Mat build_delta_mask(const cv::Mat& ref_gray, const cv::Mat& cur_gray, const AppConfig& cfg) {
    cv::Mat diff, bin_mask, cleaned;
    cv::absdiff(ref_gray, cur_gray, diff);
    cv::threshold(diff, bin_mask, cfg.delta_thresh, 255.0, cv::THRESH_BINARY);

    const cv::Mat open_el = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    const cv::Mat close_el = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9));

    cv::morphologyEx(bin_mask, cleaned, cv::MORPH_OPEN, open_el);
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, close_el);
    cv::dilate(cleaned, cleaned, open_el, cv::Point(-1, -1), 2);
    return cleaned;
}

bool locate_motion_box(const cv::Mat& mask, const AppConfig& cfg, cv::Rect& out_box) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        return false;
    }

    int min_x = mask.cols;
    int min_y = mask.rows;
    int max_x = 0;
    int max_y = 0;
    double area_sum = 0.0;
    bool found = false;

    for (const auto& c : contours) {
        const double area = cv::contourArea(c);
        if (area < cfg.blob_min_area) {
            continue;
        }
        const cv::Rect r = cv::boundingRect(c);
        min_x = std::min(min_x, r.x);
        min_y = std::min(min_y, r.y);
        max_x = std::max(max_x, r.x + r.width);
        max_y = std::max(max_y, r.y + r.height);
        area_sum += area;
        found = true;
    }

    if (!found || area_sum < cfg.active_min_area) {
        return false;
    }

    out_box = cv::Rect(min_x, min_y, max_x - min_x, max_y - min_y);
    return true;
}

cv::Mat mask_skin_in_box(const cv::Mat& bgr, const cv::Rect& box, const AppConfig& cfg) {
    cv::Mat full_mask = cv::Mat::zeros(bgr.size(), CV_8UC1);
    const cv::Rect clipped = box & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (clipped.empty()) {
        return full_mask;
    }

    cv::Mat ycrcb, skin;
    cv::cvtColor(bgr(clipped), ycrcb, cv::COLOR_BGR2YCrCb);
    cv::inRange(ycrcb, cfg.ycrcb_lo, cfg.ycrcb_hi, skin);

    const cv::Mat el = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(skin, skin, cv::MORPH_OPEN, el);
    cv::morphologyEx(skin, skin, cv::MORPH_CLOSE, el);

    skin.copyTo(full_mask(clipped));
    return full_mask;
}

cv::Mat process_pair(const cv::Mat& prev_bgr, const cv::Mat& curr_bgr, const AppConfig& cfg, cv::Mat& out_mask, bool& has_roi) {
    const cv::Mat prev_gray = make_blurred_gray(prev_bgr, cfg.blur_ksize);
    const cv::Mat curr_gray = make_blurred_gray(curr_bgr, cfg.blur_ksize);
    out_mask = build_delta_mask(prev_gray, curr_gray, cfg);

    cv::Mat preview = curr_bgr.clone();
    cv::Rect roi;
    has_roi = locate_motion_box(out_mask, cfg, roi);
    if (has_roi) {
        const cv::Mat skin_mask = mask_skin_in_box(curr_bgr, roi, cfg);
        preview.setTo(cfg.mark_red, skin_mask);
        cv::rectangle(preview, roi, cfg.frame_green, 2);
        cv::putText(preview, "ROI AKTIF: YCrCb ten maskesi", cv::Point(12, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.65, cfg.frame_green, 2);
    } else {
        cv::putText(preview, "DURGUN KARE: Arka plan", cv::Point(12, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0.0, 0.0, 255.0), 2);
    }
    return preview;
}

}  // namespace

int main(int argc, char** argv) {
    const AppConfig cfg;
    const std::string out_dir = "/content/w9_gorev6_out";

    if (argc >= 2) {
        cv::Mat img1 = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (img1.empty()) {
            std::cerr << "[HATA] Ilk gorsel acilamadi.\n";
            return 1;
        }

        cv::Mat img2;
        if (argc >= 3) {
            img2 = cv::imread(argv[2], cv::IMREAD_COLOR);
        }
        if (img2.empty()) {
            cv::Mat shifted;
            cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, -16, 0, 1, -22);
            cv::warpAffine(img1, shifted, M, img1.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            img2 = img1.clone();
            cv::Rect patch(img1.cols / 3, img1.rows / 4, img1.cols / 3, img1.rows / 3);
            patch &= cv::Rect(0, 0, img1.cols, img1.rows);
            if (!patch.empty()) {
                shifted(patch).copyTo(img2(patch));
            }
        } else if (img2.size() != img1.size()) {
            cv::resize(img2, img2, img1.size());
        }

        cv::Mat mask, preview;
        bool has_roi = false;
        preview = process_pair(img1, img2, cfg, mask, has_roi);

        cv::imwrite(out_dir + "/gorev6_cikti.png", preview);
        cv::imwrite(out_dir + "/gorev6_maske.png", mask);

        std::ofstream rep(out_dir + "/roi_raporu.txt");
        rep << "ROI Aktif: " << (has_roi ? "EVET" : "HAYIR") << "\n";
        rep << "Ten Pikseli (ROI icinde): " << cv::countNonZero(mask) << "\n";
        rep.close();

        std::cout << "Kaydedildi: " << out_dir << "/gorev6_cikti.png | ROI: " << (has_roi ? "EVET" : "HAYIR") << "\n";
        return 0;
    }

    cv::VideoCapture cap(cfg.cam_index);
    if (!cap.isOpened()) {
        std::cerr << "[HATA] Kamera baglantisi kurulamadi.\n";
        return 1;
    }

    cv::Mat prev_frame;
    if (!cap.read(prev_frame) || prev_frame.empty()) {
        std::cerr << "[HATA] Ilk kamera karesi okunamadi.\n";
        return 1;
    }

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame) || frame.empty()) {
            break;
        }
        cv::Mat mask;
        bool has_roi = false;
        cv::Mat preview = process_pair(prev_frame, frame, cfg, mask, has_roi);
        cv::imshow("Hareketli ROI - Ten Tespiti", preview);
        cv::imshow("Fark Maskesi", mask);

        prev_frame = frame;
        if ((cv::waitKey(1) & 0xFF) == 'q') {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
