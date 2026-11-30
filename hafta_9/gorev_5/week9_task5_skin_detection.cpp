#include <iostream>
#include <string>
#include <algorithm>
#include <sys/stat.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static long long getFileSizeBytes(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_size);
}

// 1. RGB (BGR) uzayinda insan teni maskesi
static cv::Mat maskSkinRGB(const cv::Mat& bgr) {
    cv::Mat mask(bgr.size(), CV_8UC1);
    for (int r = 0; r < bgr.rows; ++r) {
        const uchar* p = bgr.ptr<uchar>(r);
        uchar* m       = mask.ptr<uchar>(r);
        for (int c = 0; c < bgr.cols; ++c) {
            int b    = p[c * 3 + 0];
            int g    = p[c * 3 + 1];
            int r_ch = p[c * 3 + 2];

            int max_c = std::max({r_ch, g, b});
            int min_c = std::min({r_ch, g, b});

            bool cond = (r_ch > 75) && (g > 35) && (b > 18) &&
                        ((max_c - min_c) > 12) &&
                        (std::abs(r_ch - g) > 10) &&
                        (r_ch > g) && (r_ch > b);
            m[c] = cond ? 255 : 0;
        }
    }
    return mask;
}

// 2. YCbCr uzayinda insan teni maskesi
static cv::Mat maskSkinYCbCr(const cv::Mat& bgr) {
    cv::Mat ycrcb, mask;
    cv::cvtColor(bgr, ycrcb, cv::COLOR_BGR2YCrCb);
    // OpenCV YCrCb kanal sirasi: [0]=Y, [1]=Cr, [2]=Cb
    cv::inRange(ycrcb, cv::Scalar(0, 130, 75), cv::Scalar(255, 178, 132), mask);
    return mask;
}

// 3. HSV uzayinda insan teni maskesi
static cv::Mat maskSkinHSV(const cv::Mat& bgr) {
    cv::Mat hsv, mask;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    // OpenCV HSV kanal sirasi: [0]=H (0..179), [1]=S (0..255), [2]=V (0..255)
    cv::inRange(hsv, cv::Scalar(0, 25, 45), cv::Scalar(25, 195, 255), mask);
    return mask;
}

// Ten olmayan pikselleri tam kirmizi (BGR: 0, 0, 255) yapar
static cv::Mat applyRedNonSkin(const cv::Mat& bgr, const cv::Mat& skin_mask) {
    cv::Mat out = bgr.clone();
    const cv::Vec3b pure_red_bgr(0, 0, 255);
    for (int r = 0; r < out.rows; ++r) {
        cv::Vec3b* row = out.ptr<cv::Vec3b>(r);
        const uchar* m = skin_mask.ptr<uchar>(r);
        for (int c = 0; c < out.cols; ++c) {
            if (m[c] == 0) {
                row[c] = pure_red_bgr;
            }
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "[HATA] Girdi gorsel yolu verilmedi." << std::endl;
        return 1;
    }

    const std::string out_dir        = "/content/w9_gorev5_out";
    const std::string src_bmp_path   = out_dir + "/girdi_ten.bmp";
    const std::string rgb_bmp_path   = out_dir + "/ten_rgb.bmp";
    const std::string ycbcr_bmp_path = out_dir + "/ten_ycbcr.bmp";
    const std::string hsv_bmp_path   = out_dir + "/ten_hsv.bmp";

    cv::Mat opened = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (opened.empty()) {
        std::cerr << "[HATA] Gorsel acilamadi: " << argv[1] << std::endl;
        return 1;
    }

    cv::imwrite(src_bmp_path, opened);

    cv::Mat m_rgb   = maskSkinRGB(opened);
    cv::Mat m_ycbcr = maskSkinYCbCr(opened);
    cv::Mat m_hsv   = maskSkinHSV(opened);

    cv::Mat res_rgb   = applyRedNonSkin(opened, m_rgb);
    cv::Mat res_ycbcr = applyRedNonSkin(opened, m_ycbcr);
    cv::Mat res_hsv   = applyRedNonSkin(opened, m_hsv);

    cv::imwrite(rgb_bmp_path, res_rgb);
    cv::imwrite(ycbcr_bmp_path, res_ycbcr);
    cv::imwrite(hsv_bmp_path, res_hsv);

    // 2x2 karsilastirma kolaji (Orijinal, RGB, YCbCr, HSV)
    cv::Size sz(480, 270);
    cv::Mat r0, r1, r2, r3, top, bot, collage;
    cv::resize(opened,    r0, sz);
    cv::resize(res_rgb,   r1, sz);
    cv::resize(res_ycbcr, r2, sz);
    cv::resize(res_hsv,   r3, sz);

    cv::hconcat(r0, r1, top);
    cv::hconcat(r2, r3, bot);
    cv::vconcat(top, bot, collage);
    cv::imwrite(out_dir + "/ten_tespiti_karsilastirma.png", collage);

    std::cout << "======================================================================" << std::endl;
    std::cout << "Boyut             : " << opened.cols << "x" << opened.rows << std::endl;
    std::cout << "RGB Ten Pikseli   : " << cv::countNonZero(m_rgb)   << std::endl;
    std::cout << "YCbCr Ten Pikseli : " << cv::countNonZero(m_ycbcr) << std::endl;
    std::cout << "HSV Ten Pikseli   : " << cv::countNonZero(m_hsv)   << std::endl;
    std::cout << "ten_rgb.bmp       : " << getFileSizeBytes(rgb_bmp_path)   << " byte" << std::endl;
    std::cout << "ten_ycbcr.bmp     : " << getFileSizeBytes(ycbcr_bmp_path) << " byte" << std::endl;
    std::cout << "ten_hsv.bmp       : " << getFileSizeBytes(hsv_bmp_path)   << " byte" << std::endl;
    std::cout << "======================================================================" << std::endl;
    return 0;
}
