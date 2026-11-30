#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <sys/stat.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static long long getFileSizeBytes(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_size);
}

// Dis gorsel verilmezse renk katmanlari ve isik/golge gecisleri iceren test BMP uretir
static cv::Mat buildRichColorTestImage() {
    const int w = 800, h = 1000;
    cv::Mat img(h, w, CV_8UC3);

    const std::vector<cv::Vec3b> layers = {
        cv::Vec3b(30,  30,  30),   // Koyu / siyah katman
        cv::Vec3b(25,  35,  225),  // Kirmizi
        cv::Vec3b(15,  125, 250),  // Turuncu
        cv::Vec3b(35,  215, 245),  // Sari
        cv::Vec3b(155, 75,  240),  // Pembe / magenta
        cv::Vec3b(65,  195, 85),   // Yesil
        cv::Vec3b(230, 140, 35),   // Mavi
        cv::Vec3b(225, 215, 210)   // Acik / pastel ton
    };

    const int band_h = h / static_cast<int>(layers.size());
    for (int r = 0; r < h; ++r) {
        uchar* row = img.ptr<uchar>(r);
        int idx = std::min(static_cast<int>(layers.size()) - 1, r / band_h);
        const cv::Vec3b& base = layers[idx];

        for (int c = 0; c < w; ++c) {
            // Soldan saga isik/golge egimi
            double shade = 0.65 + 0.35 * (static_cast<double>(c) / static_cast<double>(w - 1));
            row[c * 3 + 0] = static_cast<uchar>(std::clamp(base[0] * shade, 0.0, 255.0));
            row[c * 3 + 1] = static_cast<uchar>(std::clamp(base[1] * shade, 0.0, 255.0));
            row[c * 3 + 2] = static_cast<uchar>(std::clamp(base[2] * shade, 0.0, 255.0));
        }
    }

    // Ortada golge ve parlama vurgusu olan daire
    cv::circle(img, cv::Point(415, 515), 115, cv::Scalar(20, 20, 35), -1);
    cv::circle(img, cv::Point(400, 500), 115, cv::Scalar(35, 35, 225), -1);
    cv::circle(img, cv::Point(365, 465), 22,  cv::Scalar(160, 160, 255), -1);

    return img;
}

static cv::Mat bgrToHSI_U8(const cv::Mat& bgr) {
    cv::Mat hsi(bgr.size(), CV_8UC3);
    for (int r = 0; r < bgr.rows; ++r) {
        const uchar* src = bgr.ptr<uchar>(r);
        uchar* dst       = hsi.ptr<uchar>(r);
        for (int c = 0; c < bgr.cols; ++c) {
            double b   = src[c * 3 + 0] / 255.0;
            double g   = src[c * 3 + 1] / 255.0;
            double red = src[c * 3 + 2] / 255.0;

            double intensity = (red + g + b) / 3.0;
            double min_rgb   = std::min({red, g, b});
            double sum_rgb   = red + g + b;
            double sat       = (sum_rgb > 1e-9) ? (1.0 - (3.0 * min_rgb) / sum_rgb) : 0.0;

            double num   = 0.5 * ((red - g) + (red - b));
            double den   = std::sqrt((red - g) * (red - g) + (red - b) * (g - b)) + 1e-9;
            double theta = std::acos(std::max(-1.0, std::min(1.0, num / den)));
            double hue_deg = (b <= g) ? (theta * 180.0 / M_PI) : (360.0 - theta * 180.0 / M_PI);

            dst[c * 3 + 0] = static_cast<uchar>(std::round((hue_deg / 360.0) * 255.0));
            dst[c * 3 + 1] = static_cast<uchar>(std::round(std::max(0.0, std::min(1.0, sat)) * 255.0));
            dst[c * 3 + 2] = static_cast<uchar>(std::round(std::max(0.0, std::min(1.0, intensity)) * 255.0));
        }
    }
    return hsi;
}

int main(int argc, char** argv) {
    const std::string out_dir      = "/content/w9_gorev4_out";
    const std::string rgb_bmp_path = out_dir + "/girdi_rgb.bmp";
    const std::string hsv_bmp_path = out_dir + "/uzay_hsv.bmp";
    const std::string hsi_bmp_path = out_dir + "/uzay_hsi.bmp";
    const std::string yuv_bmp_path = out_dir + "/uzay_yuv.bmp";
    const std::string lab_bmp_path = out_dir + "/uzay_lab.bmp";

    cv::Mat src;
    if (argc > 1) {
        src = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (!src.empty()) {
            std::cout << "[INFO] Yuklenen gorsel kullanildi: " << argv[1] << std::endl;
        }
    }
    if (src.empty()) {
        src = buildRichColorTestImage();
        std::cout << "[INFO] Gorsel yuklenmedi; renk katmanli ve golgeli test BMP otomatik olusturuldu." << std::endl;
    }

    cv::imwrite(rgb_bmp_path, src);
    cv::Mat opened_rgb = cv::imread(rgb_bmp_path, cv::IMREAD_COLOR);
    if (opened_rgb.empty()) {
        std::cerr << "[HATA] girdi_rgb.bmp acilamadi!" << std::endl;
        return 1;
    }

    cv::Mat hsv_img, hsi_img, yuv_img, lab_img;
    cv::cvtColor(opened_rgb, hsv_img, cv::COLOR_BGR2HSV);
    hsi_img = bgrToHSI_U8(opened_rgb);
    cv::cvtColor(opened_rgb, yuv_img, cv::COLOR_BGR2YUV);
    cv::cvtColor(opened_rgb, lab_img, cv::COLOR_BGR2Lab);

    cv::imwrite(hsv_bmp_path, hsv_img);
    cv::imwrite(hsi_bmp_path, hsi_img);
    cv::imwrite(yuv_bmp_path, yuv_img);
    cv::imwrite(lab_bmp_path, lab_img);

    cv::Size tile_sz(400, 500);
    cv::Mat t_hsv, t_hsi, t_yuv, t_lab, top_row, bot_row, collage;
    cv::resize(hsv_img, t_hsv, tile_sz);
    cv::resize(hsi_img, t_hsi, tile_sz);
    cv::resize(yuv_img, t_yuv, tile_sz);
    cv::resize(lab_img, t_lab, tile_sz);

    cv::hconcat(t_hsv, t_hsi, top_row);
    cv::hconcat(t_yuv, t_lab, bot_row);
    cv::vconcat(top_row, bot_row, collage);
    cv::imwrite(out_dir + "/renk_uzaylari_onizleme.png", collage);

    std::cout << "======================================================================" << std::endl;
    std::cout << "Boyut         : " << opened_rgb.cols << "x" << opened_rgb.rows << std::endl;
    std::cout << "girdi_rgb.bmp : " << getFileSizeBytes(rgb_bmp_path) << " byte" << std::endl;
    std::cout << "uzay_hsv.bmp  : " << getFileSizeBytes(hsv_bmp_path) << " byte" << std::endl;
    std::cout << "uzay_hsi.bmp  : " << getFileSizeBytes(hsi_bmp_path) << " byte" << std::endl;
    std::cout << "uzay_yuv.bmp  : " << getFileSizeBytes(yuv_bmp_path) << " byte" << std::endl;
    std::cout << "uzay_lab.bmp  : " << getFileSizeBytes(lab_bmp_path) << " byte" << std::endl;
    std::cout << "======================================================================" << std::endl;
    return 0;
}
