#include <iostream>
#include <fstream>
#include <string>
#include <chrono>
#include <iomanip>
#include <sys/stat.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static long long getFileSizeBytes(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<long long>(st.st_size);
}

// 8K (7680x4320) 3-kanalli renkli BMP goruntusu uretir
static cv::Mat create8KColorImage() {
    const int width  = 7680;
    const int height = 4320;
    cv::Mat img(height, width, CV_8UC3);

    for (int r = 0; r < height; ++r) {
        uchar* row = img.ptr<uchar>(r);
        uchar g_val = static_cast<uchar>((r * 255) / (height - 1));
        for (int c = 0; c < width; ++c) {
            uchar b_val = static_cast<uchar>((c * 255) / (width - 1));
            uchar r_val = static_cast<uchar>(((r + c) * 255) / (height + width - 2));
            row[c * 3 + 0] = b_val;
            row[c * 3 + 1] = g_val;
            row[c * 3 + 2] = r_val;
        }
    }
    return img;
}

int main() {
    const std::string out_dir      = "/content/w9_gorev3_out";
    const std::string input_8k_bmp = out_dir + "/girdi_8k_7680x4320.bmp";
    const std::string out_8k_bmp   = out_dir + "/cikti_8k_bol2_7680x4320.bmp";

    // 1. 8K (7680x4320) 3-kanalli BMP olustur ve kaydet
    cv::Mat generated_8k = create8KColorImage();
    if (!cv::imwrite(input_8k_bmp, generated_8k)) {
        std::cerr << "[HATA] 8K girdi BMP kaydedilemedi!" << std::endl;
        return 1;
    }

    // 2. OpenCV ile 8K BMP dosyasini ac (sure olcumu disinda)
    cv::Mat opened_8k = cv::imread(input_8k_bmp, cv::IMREAD_COLOR);
    if (opened_8k.empty()) {
        std::cerr << "[HATA] 8K BMP acilamadi!" << std::endl;
        return 1;
    }

    // 3. YALNIZCA her bir piksel degerini 2'ye bolme isleminin suresini hassas olc
    auto t_start = std::chrono::steady_clock::now();
    for (int r = 0; r < opened_8k.rows; ++r) {
        uchar* ptr = opened_8k.ptr<uchar>(r);
        const int row_count = opened_8k.cols * opened_8k.channels();
        for (int i = 0; i < row_count; ++i) {
            ptr[i] = static_cast<uchar>(ptr[i] / 2);
        }
    }
    auto t_end = std::chrono::steady_clock::now();

    // 4. Duzenlenen 8K resmi BMP formatinda kaydet (sure olcumu disinda)
    if (!cv::imwrite(out_8k_bmp, opened_8k)) {
        std::cerr << "[HATA] 8K cikti BMP kaydedilemedi!" << std::endl;
        return 1;
    }

    double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double elapsed_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
    long long out_bytes = getFileSizeBytes(out_8k_bmp);

    // Kucuk onizleme gorseli (PNG)
    cv::Mat preview;
    cv::resize(opened_8k, preview, cv::Size(960, 540), 0, 0, cv::INTER_AREA);
    cv::imwrite(out_dir + "/onizleme_8k_bol2.png", preview);

    std::ofstream rep(out_dir + "/sure_olcum_raporu.txt");
    rep << "Hafta 9 - 3. Gorev: 8K 3-Kanalli BMP Piksel Bolme Sure Olcumu\n";
    rep << "Cozunurluk              : " << opened_8k.cols << "x" << opened_8k.rows
        << " (" << (static_cast<long long>(opened_8k.cols) * opened_8k.rows) << " piksel)\n";
    rep << "Kanal Sayisi            : " << opened_8k.channels() << " (CV_8UC3)\n";
    rep << "Duzenleme Suresi (ms)   : " << std::fixed << std::setprecision(4) << elapsed_ms << " ms\n";
    rep << "Duzenleme Suresi (us)   : " << std::fixed << std::setprecision(2) << elapsed_us << " us\n";
    rep << "Cikti BMP Boyutu        : " << out_bytes << " byte\n";
    rep.close();

    std::cout << "======================================================================" << std::endl;
    std::cout << "Cozunurluk & Kanal   : " << opened_8k.cols << "x" << opened_8k.rows
              << " (" << opened_8k.channels() << " kanal)" << std::endl;
    std::cout << "Duzenleme Suresi     : " << std::fixed << std::setprecision(4)
              << elapsed_ms << " ms (" << std::setprecision(2) << elapsed_us << " us)" << std::endl;
    std::cout << "Cikti BMP Boyutu     : " << out_bytes << " byte" << std::endl;
    std::cout << "======================================================================" << std::endl;
    return 0;
}
