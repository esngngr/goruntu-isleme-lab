#include <iostream>
#include <fstream>
#include <vector>
#include <string>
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

static cv::Mat buildFallbackPattern1000() {
    const int n = 1000, cell = 50;
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255, 255, 255));
    const std::vector<cv::Vec3b> pal = {
        cv::Vec3b(0,   0,   255),
        cv::Vec3b(0,   140, 255),
        cv::Vec3b(0,   240, 255),
        cv::Vec3b(0,   160, 0),
        cv::Vec3b(255, 0,   0),
        cv::Vec3b(160, 0,   160)
    };
    for (int r = 0; r < n; ++r) {
        uchar* row = img.ptr<uchar>(r);
        for (int c = 0; c < n; ++c) {
            if ((((r / cell) + (c / cell)) & 1) == 1) {
                const cv::Vec3b& col = pal[((r + c) / 45) % static_cast<int>(pal.size())];
                row[c * 3 + 0] = col[0];
                row[c * 3 + 1] = col[1];
                row[c * 3 + 2] = col[2];
            }
        }
    }
    return img;
}

int main(int argc, char** argv) {
    const std::string out_dir        = "/content/w9_gorev2_out";
    const std::string color_bmp_path = out_dir + "/renkli_1000x1000.bmp";
    const std::string gray_bmp_path  = out_dir + "/gri_1000x1000.bmp";

    cv::Mat src;
    if (argc > 1) {
        cv::Mat loaded = cv::imread(argv[1], cv::IMREAD_COLOR);
        if (!loaded.empty()) {
            if (loaded.cols == 1000 && loaded.rows == 1000) {
                src = loaded;
            } else {
                cv::resize(loaded, src, cv::Size(1000, 1000), 0, 0, cv::INTER_NEAREST);
            }
            std::cout << "[INFO] Yuklenen BMP kullanildi: " << argv[1] << std::endl;
        }
    }

    if (src.empty()) {
        src = buildFallbackPattern1000();
        std::cout << "[INFO] 1000x1000 renkli BMP deseni olusturuldu." << std::endl;
    }

    // 1. Renkli BMP olarak kaydet ve OpenCV ile ac
    cv::imwrite(color_bmp_path, src);
    cv::Mat opened_color = cv::imread(color_bmp_path, cv::IMREAD_COLOR);
    if (opened_color.empty()) {
        std::cerr << "[HATA] Renkli BMP dosyasi acilamadi!" << std::endl;
        return 1;
    }

    // 2. Gri tonlamali goruntuye donustur ve BMP olarak kaydet
    cv::Mat gray_img;
    cv::cvtColor(opened_color, gray_img, cv::COLOR_BGR2GRAY);
    cv::imwrite(gray_bmp_path, gray_img);

    long long color_bytes = getFileSizeBytes(color_bmp_path);
    long long gray_bytes  = getFileSizeBytes(gray_bmp_path);
    double ratio          = static_cast<double>(color_bytes) / static_cast<double>(gray_bytes);

    // 3. Yan yana karsilastirma gorseli (PNG)
    cv::Mat gray_bgr;
    cv::cvtColor(gray_img, gray_bgr, cv::COLOR_GRAY2BGR);
    cv::Mat preview;
    cv::hconcat(opened_color, gray_bgr, preview);
    cv::resize(preview, preview, cv::Size(1200, 600), 0, 0, cv::INTER_NEAREST);
    cv::imwrite(out_dir + "/karsilastirma_1000x1000.png", preview);

    // 4. Boyut kiyaslama raporu
    std::ofstream rep(out_dir + "/boyut_kiyaslamasi.txt");
    rep << "Hafta 9 - 2. Gorev: 1000x1000 BMP Renkli ve Gri Boyut Kiyasi\n";
    rep << "Cozunurluk              : " << opened_color.cols << "x" << opened_color.rows
        << " (" << (opened_color.cols * opened_color.rows) << " piksel)\n";
    rep << "Renkli BMP (3 kanal)    : " << color_bytes << " byte\n";
    rep << "Gri Tonlamali BMP (1 k.): " << gray_bytes  << " byte\n";
    rep << "Boyut Farki             : " << (color_bytes - gray_bytes) << " byte\n";
    rep << "Renkli / Gri Orani      : " << std::fixed << std::setprecision(2) << ratio << "x\n";
    rep.close();

    std::cout << "======================================================================" << std::endl;
    std::cout << "Cozunurluk           : " << opened_color.cols << "x" << opened_color.rows << std::endl;
    std::cout << "Renkli BMP (3 kanal) : " << color_bytes << " byte" << std::endl;
    std::cout << "Gri BMP (1 kanal)    : " << gray_bytes  << " byte" << std::endl;
    std::cout << "Renkli / Gri Orani   : " << std::fixed << std::setprecision(2) << ratio << "x" << std::endl;
    std::cout << "======================================================================" << std::endl;
    return 0;
}
