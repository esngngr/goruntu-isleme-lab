#include <iostream>
#include <array>
#include <vector>
#include <cmath>
#include <string>
#include <opencv2/opencv.hpp>

struct Range {
    uint8_t min_val;
    uint8_t max_val;
};

// Hazır cv::minMaxLoc kullanmadan en küçük ve en büyük piksel değerlerini bulur
Range findMinMaxManual(const cv::Mat& img) {
    Range res{255, 0};

    for (int r = 0; r < img.rows; ++r) {
        const uint8_t* row = img.ptr<uint8_t>(r);
        for (int c = 0; c < img.cols; ++c) {
            if (row[c] < res.min_val) res.min_val = row[c];
            if (row[c] > res.max_val) res.max_val = row[c];
        }
    }
    return res;
}

// Hazır cv::normalize kullanmadan [0, 255] aralığına doğrusal ölçekleme uygular
cv::Mat linearStretchManual(const cv::Mat& src, Range range) {
    if (range.max_val <= range.min_val) {
        return src.clone();
    }

    std::array<uint8_t, 256> lut{};
    const float scale = 255.0f / static_cast<float>(range.max_val - range.min_val);

    for (int i = 0; i < 256; ++i) {
        if (i <= range.min_val) {
            lut[i] = 0;
        } else if (i >= range.max_val) {
            lut[i] = 255;
        } else {
            lut[i] = static_cast<uint8_t>(std::round((i - range.min_val) * scale));
        }
    }

    cv::Mat dst(src.size(), CV_8UC1);
    for (int r = 0; r < src.rows; ++r) {
        const uint8_t* s_row = src.ptr<uint8_t>(r);
        uint8_t* d_row = dst.ptr<uint8_t>(r);
        for (int c = 0; c < src.cols; ++c) {
            d_row[c] = lut[s_row[c]];
        }
    }
    return dst;
}

int main(int argc, char** argv) {
    std::vector<std::string> candidates = {"image2_stretched.jpg", "dusuk_kontrast.jpg", "giris.jpg"};
    if (argc > 1) candidates.insert(candidates.begin(), argv[1]);

    cv::Mat raw;
    std::string loaded_name;
    for (const auto& name : candidates) {
        raw = cv::imread(name, cv::IMREAD_GRAYSCALE);
        if (!raw.empty()) {
            loaded_name = name;
            break;
        }
    }

    if (raw.empty()) {
        std::cerr << "Hata: Gorsel bulunamadi!" << std::endl;
        return -1;
    }

    // Eğer görsel zaten [0, 255] aralığındaysa, kontrastını [85, 165] aralığına sıkıştırarak
    // gerçek bir düşük kontrastlı giriş görüntüsü oluştur
    Range raw_range = findMinMaxManual(raw);
    cv::Mat src = raw.clone();
    if (raw_range.min_val < 10 && raw_range.max_val > 245) {
        for (int r = 0; r < src.rows; ++r) {
            uint8_t* row = src.ptr<uint8_t>(r);
            for (int c = 0; c < src.cols; ++c) {
                row[c] = static_cast<uint8_t>(85 + (row[c] * 80 / 255));
            }
        }
        cv::imwrite("dusuk_kontrast_giris.png", src);
    }

    // 1. Düşük kontrastlı girişin min-max sınırlarını manuel bul
    Range before = findMinMaxManual(src);

    // 2. [0, 255] aralığına doğrusal ölçekle
    cv::Mat stretched = linearStretchManual(src, before);

    // 3. Çıkış görüntüsünün sınırlarını doğrula ve kaydet
    Range after = findMinMaxManual(stretched);
    cv::imwrite("cikis_kontrast_gerilmis.png", stretched);

    std::cout << "Okunan Dosya  : " << loaded_name << " (" << src.cols << "x" << src.rows << ")" << std::endl;
    std::cout << "Giris Araligi : [" << static_cast<int>(before.min_val) << ", " 
              << static_cast<int>(before.max_val) << "]" << std::endl;
    std::cout << "Cikis Araligi : [" << static_cast<int>(after.min_val) << ", " 
              << static_cast<int>(after.max_val) << "]" << std::endl;

    return 0;
}
