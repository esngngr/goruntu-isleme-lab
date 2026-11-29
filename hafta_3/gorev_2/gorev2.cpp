#include <iostream>
#include <array>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <string>
#include <opencv2/opencv.hpp>

class HistogramEqualizer {
public:
    static constexpr int GRAY_LEVELS = 256;

    // 256 gri seviyenin frekans dağılımını çıkarır
    std::array<size_t, GRAY_LEVELS> calculateFrequency(const cv::Mat& image) const {
        std::array<size_t, GRAY_LEVELS> freq{};
        const size_t num_pixels = static_cast<size_t>(image.rows) * image.cols;
        const uint8_t* ptr = image.data;

        for (size_t i = 0; i < num_pixels; ++i) {
            ++freq[ptr[i]];
        }
        return freq;
    }

    // Frekanslardan Olasılık Yoğunluğu (PDF) ve Kümülatif Dağılım (CDF) üretir
    std::array<double, GRAY_LEVELS> calculateCDF(const std::array<size_t, GRAY_LEVELS>& freq, size_t total_pixels) const {
        std::array<double, GRAY_LEVELS> pdf{};
        std::array<double, GRAY_LEVELS> cdf{};

        const double inv_n = 1.0 / static_cast<double>(total_pixels);
        for (int level = 0; level < GRAY_LEVELS; ++level) {
            pdf[level] = static_cast<double>(freq[level]) * inv_n;
        }

        std::partial_sum(pdf.begin(), pdf.end(), cdf.begin());
        return cdf;
    }

    // CDF tablosunu kullanarak [0, 255] aralığına histogram eşitleme uygular
    cv::Mat equalize(const cv::Mat& src) const {
        CV_Assert(src.type() == CV_8UC1);

        const size_t total_pixels = static_cast<size_t>(src.rows) * src.cols;
        const auto freq = calculateFrequency(src);
        const auto cdf = calculateCDF(freq, total_pixels);

        double first_non_zero = 0.0;
        for (double p : cdf) {
            if (p > 0.0) {
                first_non_zero = p;
                break;
            }
        }

        std::array<uint8_t, GRAY_LEVELS> intensity_map{};
        const double active_range = 1.0 - first_non_zero;

        for (int k = 0; k < GRAY_LEVELS; ++k) {
            if (active_range <= 1e-9 || cdf[k] <= first_non_zero) {
                intensity_map[k] = 0;
            } else {
                double scaled = ((cdf[k] - first_non_zero) / active_range) * 255.0;
                intensity_map[k] = static_cast<uint8_t>(std::clamp(std::lround(scaled), 0L, 255L));
            }
        }

        cv::Mat dst(src.size(), CV_8UC1);
        std::transform(src.data, src.data + total_pixels, dst.data,
                       [&intensity_map](uint8_t val) { return intensity_map[val]; });

        return dst;
    }
};

int main(int argc, char** argv) {
    std::vector<std::string> files = {"image2_stretched.jpg", "dusuk_kontrast.jpg", "giris.jpg"};
    if (argc > 1) files.insert(files.begin(), argv[1]);

    cv::Mat raw;
    std::string active_file;
    for (const auto& f : files) {
        raw = cv::imread(f, cv::IMREAD_GRAYSCALE);
        if (!raw.empty()) {
            active_file = f;
            break;
        }
    }

    if (raw.empty()) {
        std::cerr << "Hata: Test goruntusu bulunamadi!" << std::endl;
        return -1;
    }

    // Tam aralıktaki görüntüyü düşük kontrastlı [85, 165] aralığına sıkıştır
    const size_t n = static_cast<size_t>(raw.rows) * raw.cols;
    auto [min_p, max_p] = std::minmax_element(raw.data, raw.data + n);
    cv::Mat low_contrast = raw.clone();

    if (*min_p < 10 && *max_p > 245) {
        for (size_t i = 0; i < n; ++i) {
            low_contrast.data[i] =
