#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <complex>
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using ComplexVal = std::complex<double>;

// Tek boyutlu ayrık Fourier dönüşümü (satır ve sütun geçişleri için)
static std::vector<ComplexVal> dft1D(const std::vector<ComplexVal>& vec) {
    const size_t len = vec.size();
    std::vector<ComplexVal> res(len, ComplexVal(0.0, 0.0));
    const double step = 2.0 * M_PI / static_cast<double>(len);

    for (size_t k = 0; k < len; ++k) {
        ComplexVal acc(0.0, 0.0);
        for (size_t n = 0; n < len; ++n) {
            double theta = step * static_cast<double>((k * n) % len);
            ComplexVal kernel(std::cos(theta), -std::sin(theta));
            acc += vec[n] * kernel;
        }
        res[k] = acc;
    }
    return res;
}

// Girdiyi ortadan en büyük 2^N kare boyuta kırpar (en fazla 256x256 ile hızlı çalışır)
static cv::Mat cropCenterPowerOfTwo(const cv::Mat& src, int max_dim = 256) {
    int side = 1;
    int limit = std::min({src.cols, src.rows, max_dim});
    while (side * 2 <= limit) {
        side *= 2;
    }
    int x0 = (src.cols - side) / 2;
    int y0 = (src.rows - side) / 2;
    return src(cv::Rect(x0, y0, side, side)).clone();
}

// Görev 7 Ana Fonksiyon: Girdi resmini alır ve merkezlenmiş harmonik matrisini (CV_64FC1) döndürür
static cv::Mat extract2DHarmonicMatrix(
    const cv::Mat& gray_patch,
    std::vector<std::vector<ComplexVal>>& complex_grid_out
) {
    const int rows = gray_patch.rows;
    const int cols = gray_patch.cols;

    std::vector<std::vector<ComplexVal>> grid(rows, std::vector<ComplexVal>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            grid[r][c] = ComplexVal(static_cast<double>(gray_patch.at<uchar>(r, c)), 0.0);
        }
    }

    // 1. Satır bazlı 1D-DFT
    for (int r = 0; r < rows; ++r) {
        grid[r] = dft1D(grid[r]);
    }

    // 2. Sütun bazlı 1D-DFT
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col_buf(rows);
        for (int r = 0; r < rows; ++r) {
            col_buf[r] = grid[r][c];
        }
        std::vector<ComplexVal> col_dft = dft1D(col_buf);
        for (int r = 0; r < rows; ++r) {
            grid[r][c] = col_dft[r];
        }
    }

    complex_grid_out = grid;

    // 3. Harmonik genlik matrisi (log ölçekli)
    cv::Mat harm_mat(rows, cols, CV_64FC1);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double mag = std::abs(grid[r][c]);
            harm_mat.at<double>(r, c) = std::log1p(mag);
        }
    }

    // 4. DC (sıfır frekans) bileşenini merkeze taşı
    int cx = cols / 2;
    int cy = rows / 2;
    cv::Mat q0(harm_mat, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(harm_mat, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(harm_mat, cv::Rect(0, cy, cx, cy));
    cv::Mat q3(harm_mat, cv::Rect(cx, cy, cx, cy));

    cv::Mat swap_buf;
    q0.copyTo(swap_buf); q3.copyTo(q0); swap_buf.copyTo(q3);
    q1.copyTo(swap_buf); q2.copyTo(q1); swap_buf.copyTo(q2);

    return harm_mat;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "[HATA] Girdi gorsel yolu verilmedi." << std::endl;
        return 1;
    }

    std::string img_path = argv[1];
    cv::Mat raw_gray = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
    if (raw_gray.empty()) {
        std::cerr << "[HATA] Goruntu okunamadi: " << img_path << std::endl;
        return 1;
    }

    cv::Mat patch_2n = cropCenterPowerOfTwo(raw_gray, 256);
    std::vector<std::vector<ComplexVal>> complex_spectrum;
    cv::Mat harmonic_matrix = extract2DHarmonicMatrix(patch_2n, complex_spectrum);

    cv::Mat spec_u8;
    cv::normalize(harmonic_matrix, spec_u8, 0, 255, cv::NORM_MINMAX, CV_8UC1);

    // Çıktı 1: Kırpılmış girdi görüntüsü
    cv::Mat out_input_vis;
    cv::cvtColor(patch_2n, out_input_vis, cv::COLOR_GRAY2BGR);
    cv::putText(out_input_vis, "1. Kirpilmis Girdi (" + std::to_string(patch_2n.cols) + "x" + std::to_string(patch_2n.rows) + ")",
                cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(40, 220, 90), 1);

    // Çıktı 2: 2D DFT harmonik matrisi spektrumu
    cv::Mat out_spec_vis;
    cv::cvtColor(spec_u8, out_spec_vis, cv::COLOR_GRAY2BGR);
    cv::putText(out_spec_vis, "2. 2D-DFT Harmonik Spektrumu",
                cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(40, 220, 90), 1);

    cv::imwrite("/content/week7_task7_input_cropped.png", out_input_vis);
    cv::imwrite("/content/week7_task7_harmonic_spectrum.png", out_spec_vis);

    std::cout << "==========================================================" << std::endl;
    std::cout << "Hafta 7 - Gorev 7: 2D-DFT Harmonik Matrisi Raporu" << std::endl;
    std::cout << "Girdi Dosyasi   : " << img_path << std::endl;
    std::cout << "Orijinal Boyut  : " << raw_gray.cols << "x" << raw_gray.rows << std::endl;
    std::cout << "Islenen (2^N)   : " << patch_2n.cols << "x" << patch_2n.rows << std::endl;
    std::cout << "[OK] Cikti 1 -> /content/week7_task7_input_cropped.png" << std::endl;
    std::cout << "[OK] Cikti 2 -> /content/week7_task7_harmonic_spectrum.png" << std::endl;
    std::cout << "==========================================================" << std::endl;
    return 0;
}
