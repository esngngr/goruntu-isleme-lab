#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <complex>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <iomanip>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using ComplexVal = std::complex<double>;
using ComplexGrid = std::vector<std::vector<ComplexVal>>;

static cv::Mat readPgmGray(const std::string& pgm_path) {
    std::ifstream ifs(pgm_path, std::ios::binary);
    if (!ifs.is_open()) return cv::Mat();

    auto nextToken = [&](std::string& tok) -> bool {
        while (ifs >> tok) {
            if (!tok.empty() && tok[0] == '#') {
                std::string rest;
                std::getline(ifs, rest);
            } else {
                return true;
            }
        }
        return false;
    };

    std::string magic, w_s, h_s, max_s;
    if (!nextToken(magic) || !nextToken(w_s) || !nextToken(h_s) || !nextToken(max_s)) return cv::Mat();
    if (magic != "P5") return cv::Mat();

    int w = std::stoi(w_s);
    int h = std::stoi(h_s);
    int max_val = std::stoi(max_s);
    ifs.get();

    if (w <= 0 || h <= 0 || max_val <= 0) return cv::Mat();

    cv::Mat mat(h, w, CV_8UC1);
    ifs.read(reinterpret_cast<char*>(mat.data), static_cast<std::streamsize>(w) * h);
    if (!ifs) return cv::Mat();

    if (max_val != 255) {
        mat.convertTo(mat, CV_8UC1, 255.0 / static_cast<double>(max_val));
    }
    return mat;
}

static cv::Mat loadGrayImageSafe(const std::string& img_path, const std::string& pgm_fallback) {
    cv::Mat img = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
    if (!img.empty()) return img;
    return readPgmGray(pgm_fallback);
}

static cv::Mat cropCenterPow2(const cv::Mat& src, int max_side = 128) {
    int side = 1;
    int bound = std::min({src.cols, src.rows, max_side});
    while (side * 2 <= bound) {
        side *= 2;
    }
    int x0 = (src.cols - side) / 2;
    int y0 = (src.rows - side) / 2;
    return src(cv::Rect(x0, y0, side, side)).clone();
}

// 1D Ileri ve Ters DFT
static std::vector<ComplexVal> transform1D(const std::vector<ComplexVal>& sig, bool inverse) {
    const size_t len = sig.size();
    std::vector<ComplexVal> out(len, ComplexVal(0.0, 0.0));
    const double sign = inverse ? 1.0 : -1.0;
    const double step = 2.0 * M_PI / static_cast<double>(len);

    for (size_t k = 0; k < len; ++k) {
        ComplexVal acc(0.0, 0.0);
        for (size_t n = 0; n < len; ++n) {
            double theta = step * static_cast<double>((k * n) % len);
            acc += sig[n] * ComplexVal(std::cos(theta), sign * std::sin(theta));
        }
        if (inverse) {
            acc /= static_cast<double>(len);
        }
        out[k] = acc;
    }
    return out;
}

// 2D Ileri DFT
static ComplexGrid forward2D_DFT(const cv::Mat& gray_img) {
    int rows = gray_img.rows;
    int cols = gray_img.cols;
    ComplexGrid grid(rows, std::vector<ComplexVal>(cols));

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            grid[r][c] = ComplexVal(static_cast<double>(gray_img.at<uchar>(r, c)), 0.0);
        }
    }

    for (int r = 0; r < rows; ++r) {
        grid[r] = transform1D(grid[r], false);
    }
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col_in(rows);
        for (int r = 0; r < rows; ++r) col_in[r] = grid[r][c];
        std::vector<ComplexVal> col_out = transform1D(col_in, false);
        for (int r = 0; r < rows; ++r) grid[r][c] = col_out[r];
    }
    return grid;
}

// 2D Ters DFT (IDFT)
static cv::Mat inverse2D_DFT(const ComplexGrid& spec) {
    int rows = static_cast<int>(spec.size());
    int cols = static_cast<int>(spec[0].size());
    ComplexGrid work = spec;

    for (int r = 0; r < rows; ++r) {
        work[r] = transform1D(work[r], true);
    }
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col_in(rows);
        for (int r = 0; r < rows; ++r) col_in[r] = work[r][c];
        std::vector<ComplexVal> col_out = transform1D(col_in, true);
        for (int r = 0; r < rows; ++r) work[r][c] = col_out[r];
    }

    cv::Mat recon(rows, cols, CV_8UC1);
    for (int r = 0; r < rows; ++r) {
        uchar* row_ptr = recon.ptr<uchar>(r);
        for (int c = 0; c < cols; ++c) {
            double val = std::max(0.0, std::min(255.0, work[r][c].real()));
            row_ptr[c] = static_cast<uchar>(std::round(val));
        }
    }
    return recon;
}

// Frekans uzayinda alcak geciren + genlik esiklemeli filtreleme
static ComplexGrid filterSpectrumLowPassAndThreshold(
    const ComplexGrid& spec,
    double cutoff_radius_ratio,
    double mag_thresh_ratio
) {
    int rows = static_cast<int>(spec.size());
    int cols = static_cast<int>(spec[0].size());
    ComplexGrid filtered = spec;

    double max_non_dc = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (r == 0 && c == 0) continue;
            max_non_dc = std::max(max_non_dc, std::abs(spec[r][c]));
        }
    }
    double min_mag = max_non_dc * mag_thresh_ratio;
    double max_dist = std::hypot(rows / 2.0, cols / 2.0) * cutoff_radius_ratio;

    for (int r = 0; r < rows; ++r) {
        int dr = std::min(r, rows - r);
        for (int c = 0; c < cols; ++c) {
            if (r == 0 && c == 0) continue; // DC bilesenini koru
            int dc = std::min(c, cols - c);
            double dist = std::hypot(static_cast<double>(dr), static_cast<double>(dc));
            double mag = std::abs(spec[r][c]);

            if (dist > max_dist || mag < min_mag) {
                filtered[r][c] = ComplexVal(0.0, 0.0);
            }
        }
    }
    return filtered;
}

static cv::Mat addGaussianNoise(const cv::Mat& img, double sigma, unsigned int seed = 901) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, sigma);
    cv::Mat out(img.size(), CV_8UC1);
    for (int r = 0; r < img.rows; ++r) {
        const uchar* s = img.ptr<uchar>(r);
        uchar* d = out.ptr<uchar>(r);
        for (int c = 0; c < img.cols; ++c) {
            double v = std::max(0.0, std::min(255.0, static_cast<double>(s[c]) + dist(rng)));
            d[c] = static_cast<uchar>(std::round(v));
        }
    }
    return out;
}

static cv::Mat addSaltPepperNoise(const cv::Mat& img, double ratio, unsigned int seed = 902) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    cv::Mat out = img.clone();
    double half = ratio * 0.5;
    for (int r = 0; r < out.rows; ++r) {
        uchar* p = out.ptr<uchar>(r);
        for (int c = 0; c < out.cols; ++c) {
            double u = dist(rng);
            if (u < half) p[c] = 0;
            else if (u < ratio) p[c] = 255;
        }
    }
    return out;
}

// Gorev 9 Metrigi: Zero Mean Normalized Cross Correlation (ZNCC) [-1, +1]
static double computeZNCC(const cv::Mat& img_a, const cv::Mat& img_b) {
    if (img_a.size() != img_b.size() || img_a.type() != CV_8UC1 || img_b.type() != CV_8UC1) {
        throw std::invalid_argument("ZNCC icin iki goruntu ayni boyutta ve CV_8UC1 olmalidir!");
    }

    const size_t n = static_cast<size_t>(img_a.rows) * img_a.cols;
    double sum_a = 0.0, sum_b = 0.0;
    for (int r = 0; r < img_a.rows; ++r) {
        const uchar* pa = img_a.ptr<uchar>(r);
        const uchar* pb = img_b.ptr<uchar>(r);
        for (int c = 0; c < img_a.cols; ++c) {
            sum_a += static_cast<double>(pa[c]);
            sum_b += static_cast<double>(pb[c]);
        }
    }
    double mean_a = sum_a / static_cast<double>(n);
    double mean_b = sum_b / static_cast<double>(n);

    double num = 0.0, den_a = 0.0, den_b = 0.0;
    for (int r = 0; r < img_a.rows; ++r) {
        const uchar* pa = img_a.ptr<uchar>(r);
        const uchar* pb = img_b.ptr<uchar>(r);
        for (int c = 0; c < img_a.cols; ++c) {
            double da = static_cast<double>(pa[c]) - mean_a;
            double db = static_cast<double>(pb[c]) - mean_b;
            num   += da * db;
            den_a += da * da;
            den_b += db * db;
        }
    }

    double denom = std::sqrt(den_a * den_b);
    if (denom < 1e-12) return 0.0;
    return num / denom;
}

static cv::Mat toBGR(const cv::Mat& gray) {
    cv::Mat bgr;
    cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
}

static cv::Mat makeRowPanel(
    const cv::Mat& c1, const std::string& t1,
    const cv::Mat& c2, const std::string& t2,
    const cv::Mat& c3, const std::string& t3
) {
    int w = c1.cols, h = c1.rows, pad = 12, head = 32;
    cv::Mat out(head + h + pad, pad * 4 + w * 3, CV_8UC3, cv::Scalar(255, 255, 255));
    c1.copyTo(out(cv::Rect(pad, head, w, h)));
    c2.copyTo(out(cv::Rect(pad * 2 + w, head, w, h)));
    c3.copyTo(out(cv::Rect(pad * 3 + w * 2, head, w, h)));

    cv::putText(out, t1, cv::Point(pad, 21),             cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(out, t2, cv::Point(pad * 2 + w, 21),     cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(out, t3, cv::Point(pad * 3 + w * 2, 21), cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return out;
}

int main(int argc, char** argv) {
    std::string img_path = (argc > 1) ? argv[1] : "/content/new_input_verified.png";
    cv::Mat raw_gray = loadGrayImageSafe(img_path, "/content/new_input_verified.pgm");
    if (raw_gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << img_path << std::endl;
        return 1;
    }

    // Hizli ve temiz 2D DFT / IDFT icin 128x128 2^N kirpma
    cv::Mat orig = cropCenterPow2(raw_gray, 128);

    // 1. Gurultulu resimleri uret
    cv::Mat gauss_noisy = addGaussianNoise(orig, 32.0, 901);
    cv::Mat sp_noisy    = addSaltPepperNoise(orig, 0.12, 902);

    // 2. DFT -> Frekans Filtresi -> Ters DFT (IDFT) ile geri donusum
    ComplexGrid spec_gauss = forward2D_DFT(gauss_noisy);
    ComplexGrid filt_gauss = filterSpectrumLowPassAndThreshold(spec_gauss, 0.38, 0.03);
    cv::Mat gauss_recon    = inverse2D_DFT(filt_gauss);

    ComplexGrid spec_sp = forward2D_DFT(sp_noisy);
    ComplexGrid filt_sp = filterSpectrumLowPassAndThreshold(spec_sp, 0.35, 0.035);
    cv::Mat sp_recon    = inverse2D_DFT(filt_sp);

    // 3. ZNCC olcumleri
    double zncc_gauss_noisy = computeZNCC(orig, gauss_noisy);
    double zncc_gauss_recon = computeZNCC(orig, gauss_recon);
    double zncc_sp_noisy    = computeZNCC(orig, sp_noisy);
    double zncc_sp_recon    = computeZNCC(orig, sp_recon);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "======================================================================" << std::endl;
    std::cout << "Hafta 7 - Gorev 9: Ters DFT (IDFT) ile Geri Donusum ve ZNCC Analizi" << std::endl;
    std::cout << "Calisma Boyutu (2^N)          : " << orig.cols << "x" << orig.rows << std::endl;
    std::cout << "Gauss Gurultulu ZNCC          : " << zncc_gauss_noisy << std::endl;
    std::cout << "Gauss IDFT Yeniden Uretim ZNCC: " << zncc_gauss_recon << std::endl;
    std::cout << "Salt&Pepper Gurultulu ZNCC    : " << zncc_sp_noisy << std::endl;
    std::cout << "Salt&Pepper IDFT Uretim ZNCC  : " << zncc_sp_recon << std::endl;
    std::cout << "======================================================================" << std::endl;

    // Cikti 1: Gauss gurultusu ve IDFT geri donusum kiyaslamasi
    cv::Mat panel_gauss = makeRowPanel(
        toBGR(orig),        "1. Orijinal (ZNCC=1.000)",
        toBGR(gauss_noisy), "2. Gauss (ZNCC=" + std::to_string(zncc_gauss_noisy).substr(0, 6) + ")",
        toBGR(gauss_recon), "3. IDFT Sonrasi (ZNCC=" + std::to_string(zncc_gauss_recon).substr(0, 6) + ")"
    );

    // Cikti 2: Salt & Pepper gurultusu ve IDFT geri donusum kiyaslamasi
    cv::Mat panel_sp = makeRowPanel(
        toBGR(orig),     "1. Orijinal (ZNCC=1.000)",
        toBGR(sp_noisy), "2. Salt&Pepper (ZNCC=" + std::to_string(zncc_sp_noisy).substr(0, 6) + ")",
        toBGR(sp_recon), "3. IDFT Sonrasi (ZNCC=" + std::to_string(zncc_sp_recon).substr(0, 6) + ")"
    );

    cv::imwrite("/content/week7_task9_gauss_idft.png", panel_gauss);
    cv::imwrite("/content/week7_task9_sp_idft.png", panel_sp);

    // ZNCC skorlarini CSV olarak yaz
    std::ofstream csv("/content/task9_zncc_scores.csv");
    csv << "case,noisy_zncc,idft_zncc\n";
    csv << "Gauss (sigma=32)," << zncc_gauss_noisy << "," << zncc_gauss_recon << "\n";
    csv << "Salt & Pepper (%12)," << zncc_sp_noisy << "," << zncc_sp_recon << "\n";
    csv.close();

    return 0;
}
