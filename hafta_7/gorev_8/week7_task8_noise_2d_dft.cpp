#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <complex>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using ComplexVal = std::complex<double>;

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

static std::vector<ComplexVal> dft1D(const std::vector<ComplexVal>& sig) {
    const size_t len = sig.size();
    std::vector<ComplexVal> out(len, ComplexVal(0.0, 0.0));
    const double step = 2.0 * M_PI / static_cast<double>(len);

    for (size_t k = 0; k < len; ++k) {
        ComplexVal acc(0.0, 0.0);
        for (size_t n = 0; n < len; ++n) {
            double theta = step * static_cast<double>((k * n) % len);
            acc += sig[n] * ComplexVal(std::cos(theta), -std::sin(theta));
        }
        out[k] = acc;
    }
    return out;
}

static cv::Mat cropCenterPow2(const cv::Mat& src, int max_side = 256) {
    int side = 1;
    int bound = std::min({src.cols, src.rows, max_side});
    while (side * 2 <= bound) {
        side *= 2;
    }
    int x0 = (src.cols - side) / 2;
    int y0 = (src.rows - side) / 2;
    return src(cv::Rect(x0, y0, side, side)).clone();
}

// Fonksiyon 1: Gauss gurultu ekleyici (noise_strength: standart sapma / kuvvet)
static cv::Mat injectGaussianNoise(
    const cv::Mat& gray_img,
    double noise_strength,
    unsigned int seed = 801
) {
    if (noise_strength < 0.0) {
        throw std::invalid_argument("Gauss gurultu kuvveti negatif olamaz!");
    }
    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss_dist(0.0, noise_strength);

    cv::Mat noisy(gray_img.size(), CV_8UC1);
    for (int r = 0; r < gray_img.rows; ++r) {
        const uchar* src_row = gray_img.ptr<uchar>(r);
        uchar* dst_row = noisy.ptr<uchar>(r);
        for (int c = 0; c < gray_img.cols; ++c) {
            double val = static_cast<double>(src_row[c]) + gauss_dist(rng);
            val = std::max(0.0, std::min(255.0, val));
            dst_row[c] = static_cast<uchar>(std::round(val));
        }
    }
    return noisy;
}

// Fonksiyon 2: Salt & Pepper gurultu ekleyici (noise_ratio: [0, 1] bozulma orani)
static cv::Mat injectSaltAndPepperNoise(
    const cv::Mat& gray_img,
    double noise_ratio,
    unsigned int seed = 802
) {
    if (noise_ratio < 0.0 || noise_ratio > 1.0) {
        throw std::invalid_argument("Salt & Pepper gurultu orani [0, 1] araliginda olmalidir!");
    }
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> prob_dist(0.0, 1.0);

    cv::Mat noisy = gray_img.clone();
    double half_ratio = noise_ratio * 0.5;

    for (int r = 0; r < noisy.rows; ++r) {
        uchar* row_ptr = noisy.ptr<uchar>(r);
        for (int c = 0; c < noisy.cols; ++c) {
            double p = prob_dist(rng);
            if (p < half_ratio) {
                row_ptr[c] = 0;
            } else if (p < noise_ratio) {
                row_ptr[c] = 255;
            }
        }
    }
    return noisy;
}

static cv::Mat compute2DHarmonicSpectrum(const cv::Mat& gray_patch) {
    const int rows = gray_patch.rows;
    const int cols = gray_patch.cols;

    std::vector<std::vector<ComplexVal>> grid(rows, std::vector<ComplexVal>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            grid[r][c] = ComplexVal(static_cast<double>(gray_patch.at<uchar>(r, c)), 0.0);
        }
    }

    for (int r = 0; r < rows; ++r) grid[r] = dft1D(grid[r]);
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col_in(rows);
        for (int r = 0; r < rows; ++r) col_in[r] = grid[r][c];
        std::vector<ComplexVal> col_out = dft1D(col_in);
        for (int r = 0; r < rows; ++r) grid[r][c] = col_out[r];
    }

    cv::Mat log_mag(rows, cols, CV_64FC1);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            log_mag.at<double>(r, c) = std::log1p(std::abs(grid[r][c]));
        }
    }

    int cx = cols / 2;
    int cy = rows / 2;
    cv::Mat q0(log_mag, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(log_mag, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(log_mag, cv::Rect(0, cy, cx, cy));
    cv::Mat q3(log_mag, cv::Rect(cx, cy, cx, cy));

    cv::Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

    return log_mag;
}

static cv::Mat toDisplayU8(const cv::Mat& f64_mat) {
    cv::Mat u8_mat;
    cv::normalize(f64_mat, u8_mat, 0, 255, cv::NORM_MINMAX, CV_8UC1);
    cv::Mat bgr;
    cv::cvtColor(u8_mat, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
}

static cv::Mat buildThreePanelRow(
    const cv::Mat& left_bgr, const std::string& left_title,
    const cv::Mat& mid_bgr,  const std::string& mid_title,
    const cv::Mat& right_bgr, const std::string& right_title
) {
    int w = left_bgr.cols;
    int h = left_bgr.rows;
    int pad = 12;
    int head = 32;

    cv::Mat canvas(head + h + pad, pad * 4 + w * 3, CV_8UC3, cv::Scalar(255, 255, 255));
    left_bgr.copyTo(canvas(cv::Rect(pad, head, w, h)));
    mid_bgr.copyTo(canvas(cv::Rect(pad * 2 + w, head, w, h)));
    right_bgr.copyTo(canvas(cv::Rect(pad * 3 + w * 2, head, w, h)));

    cv::putText(canvas, left_title,  cv::Point(pad, 22),             cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(canvas, mid_title,   cv::Point(pad * 2 + w, 22),     cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(canvas, right_title, cv::Point(pad * 3 + w * 2, 22), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return canvas;
}

int main(int argc, char** argv) {
    std::string img_path = (argc > 1) ? argv[1] : "/content/new_input_verified.png";
    cv::Mat raw_gray = loadGrayImageSafe(img_path, "/content/new_input_verified.pgm");
    if (raw_gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << img_path << std::endl;
        return 1;
    }

    cv::Mat orig_patch = cropCenterPow2(raw_gray, 256);

    double gauss_strength = 35.0;
    double sp_ratio = 0.12;

    cv::Mat gauss_img = injectGaussianNoise(orig_patch, gauss_strength, 801);
    cv::Mat sp_img    = injectSaltAndPepperNoise(orig_patch, sp_ratio, 802);

    cv::Mat harm_orig  = compute2DHarmonicSpectrum(orig_patch);
    cv::Mat harm_gauss = compute2DHarmonicSpectrum(gauss_img);
    cv::Mat harm_sp    = compute2DHarmonicSpectrum(sp_img);

    cv::Mat orig_bgr, gauss_bgr, sp_bgr;
    cv::cvtColor(orig_patch, orig_bgr, cv::COLOR_GRAY2BGR);
    cv::cvtColor(gauss_img,  gauss_bgr, cv::COLOR_GRAY2BGR);
    cv::cvtColor(sp_img,     sp_bgr,    cv::COLOR_GRAY2BGR);

    cv::Mat spatial_panel = buildThreePanelRow(
        orig_bgr,  "1. Orijinal (" + std::to_string(orig_patch.cols) + "x" + std::to_string(orig_patch.rows) + ")",
        gauss_bgr, "2. Gauss (Kuvvet=35.0)",
        sp_bgr,    "3. Salt&Pepper (Oran=0.12)"
    );

    cv::Mat harmonic_panel = buildThreePanelRow(
        toDisplayU8(harm_orig),  "1. Orijinal Harmonik Matris",
        toDisplayU8(harm_gauss), "2. Gauss Harmonik Matris",
        toDisplayU8(harm_sp),    "3. Salt&Pepper Harmonik Matris"
    );

    cv::imwrite("/content/week7_task8_noisy_images.png", spatial_panel);
    cv::imwrite("/content/week7_task8_harmonic_comparison.png", harmonic_panel);

    std::cout << "=====================================================================" << std::endl;
    std::cout << "Hafta 7 - Gorev 8: Gauss ve Salt&Pepper 2D-DFT Harmonik Kiyasi" << std::endl;
    std::cout << "Orijinal Ort. Log Genlik  : " << cv::mean(harm_orig)[0] << std::endl;
    std::cout << "Gauss Ort. Log Genlik     : " << cv::mean(harm_gauss)[0] << std::endl;
    std::cout << "Salt&Pepper Ort. Log Gen. : " << cv::mean(harm_sp)[0] << std::endl;
    std::cout << "=====================================================================" << std::endl;
    return 0;
}
