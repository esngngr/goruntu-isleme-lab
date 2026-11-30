#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <complex>
#include <random>
#include <algorithm>
#include <iomanip>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

using ComplexVal = std::complex<double>;
using ComplexGrid = std::vector<std::vector<ComplexVal>>;

enum class FilterMode {
    LowPass,
    HighPass,
    BandPass,
    BandReject
};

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

static cv::Mat loadGraySafe(const std::string& img_path, const std::string& pgm_fallback) {
    cv::Mat img = cv::imread(img_path, cv::IMREAD_GRAYSCALE);
    if (!img.empty()) return img;
    return readPgmGray(pgm_fallback);
}

static cv::Mat cropPow2Square(const cv::Mat& src, int max_side = 128) {
    int side = 1;
    int cap = std::min({src.cols, src.rows, max_side});
    while (side * 2 <= cap) {
        side *= 2;
    }
    int x0 = (src.cols - side) / 2;
    int y0 = (src.rows - side) / 2;
    return src(cv::Rect(x0, y0, side, side)).clone();
}

static cv::Mat addGaussianNoise(const cv::Mat& img, double sigma, unsigned int seed = 1001) {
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

static cv::Mat addSaltPepperNoise(const cv::Mat& img, double ratio, unsigned int seed = 1002) {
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

static std::vector<ComplexVal> dft1D_dir(const std::vector<ComplexVal>& vec, bool inverse) {
    const size_t n = vec.size();
    std::vector<ComplexVal> out(n, ComplexVal(0.0, 0.0));
    const double sgn = inverse ? 1.0 : -1.0;
    const double step = 2.0 * M_PI / static_cast<double>(n);

    for (size_t k = 0; k < n; ++k) {
        ComplexVal acc(0.0, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double angle = step * static_cast<double>((k * i) % n);
            acc += vec[i] * ComplexVal(std::cos(angle), sgn * std::sin(angle));
        }
        if (inverse) acc /= static_cast<double>(n);
        out[k] = acc;
    }
    return out;
}

static ComplexGrid computeForward2D(const cv::Mat& gray) {
    int rows = gray.rows, cols = gray.cols;
    ComplexGrid grid(rows, std::vector<ComplexVal>(cols));
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            grid[r][c] = ComplexVal(static_cast<double>(gray.at<uchar>(r, c)), 0.0);
        }
    }
    for (int r = 0; r < rows; ++r) {
        grid[r] = dft1D_dir(grid[r], false);
    }
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col(rows);
        for (int r = 0; r < rows; ++r) col[r] = grid[r][c];
        std::vector<ComplexVal> out_col = dft1D_dir(col, false);
        for (int r = 0; r < rows; ++r) grid[r][c] = out_col[r];
    }
    return grid;
}

static cv::Mat computeInverse2D(const ComplexGrid& spec, bool preserve_dc_offset = false) {
    int rows = static_cast<int>(spec.size());
    int cols = static_cast<int>(spec[0].size());
    ComplexGrid work = spec;

    for (int r = 0; r < rows; ++r) {
        work[r] = dft1D_dir(work[r], true);
    }
    for (int c = 0; c < cols; ++c) {
        std::vector<ComplexVal> col(rows);
        for (int r = 0; r < rows; ++r) col[r] = work[r][c];
        std::vector<ComplexVal> out_col = dft1D_dir(col, true);
        for (int r = 0; r < rows; ++r) work[r][c] = out_col[r];
    }

    cv::Mat out(rows, cols, CV_8UC1);
    double shift = preserve_dc_offset ? 128.0 : 0.0;
    for (int r = 0; r < rows; ++r) {
        uchar* p = out.ptr<uchar>(r);
        for (int c = 0; c < cols; ++c) {
            double val = work[r][c].real() + shift;
            val = std::max(0.0, std::min(255.0, val));
            p[c] = static_cast<uchar>(std::round(val));
        }
    }
    return out;
}

static cv::Mat applyFrequencyFilter2D(
    const cv::Mat& gray_img,
    FilterMode mode,
    double d_low,
    double d_high
) {
    ComplexGrid spec = computeForward2D(gray_img);
    int rows = gray_img.rows, cols = gray_img.cols;

    for (int r = 0; r < rows; ++r) {
        int sr = (r < rows / 2) ? r : (r - rows);
        for (int c = 0; c < cols; ++c) {
            int sc = (c < cols / 2) ? c : (c - cols);
            double radius = std::hypot(static_cast<double>(sr), static_cast<double>(sc));

            bool keep = false;
            switch (mode) {
                case FilterMode::LowPass:
                    keep = (radius <= d_low);
                    break;
                case FilterMode::HighPass:
                    keep = (radius >= d_high);
                    break;
                case FilterMode::BandPass:
                    keep = (radius >= d_low && radius <= d_high);
                    break;
                case FilterMode::BandReject:
                    keep = !(radius >= d_low && radius <= d_high);
                    break;
            }

            if (!keep) {
                spec[r][c] = ComplexVal(0.0, 0.0);
            }
        }
    }

    bool add_mid_gray = (mode == FilterMode::HighPass || mode == FilterMode::BandPass);
    return computeInverse2D(spec, add_mid_gray);
}

static cv::Mat makeGrid2x2(
    const cv::Mat& tl, const std::string& t_tl,
    const cv::Mat& tr, const std::string& t_tr,
    const cv::Mat& bl, const std::string& t_bl,
    const cv::Mat& br, const std::string& t_br
) {
    auto toBgr = [](const cv::Mat& g) {
        cv::Mat b;
        cv::cvtColor(g, b, cv::COLOR_GRAY2BGR);
        return b;
    };
    cv::Mat m_tl = toBgr(tl), m_tr = toBgr(tr), m_bl = toBgr(bl), m_br = toBgr(br);

    int w = m_tl.cols, h = m_tl.rows, pad = 12, head = 28;
    cv::Mat canvas(head * 2 + h * 2 + pad * 3, pad * 3 + w * 2, CV_8UC3, cv::Scalar(255, 255, 255));

    m_tl.copyTo(canvas(cv::Rect(pad, head, w, h)));
    m_tr.copyTo(canvas(cv::Rect(pad * 2 + w, head, w, h)));
    m_bl.copyTo(canvas(cv::Rect(pad, head * 2 + h + pad, w, h)));
    m_br.copyTo(canvas(cv::Rect(pad * 2 + w, head * 2 + h + pad, w, h)));

    cv::putText(canvas, t_tl, cv::Point(pad, head - 8),                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(canvas, t_tr, cv::Point(pad * 2 + w, head - 8),                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(canvas, t_bl, cv::Point(pad, head * 2 + h + pad - 8),            cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(canvas, t_br, cv::Point(pad * 2 + w, head * 2 + h + pad - 8),    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return canvas;
}

int main() {
    cv::Mat raw_gray = loadGraySafe("/content/new_input_verified.png", "/content/new_input_verified.pgm");
    if (raw_gray.empty()) {
        std::cerr << "[HATA] /content/new_input_verified.png ve .pgm okunamadi." << std::endl;
        return 1;
    }

    cv::Mat orig = cropPow2Square(raw_gray, 128);
    cv::Mat gauss_img = addGaussianNoise(orig, 30.0, 1001);
    cv::Mat sp_img    = addSaltPepperNoise(orig, 0.10, 1002);

    const double d_lp = 18.0;
    const double d_hp = 12.0;
    const double d_bp_low = 8.0, d_bp_high = 26.0;
    const double d_br_low = 12.0, d_br_high = 28.0;

    cv::Mat c_lp = applyFrequencyFilter2D(orig, FilterMode::LowPass,    d_lp,       0.0);
    cv::Mat c_hp = applyFrequencyFilter2D(orig, FilterMode::HighPass,   0.0,        d_hp);
    cv::Mat c_bp = applyFrequencyFilter2D(orig, FilterMode::BandPass,   d_bp_low,   d_bp_high);
    cv::Mat c_br = applyFrequencyFilter2D(orig, FilterMode::BandReject, d_br_low,   d_br_high);

    cv::Mat g_lp = applyFrequencyFilter2D(gauss_img, FilterMode::LowPass,    d_lp,     0.0);
    cv::Mat s_lp = applyFrequencyFilter2D(sp_img,    FilterMode::LowPass,    d_lp,     0.0);
    cv::Mat g_br = applyFrequencyFilter2D(gauss_img, FilterMode::BandReject, d_br_low, d_br_high);
    cv::Mat s_hp = applyFrequencyFilter2D(sp_img,    FilterMode::HighPass,   0.0,      d_hp);

    cv::Mat panel_clean = makeGrid2x2(
        c_lp, "Low-Pass (D0=18)",
        c_hp, "High-Pass (D0=12, +128)",
        c_bp, "Band-Pass (8..26, +128)",
        c_br, "Band-Reject (12..28)"
    );

    cv::Mat panel_noisy = makeGrid2x2(
        g_lp, "Gauss -> Low-Pass (D0=18)",
        s_lp, "Salt&Pepper -> Low-Pass (D0=18)",
        g_br, "Gauss -> Band-Reject (12..28)",
        s_hp, "Salt&Pepper -> High-Pass (+128)"
    );

    cv::imwrite("/content/week7_task10_clean_filters.png", panel_clean);
    cv::imwrite("/content/week7_task10_noisy_filters.png", panel_noisy);

    std::cout << "[OK] Gorseller yazildi." << std::endl;
    return 0;
}
