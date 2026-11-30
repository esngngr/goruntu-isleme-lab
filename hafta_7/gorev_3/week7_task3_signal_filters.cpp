#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void createCleanWave(
    std::vector<double>& out_wave,
    double amp,
    double freq_hz,
    double phase_rad,
    double fs = 1000.0
) {
    for (size_t i = 0; i < out_wave.size(); ++i) {
        double t = static_cast<double>(i) / fs;
        out_wave[i] = amp * std::sin(2.0 * M_PI * freq_hz * t + phase_rad);
    }
}

static std::vector<double> corruptWithRatioNoise(
    const std::vector<double>& clean_wave,
    double ratio,
    unsigned int seed = 313
) {
    double clamped = std::max(0.0, std::min(1.0, ratio));
    double peak = 0.0;
    for (double v : clean_wave) {
        peak = std::max(peak, std::abs(v));
    }

    double bound = peak * clamped;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<double> noisy(clean_wave.size());
    for (size_t i = 0; i < clean_wave.size(); ++i) {
        noisy[i] = clean_wave[i] + dist(rng) * bound;
    }
    return noisy;
}

static std::vector<double> applyGaussian1D(
    const std::vector<double>& signal,
    int win_radius = 4,
    double sigma = 1.6
) {
    int n = static_cast<int>(signal.size());
    std::vector<double> kernel(2 * win_radius + 1, 0.0);
    double w_sum = 0.0;

    for (int k = -win_radius; k <= win_radius; ++k) {
        double val = std::exp(-static_cast<double>(k * k) / (2.0 * sigma * sigma));
        kernel[k + win_radius] = val;
        w_sum += val;
    }
    for (double& w : kernel) {
        w /= w_sum;
    }

    std::vector<double> filtered(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -win_radius; k <= win_radius; ++k) {
            int idx = std::max(0, std::min(n - 1, i + k));
            acc += signal[idx] * kernel[k + win_radius];
        }
        filtered[i] = acc;
    }
    return filtered;
}

static std::vector<double> applyMedian1D(
    const std::vector<double>& signal,
    int win_radius = 4
) {
    int n = static_cast<int>(signal.size());
    std::vector<double> filtered(n, 0.0);
    std::vector<double> window;
    window.reserve(2 * win_radius + 1);

    for (int i = 0; i < n; ++i) {
        window.clear();
        for (int k = -win_radius; k <= win_radius; ++k) {
            int idx = std::max(0, std::min(n - 1, i + k));
            window.push_back(signal[idx]);
        }
        std::sort(window.begin(), window.end());
        filtered[i] = window[window.size() / 2];
    }
    return filtered;
}

static std::pair<double, double> computeErrors(
    const std::vector<double>& ref_wave,
    const std::vector<double>& est_wave
) {
    double mae = 0.0;
    double mse = 0.0;
    size_t n = ref_wave.size();
    for (size_t i = 0; i < n; ++i) {
        double diff = ref_wave[i] - est_wave[i];
        mae += std::abs(diff);
        mse += diff * diff;
    }
    return {mae / static_cast<double>(n), std::sqrt(mse / static_cast<double>(n))};
}

static void renderFilterComparison(
    const std::vector<double>& noisy_wave,
    const std::vector<double>& gauss_wave,
    const std::vector<double>& median_wave,
    const std::vector<double>& clean_wave,
    const std::string& out_path
) {
    const int W = 940;
    const int H = 760;
    cv::Mat board(H, W, CV_8UC3, cv::Scalar(255, 255, 255));

    const int pad_x = 55;
    const int pad_y = 36;
    const int plot_w = W - 2 * pad_x;
    const int panel_h = 140;
    const int gap_y = 42;

    double y_scale = 8.0;

    auto drawPanel = [&](const std::vector<double>& series, int top_y, const std::string& label, cv::Scalar bgr) {
        int mid_y = top_y + panel_h / 2;
        cv::line(board, cv::Point(pad_x, mid_y), cv::Point(W - pad_x, mid_y), cv::Scalar(200, 200, 200), 1);
        cv::line(board, cv::Point(pad_x, top_y), cv::Point(pad_x, top_y + panel_h), cv::Scalar(200, 200, 200), 1);

        size_t n = series.size();
        for (size_t i = 0; i + 1 < n; ++i) {
            int x1 = pad_x + static_cast<int>((static_cast<double>(i) / n) * plot_w);
            int y1 = mid_y - static_cast<int>((series[i] / y_scale) * (panel_h / 2));

            int x2 = pad_x + static_cast<int>((static_cast<double>(i + 1) / n) * plot_w);
            int y2 = mid_y - static_cast<int>((series[i + 1] / y_scale) * (panel_h / 2));

            cv::line(board, cv::Point(x1, y1), cv::Point(x2, y2), bgr, 2, cv::LINE_AA);
        }

        cv::putText(board, label, cv::Point(pad_x, top_y - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(0, 0, 0), 2);
    };

    int y0 = pad_y + 12;
    drawPanel(noisy_wave, y0, "1. Gurultulu Giris Sinyali", cv::Scalar(0, 0, 255));

    int y1 = y0 + panel_h + gap_y;
    drawPanel(gauss_wave, y1, "2. Gauss Filtresi Sonrasi (r=4, sigma=1.6)", cv::Scalar(215, 90, 20));

    int y2 = y1 + panel_h + gap_y;
    drawPanel(median_wave, y2, "3. Medyan Filtresi Sonrasi (r=4)", cv::Scalar(25, 145, 35));

    int y3 = y2 + panel_h + gap_y;
    drawPanel(clean_wave, y3, "4. Referans Temiz Sinusoidal Dalga", cv::Scalar(160, 40, 140));

    cv::imwrite(out_path, board);
    std::cout << "[OK] Filtre karsilastirma grafigi kaydedildi -> " << out_path << std::endl;
}

int main() {
    const size_t N = 512;
    const double amp = 5.0;
    const double freq_hz = 10.0;
    const double phase_rad = M_PI / 4.0;
    const double fs = 1000.0;
    const double noise_ratio = 0.25;

    std::vector<double> clean_wave(N, 0.0);
    createCleanWave(clean_wave, amp, freq_hz, phase_rad, fs);

    std::vector<double> noisy_wave = corruptWithRatioNoise(clean_wave, noise_ratio, 313);
    std::vector<double> gauss_wave = applyGaussian1D(noisy_wave, 4, 1.6);
    std::vector<double> median_wave = applyMedian1D(noisy_wave, 4);

    auto [mae_noisy, rmse_noisy] = computeErrors(clean_wave, noisy_wave);
    auto [mae_gauss, rmse_gauss] = computeErrors(clean_wave, gauss_wave);
    auto [mae_median, rmse_median] = computeErrors(clean_wave, median_wave);

    std::cout << "========================================================\n";
    std::cout << "Hafta 7 - Gorev 3: Gauss ve Medyan Filtre Analizi\n";
    std::cout << "Gurultulu  -> MAE: " << mae_noisy  << " | RMSE: " << rmse_noisy  << "\n";
    std::cout << "Gauss (1D) -> MAE: " << mae_gauss  << " | RMSE: " << rmse_gauss  << "\n";
    std::cout << "Medyan(1D) -> MAE: " << mae_median << " | RMSE: " << rmse_median << "\n";
    std::cout << "========================================================\n";

    renderFilterComparison(noisy_wave, gauss_wave, median_wave, clean_wave, "/content/week7_task3_filtered_waves.png");
    return 0;
}
