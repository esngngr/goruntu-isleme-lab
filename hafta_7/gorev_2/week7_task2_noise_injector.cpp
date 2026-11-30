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

// Girdi vektorunu sinüs degerleriyle dolduran yardimci uretici
void buildBaseWave(
    std::vector<double>& target,
    double amp,
    double freq_hz,
    double phase_rad,
    double fs = 1000.0
) {
    for (size_t i = 0; i < target.size(); ++i) {
        double t = static_cast<double>(i) / fs;
        target[i] = amp * std::sin(2.0 * M_PI * freq_hz * t + phase_rad);
    }
}

// Girdi vektorundeki genlige ve [0, 1] gurultu oranina gore her elemana rastgele gurultu ekler
std::vector<double> applyAmplitudeNoiseRatio(
    const std::vector<double>& input_vec,
    double noise_ratio,
    unsigned int seed = 101
) {
    if (noise_ratio < 0.0 || noise_ratio > 1.0) {
        throw std::invalid_argument("Gurultu orani [0, 1] araliginda olmalidir!");
    }

    double peak_amp = 0.0;
    for (double val : input_vec) {
        peak_amp = std::max(peak_amp, std::abs(val));
    }

    double noise_span = peak_amp * noise_ratio;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> rand_unit(-1.0, 1.0);

    std::vector<double> noisy_out(input_vec.size());
    for (size_t i = 0; i < input_vec.size(); ++i) {
        noisy_out[i] = input_vec[i] + rand_unit(gen) * noise_span;
    }
    return noisy_out;
}

// Gurultu eklenmis degerleri grafik olarak kaydeder
void renderNoisyWavePlot(
    const std::vector<double>& noisy_vec,
    double noise_ratio,
    const std::string& out_path
) {
    int width = 900;
    int height = 300;
    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));

    int margin = 50;
    int plot_w = width - 2 * margin;
    int plot_h = height - 2 * margin;
    int mid_y = margin + plot_h / 2;

    cv::line(canvas, cv::Point(margin, mid_y), cv::Point(width - margin, mid_y), cv::Scalar(200, 200, 200), 1);
    cv::line(canvas, cv::Point(margin, margin), cv::Point(margin, height - margin), cv::Scalar(200, 200, 200), 1);

    double max_axis = 1.0;
    for (double v : noisy_vec) {
        max_axis = std::max(max_axis, std::abs(v));
    }
    max_axis *= 1.25;

    size_t n = noisy_vec.size();
    for (size_t i = 0; i + 1 < n; ++i) {
        int x1 = margin + static_cast<int>((static_cast<double>(i) / n) * plot_w);
        int y1 = mid_y - static_cast<int>((noisy_vec[i] / max_axis) * (plot_h / 2));

        int x2 = margin + static_cast<int>((static_cast<double>(i + 1) / n) * plot_w);
        int y2 = mid_y - static_cast<int>((noisy_vec[i + 1] / max_axis) * (plot_h / 2));

        cv::line(canvas, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
    }

    std::string label = "2. Gurultulu Dalga (Oran=" + std::to_string(noise_ratio).substr(0, 4) +
                        ", N=" + std::to_string(n) + ")";
    cv::putText(canvas, label, cv::Point(margin, margin - 12),
                cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 0, 0), 2);

    cv::imwrite(out_path, canvas);
    std::cout << "[OK] Gurultulu sinyal grafigi kaydedildi -> " << out_path << std::endl;
}

int main() {
    const size_t N = 512; // 2^9
    std::vector<double> clean_wave(N, 0.0);

    double amp = 5.0;
    double freq_hz = 10.0;
    double phase_rad = M_PI / 4.0;
    double fs = 1000.0;
    double noise_ratio = 0.35; // [0, 1] araliginda

    buildBaseWave(clean_wave, amp, freq_hz, phase_rad, fs);
    std::vector<double> noisy_wave = applyAmplitudeNoiseRatio(clean_wave, noise_ratio, 101);

    renderNoisyWavePlot(noisy_wave, noise_ratio, "/content/week7_task2_noisy_signal.png");
    return 0;
}
