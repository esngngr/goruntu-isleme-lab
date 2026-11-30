#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static bool hasPowerOfTwoLength(size_t len) {
    return len > 0 && (len & (len - 1)) == 0;
}

void buildSineSignal(
    std::vector<double>& wave_buf,
    double amp,
    double phase_rad,
    double period_or_freq,
    bool is_period_sec = false,
    double fs = 1024.0
) {
    size_t n = wave_buf.size();
    if (!hasPowerOfTwoLength(n)) {
        throw std::invalid_argument("Vektor uzunlugu 2'nin kuvveti olmalidir!");
    }
    if (period_or_freq <= 0.0 || fs <= 0.0) {
        throw std::invalid_argument("Periyot/frekans ve ornekleme hizi pozitif olmalidir!");
    }

    double freq_hz = is_period_sec ? (1.0 / period_or_freq) : period_or_freq;
    for (size_t idx = 0; idx < n; ++idx) {
        double time_s = static_cast<double>(idx) / fs;
        wave_buf[idx] = amp * std::sin(2.0 * M_PI * freq_hz * time_s + phase_rad);
    }
}

void appendRandomNoise(std::vector<double>& wave_buf, double noise_sigma = 1.35, unsigned int seed = 77) {
    std::mt19937 engine(seed);
    std::normal_distribution<double> gauss(0.0, noise_sigma);

    for (double& sample : wave_buf) {
        sample += gauss(engine);
    }
}

void drawWavePanels(
    const std::vector<double>& pure_wave,
    const std::vector<double>& dist_wave,
    double peak_scale,
    const std::string& out_img_path
) {
    const int canvas_w = 920;
    const int canvas_h = 520;
    cv::Mat frame(canvas_h, canvas_w, CV_8UC3, cv::Scalar(255, 255, 255));

    const int pad = 52;
    const int inner_w = canvas_w - 2 * pad;
    const int inner_h = (canvas_h - 3 * pad) / 2;

    auto renderSubPlot = [&](const std::vector<double>& data, int top_y, const std::string& caption, cv::Scalar stroke_bgr) {
        int zero_line = top_y + inner_h / 2;

        cv::line(frame, cv::Point(pad, zero_line), cv::Point(canvas_w - pad, zero_line), cv::Scalar(195, 195, 195), 1);
        cv::line(frame, cv::Point(pad, top_y), cv::Point(pad, top_y + inner_h), cv::Scalar(195, 195, 195), 1);

        size_t count = data.size();
        for (size_t i = 0; i + 1 < count; ++i) {
            int x1 = pad + static_cast<int>((static_cast<double>(i) / count) * inner_w);
            int y1 = zero_line - static_cast<int>((data[i] / peak_scale) * (inner_h / 2));

            int x2 = pad + static_cast<int>((static_cast<double>(i + 1) / count) * inner_w);
            int y2 = zero_line - static_cast<int>((data[i + 1] / peak_scale) * (inner_h / 2));

            cv::line(frame, cv::Point(x1, y1), cv::Point(x2, y2), stroke_bgr, 2, cv::LINE_AA);
        }

        cv::putText(frame, caption, cv::Point(pad, top_y - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 0, 0), 2);
    };

    renderSubPlot(pure_wave, pad, "1. Sinusoidal Dalga Vektoru (N=" + std::to_string(pure_wave.size()) + ")", cv::Scalar(220, 90, 20));
    renderSubPlot(dist_wave, pad * 2 + inner_h, "2. Gurultulu Dalga Karsilastirmasi", cv::Scalar(30, 45, 220));

    cv::imwrite(out_img_path, frame);
    std::cout << "[OK] Cikti gorseli kaydedildi -> " << out_img_path << std::endl;
}

int main() {
    const size_t N = 512;
    std::vector<double> pure_signal(N, 0.0);

    const double amp = 4.2;
    const double freq_hz = 12.0;
    const double phase_rad = M_PI / 3.0;
    const double fs = 1024.0;

    buildSineSignal(pure_signal, amp, phase_rad, freq_hz, false, fs);

    std::vector<double> noisy_signal = pure_signal;
    appendRandomNoise(noisy_signal, 1.35, 77);

    drawWavePanels(pure_signal, noisy_signal, 7.5, "/content/week7_task1_sinusoid.png");
    return 0;
}
