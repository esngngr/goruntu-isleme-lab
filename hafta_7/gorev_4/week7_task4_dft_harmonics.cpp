#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <iomanip>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static bool isPow2Length(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// Temiz sinus sinyali uretici (N 2'nin kuvveti)
static std::vector<double> makeCleanSinusoid(
    size_t n,
    double amp,
    double freq_hz,
    double phase_rad,
    double fs = 1000.0
) {
    if (!isPow2Length(n)) {
        throw std::invalid_argument("Sinyal boyutu 2'nin kuvveti olmalidir!");
    }
    std::vector<double> sig(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / fs;
        sig[i] = amp * std::sin(2.0 * M_PI * freq_hz * t + phase_rad);
    }
    return sig;
}

// [0, 1] genlik oranina gore gurultu ekleyici
static std::vector<double> addRatioNoise(
    const std::vector<double>& clean_sig,
    double ratio,
    unsigned int seed = 404
) {
    double clamped = std::max(0.0, std::min(1.0, ratio));
    double peak = 0.0;
    for (double v : clean_sig) {
        peak = std::max(peak, std::abs(v));
    }

    double scale = peak * clamped;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<double> noisy(clean_sig.size());
    for (size_t i = 0; i < clean_sig.size(); ++i) {
        noisy[i] = clean_sig[i] + dist(rng) * scale;
    }
    return noisy;
}

// Gorev 4: 2'nin kuvveti uzunluktaki vektor uzerinde DFT yapip
// tek tarafli normalize harmonik genlik vektorunu geri dondurur.
static std::vector<double> computeHarmonicSpectrum(const std::vector<double>& time_vec) {
    const size_t n = time_vec.size();
    if (!isPow2Length(n)) {
        throw std::invalid_argument("DFT icin vektor boyutu 2'nin kuvveti olmalidir!");
    }

    const size_t half_bins = n / 2;
    std::vector<double> harmonics(half_bins, 0.0);

    for (size_t k = 0; k < half_bins; ++k) {
        double re = 0.0;
        double im = 0.0;
        const double angle_step = 2.0 * M_PI * static_cast<double>(k) / static_cast<double>(n);

        for (size_t t_idx = 0; t_idx < n; ++t_idx) {
            double theta = angle_step * static_cast<double>(t_idx);
            re += time_vec[t_idx] * std::cos(theta);
            im -= time_vec[t_idx] * std::sin(theta);
        }

        double mag = std::hypot(re, im) / static_cast<double>(n);
        if (k > 0) {
            mag *= 2.0;
        }
        harmonics[k] = mag;
    }
    return harmonics;
}

static void saveSpectrumCsv(
    const std::string& path,
    const std::vector<double>& clean_h,
    const std::vector<double>& noisy_h,
    double fs,
    size_t n
) {
    std::ofstream ofs(path);
    ofs << "bin,freq_hz,clean_harmonic,noisy_harmonic\n";
    double df = fs / static_cast<double>(n);
    for (size_t k = 0; k < clean_h.size(); ++k) {
        ofs << k << "," << (static_cast<double>(k) * df) << ","
            << std::setprecision(8) << clean_h[k] << "," << noisy_h[k] << "\n";
    }
}

int main() {
    const size_t N = 512; // 2^9
    const double amp = 5.0;
    const double freq_hz = 10.0;
    const double phase_rad = M_PI / 4.0;
    const double fs = 1000.0;
    const double noise_ratio = 0.25;

    std::vector<double> clean_vec = makeCleanSinusoid(N, amp, freq_hz, phase_rad, fs);
    std::vector<double> noisy_vec = addRatioNoise(clean_vec, noise_ratio, 404);

    std::vector<double> clean_harmonics = computeHarmonicSpectrum(clean_vec);
    std::vector<double> noisy_harmonics = computeHarmonicSpectrum(noisy_vec);

    auto findTopBin = [&](const std::vector<double>& h) {
        size_t best_k = 1;
        for (size_t k = 1; k < h.size(); ++k) {
            if (h[k] > h[best_k]) {
                best_k = k;
            }
        }
        return std::make_pair(best_k, h[best_k]);
    };

    auto [clean_bin, clean_peak] = findTopBin(clean_harmonics);
    auto [noisy_bin, noisy_peak] = findTopBin(noisy_harmonics);
    double df = fs / static_cast<double>(N);

    std::cout << "==============================================================\n";
    std::cout << "Hafta 7 - Gorev 4: DFT Harmonik Vektor Analizi\n";
    std::cout << "N = " << N << " (2^9), fs = " << fs << " Hz, df = " << df << " Hz/bin\n";
    std::cout << "Gurultusuz Baskin Harmonik : bin=" << clean_bin
              << " (" << (clean_bin * df) << " Hz), Genlik=" << clean_peak << "\n";
    std::cout << "Gurultulu Baskin Harmonik  : bin=" << noisy_bin
              << " (" << (noisy_bin * df) << " Hz), Genlik=" << noisy_peak << "\n";
    std::cout << "==============================================================\n";

    saveSpectrumCsv("/content/harmonics_data.csv", clean_harmonics, noisy_harmonics, fs, N);
    return 0;
}
