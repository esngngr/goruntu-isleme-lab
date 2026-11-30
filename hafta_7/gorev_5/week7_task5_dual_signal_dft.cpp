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

static bool isPow2Len(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// 1. Sinusoidal sinyal uretici (N = 2^k)
static std::vector<double> buildTone(
    size_t n,
    double amp,
    double freq_hz,
    double phase_rad,
    double fs = 512.0
) {
    if (!isPow2Len(n)) {
        throw std::invalid_argument("Sinyal uzunlugu 2'nin kuvveti olmalidir!");
    }
    std::vector<double> out(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / fs;
        out[i] = amp * std::sin(2.0 * M_PI * freq_hz * t + phase_rad);
    }
    return out;
}

// 2. Genlik oranina gore rastgele gurultu ekleyici
static std::vector<double> addNoiseByPeak(
    const std::vector<double>& clean_sig,
    double ratio,
    unsigned int seed
) {
    double clamped = std::max(0.0, std::min(1.0, ratio));
    double peak = 0.0;
    for (double v : clean_sig) {
        peak = std::max(peak, std::abs(v));
    }

    double bound = peak * clamped;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    std::vector<double> noisy(clean_sig.size());
    for (size_t i = 0; i < clean_sig.size(); ++i) {
        noisy[i] = clean_sig[i] + uni(rng) * bound;
    }
    return noisy;
}

// 3. Iki sinyali eleman bazinda toplar
static std::vector<double> combineTwoWaves(
    const std::vector<double>& a,
    const std::vector<double>& b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Sinyal uzunluklari esit olmalidir!");
    }
    std::vector<double> sum_vec(a.size(), 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
        sum_vec[i] = a[i] + b[i];
    }
    return sum_vec;
}

// 4. 2'nin kuvveti uzunluktaki vektor uzerinde DFT yapip harmonik genlik vektorunu dondurur
static std::vector<double> runDftHarmonics(const std::vector<double>& time_vec) {
    const size_t n = time_vec.size();
    if (!isPow2Len(n)) {
        throw std::invalid_argument("DFT icin vektor boyutu 2'nin kuvveti olmalidir!");
    }

    const size_t half_bins = n / 2;
    std::vector<double> harm(half_bins, 0.0);

    for (size_t k = 0; k < half_bins; ++k) {
        double re = 0.0;
        double im = 0.0;
        const double step = 2.0 * M_PI * static_cast<double>(k) / static_cast<double>(n);

        for (size_t i = 0; i < n; ++i) {
            double theta = step * static_cast<double>(i);
            re += time_vec[i] * std::cos(theta);
            im -= time_vec[i] * std::sin(theta);
        }

        double mag = std::hypot(re, im) / static_cast<double>(n);
        if (k > 0) {
            mag *= 2.0;
        }
        harm[k] = mag;
    }
    return harm;
}

static size_t argMaxBin(const std::vector<double>& h) {
    size_t best = 1;
    for (size_t k = 1; k < h.size(); ++k) {
        if (h[k] > h[best]) {
            best = k;
        }
    }
    return best;
}

int main() {
    const size_t N = 512;    // 2^9
    const double fs = 512.0; // df = fs / N = 1.0 Hz/bin

    // Sinyal 1: f1 = 50 Hz, A1 = 12 + gurultu
    std::vector<double> s1_clean = buildTone(N, 12.0, 50.0, 0.0, fs);
    std::vector<double> s1_noisy = addNoiseByPeak(s1_clean, 0.22, 501);

    // Sinyal 2: f2 = 30 Hz, A2 = 5 + gurultu
    std::vector<double> s2_clean = buildTone(N, 5.0, 30.0, M_PI / 6.0, fs);
    std::vector<double> s2_noisy = addNoiseByPeak(s2_clean, 0.25, 302);

    // Ayri ayri DFT harmonik analizleri
    std::vector<double> harm_s1 = runDftHarmonics(s1_noisy);
    std::vector<double> harm_s2 = runDftHarmonics(s2_noisy);

    // Iki sinyalin toplami ve toplam sinyalin DFT harmonik analizi
    std::vector<double> sum_wave = combineTwoWaves(s1_noisy, s2_noisy);
    std::vector<double> harm_sum = runDftHarmonics(sum_wave);

    double df = fs / static_cast<double>(N);
    size_t b1 = argMaxBin(harm_s1);
    size_t b2 = argMaxBin(harm_s2);

    std::cout << "====================================================================\n";
    std::cout << "Hafta 7 - Gorev 5: Iki Gurultulu Sinyalin Ayri ve Toplam DFT Analizi\n";
    std::cout << "N = " << N << ", fs = " << fs << " Hz, df = " << df << " Hz/bin\n";
    std::cout << "Sinyal 1 (f=50Hz, A=12) Baskin Bin : " << b1 << " Hz -> Genlik: " << harm_s1[b1] << "\n";
    std::cout << "Sinyal 2 (f=30Hz, A=5)  Baskin Bin : " << b2 << " Hz -> Genlik: " << harm_s2[b2] << "\n";
    std::cout << "Toplam Sinyal 30 Hz Harmonik Genligi: " << harm_sum[30] << "\n";
    std::cout << "Toplam Sinyal 50 Hz Harmonik Genligi: " << harm_sum[50] << "\n";
    std::cout << "====================================================================\n";

    std::ofstream t_out("/content/task5_time_series.csv");
    t_out << "sample,time_s,s1_noisy,s2_noisy,sum_wave\n";
    for (size_t i = 0; i < N; ++i) {
        t_out << i << "," << (static_cast<double>(i) / fs) << ","
              << std::setprecision(8) << s1_noisy[i] << "," << s2_noisy[i] << "," << sum_wave[i] << "\n";
    }
    t_out.close();

    std::ofstream f_out("/content/task5_dft_bins.csv");
    f_out << "bin,freq_hz,harm_s1,harm_s2,harm_sum\n";
    for (size_t k = 0; k < harm_sum.size(); ++k) {
        f_out << k << "," << (static_cast<double>(k) * df) << ","
              << std::setprecision(8) << harm_s1[k] << "," << harm_s2[k] << "," << harm_sum[k] << "\n";
    }
    f_out.close();

    return 0;
}
