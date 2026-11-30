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

struct SpectrumComplex {
    std::vector<double> re;
    std::vector<double> im;
};

static bool isPow2Length(size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

// 1. Sinusoidal dalga uretici (N = 2^k)
static std::vector<double> synthTone(
    size_t n,
    double amp,
    double freq_hz,
    double phase_rad,
    double fs = 512.0
) {
    if (!isPow2Length(n)) {
        throw std::invalid_argument("Sinyal uzunlugu 2'nin kuvveti olmalidir!");
    }
    std::vector<double> wave(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / fs;
        wave[i] = amp * std::sin(2.0 * M_PI * freq_hz * t + phase_rad);
    }
    return wave;
}

// 2. Genlik oranina gore rastgele gurultu ekleyici
static std::vector<double> addPeakRatioNoise(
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

// 3. Iki sinyali toplar
static std::vector<double> addSignals(
    const std::vector<double>& a,
    const std::vector<double>& b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Sinyal boyutlari ayni olmalidir!");
    }
    std::vector<double> out(a.size(), 0.0);
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + b[i];
    }
    return out;
}

// 4. Ileri DFT (kompleks spektrum dondurur)
static SpectrumComplex forwardDFT(const std::vector<double>& time_sig) {
    const size_t n = time_sig.size();
    if (!isPow2Length(n)) {
        throw std::invalid_argument("DFT icin uzunluk 2'nin kuvveti olmalidir!");
    }

    SpectrumComplex spec;
    spec.re.assign(n, 0.0);
    spec.im.assign(n, 0.0);

    const double two_pi_over_n = 2.0 * M_PI / static_cast<double>(n);
    for (size_t k = 0; k < n; ++k) {
        double sum_re = 0.0;
        double sum_im = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double theta = two_pi_over_n * static_cast<double>(k * i % n);
            sum_re += time_sig[i] * std::cos(theta);
            sum_im -= time_sig[i] * std::sin(theta);
        }
        spec.re[k] = sum_re;
        spec.im[k] = sum_im;
    }
    return spec;
}

// 5. Ters DFT (filtrelemis spektrumu zaman uzayina geri cevirir)
static std::vector<double> inverseDFT(const SpectrumComplex& spec) {
    const size_t n = spec.re.size();
    std::vector<double> recon(n, 0.0);
    const double two_pi_over_n = 2.0 * M_PI / static_cast<double>(n);

    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t k = 0; k < n; ++k) {
            double theta = two_pi_over_n * static_cast<double>(k * i % n);
            sum += spec.re[k] * std::cos(theta) - spec.im[k] * std::sin(theta);
        }
        recon[i] = sum / static_cast<double>(n);
    }
    return recon;
}

// Tek tarafli harmonik genlik vektorunu hesaplar (k = 0 .. N/2 - 1)
static std::vector<double> extractHarmonicAmplitudes(const SpectrumComplex& spec) {
    const size_t n = spec.re.size();
    const size_t half = n / 2;
    std::vector<double> harm(half, 0.0);

    for (size_t k = 0; k < half; ++k) {
        double mag = std::hypot(spec.re[k], spec.im[k]) / static_cast<double>(n);
        if (k > 0) {
            mag *= 2.0;
        }
        harm[k] = mag;
    }
    return harm;
}

// 6. Gorev 6 Frekans Filtresi:
// Harmonik genligi, tepe harmonik genliginin `threshold_ratio` oraninin
// altinda kalan tum harmonik binlerini (ve simetrik eslenigini) sifirlar,
// ardindan ters DFT ile yeniden uretilmis sinyali dondurur.
static std::vector<double> applyFrequencyThresholdFilter(
    const std::vector<double>& input_sig,
    double threshold_ratio,
    std::vector<double>& out_filtered_harmonics
) {
    if (threshold_ratio < 0.0 || threshold_ratio >= 1.0) {
        throw std::invalid_argument("Esik orani [0, 1) araliginda olmalidir!");
    }

    const size_t n = input_sig.size();
    SpectrumComplex spec = forwardDFT(input_sig);
    std::vector<double> raw_harm = extractHarmonicAmplitudes(spec);

    double peak_harm = 0.0;
    for (size_t k = 1; k < raw_harm.size(); ++k) {
        peak_harm = std::max(peak_harm, raw_harm[k]);
    }
    double cutoff = peak_harm * threshold_ratio;

    out_filtered_harmonics.assign(raw_harm.size(), 0.0);
    for (size_t k = 0; k < n; ++k) {
        size_t sym_k = (k == 0) ? 0 : (n - k);
        size_t ref_bin = (k < n / 2) ? k : (sym_k < n / 2 ? sym_k : 0);

        double bin_amp = (ref_bin < raw_harm.size()) ? raw_harm[ref_bin] : 0.0;
        bool keep = (k == 0) ? (raw_harm[0] >= cutoff) : (bin_amp >= cutoff);

        if (!keep) {
            spec.re[k] = 0.0;
            spec.im[k] = 0.0;
        } else if (ref_bin < out_filtered_harmonics.size()) {
            out_filtered_harmonics[ref_bin] = raw_harm[ref_bin];
        }
    }

    return inverseDFT(spec);
}

static double computeRMSE(const std::vector<double>& ref_sig, const std::vector<double>& est_sig) {
    double acc = 0.0;
    for (size_t i = 0; i < ref_sig.size(); ++i) {
        double d = ref_sig[i] - est_sig[i];
        acc += d * d;
    }
    return std::sqrt(acc / static_cast<double>(ref_sig.size()));
}

int main() {
    const size_t N = 512;      // 2^9
    const double fs = 512.0;   // df = 1.0 Hz/bin
    const double df = fs / static_cast<double>(N);
    const double thresh_ratio = 0.25; // Tepe harmonigin %25 altini ele

    // Gorev 5 sinyalleri
    std::vector<double> s1_clean = synthTone(N, 12.0, 50.0, 0.0, fs);
    std::vector<double> s1_noisy = addPeakRatioNoise(s1_clean, 0.22, 501);

    std::vector<double> s2_clean = synthTone(N, 5.0, 30.0, M_PI / 6.0, fs);
    std::vector<double> s2_noisy = addPeakRatioNoise(s2_clean, 0.25, 302);

    std::vector<double> sum_clean = addSignals(s1_clean, s2_clean);
    std::vector<double> sum_noisy = addSignals(s1_noisy, s2_noisy);

    std::vector<double> harm_s1_filt, harm_s2_filt, harm_sum_filt;
    std::vector<double> s1_recon = applyFrequencyThresholdFilter(s1_noisy, thresh_ratio, harm_s1_filt);
    std::vector<double> s2_recon = applyFrequencyThresholdFilter(s2_noisy, thresh_ratio, harm_s2_filt);
    std::vector<double> sum_recon = applyFrequencyThresholdFilter(sum_noisy, thresh_ratio, harm_sum_filt);

    std::cout << "========================================================================\n";
    std::cout << "Hafta 7 - Gorev 6: Harmonik Esiklemeli Frekans Filtresi Test Sonuclari\n";
    std::cout << "Esik Orani: " << thresh_ratio << " (Tepe harmonigin %" << (thresh_ratio * 100.0) << " alti sifirlanir)\n";
    std::cout << "Sinyal 1 (50 Hz, A=12) -> Gurultulu RMSE: " << computeRMSE(s1_clean, s1_noisy)
              << " | Filtreli RMSE: " << computeRMSE(s1_clean, s1_recon) << "\n";
    std::cout << "Sinyal 2 (30 Hz, A=5)  -> Gurultulu RMSE: " << computeRMSE(s2_clean, s2_noisy)
              << " | Filtreli RMSE: " << computeRMSE(s2_clean, s2_recon) << "\n";
    std::cout << "Toplam Sinyal (30+50Hz)-> Gurultulu RMSE: " << computeRMSE(sum_clean, sum_noisy)
              << " | Filtreli RMSE: " << computeRMSE(sum_clean, sum_recon) << "\n";
    std::cout << "========================================================================\n";

    std::ofstream time_csv("/content/task6_filtered_signals.csv");
    time_csv << "sample,s1_noisy,s1_recon,s2_noisy,s2_recon,sum_noisy,sum_recon,sum_clean\n";
    for (size_t i = 0; i < N; ++i) {
        time_csv << i << ","
                 << std::setprecision(8)
                 << s1_noisy[i] << "," << s1_recon[i] << ","
                 << s2_noisy[i] << "," << s2_recon[i] << ","
                 << sum_noisy[i] << "," << sum_recon[i] << "," << sum_clean[i] << "\n";
    }
    time_csv.close();

    std::ofstream harm_csv("/content/task6_filtered_harmonics.csv");
    harm_csv << "bin,freq_hz,harm_s1_filt,harm_s2_filt,harm_sum_filt\n";
    for (size_t k = 0; k < harm_sum_filt.size(); ++k) {
        harm_csv << k << "," << (static_cast<double>(k) * df) << ","
                 << std::setprecision(8)
                 << harm_s1_filt[k] << "," << harm_s2_filt[k] << "," << harm_sum_filt[k] << "\n";
    }
    harm_csv.close();

    return 0;
}
