#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc, char** argv) {
    const int n = (argc >= 3) ? std::max(3, std::atoi(argv[2]) | 1) : 5;
    const int half = n / 2;
    const char* path = (argc >= 2) ? argv[1] : "/content/girdi.jpg";

    cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << path << "\n";
        return 1;
    }

    cv::Mat padded;
    cv::copyMakeBorder(gray, padded, half, half, half, half, cv::BORDER_REFLECT_101);

    cv::Mat scaledOut(gray.size(), CV_8U, cv::Scalar(0));

    for (int y = 0; y < gray.rows; ++y) {
        uchar* sRow = scaledOut.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            std::array<int, 8> hist{};
            for (int dy = 0; dy < n; ++dy) {
                const uchar* p = padded.ptr<uchar>(y + dy) + x;
                for (int dx = 0; dx < n; ++dx) {
                    int bin = std::min(7, static_cast<int>(p[dx]) / 32);
                    ++hist[bin];
                }
            }
            int bestBin = 0;
            for (int b = 1; b < 8; ++b) {
                if (hist[b] > hist[bestBin]) bestBin = b;
            }
            sRow[x] = static_cast<uchar>(bestBin * 32);
        }
    }

    cv::imwrite("/content/w11_gorev1_out/girdi_gri.png", gray);
    cv::imwrite("/content/w11_gorev1_out/gorev1_hist8_x32.png", scaledOut);

    cv::Mat colored;
    cv::applyColorMap(scaledOut, colored, cv::COLORMAP_TURBO);
    cv::imwrite("/content/w11_gorev1_out/gorev1_hist8_renkli.png", colored);

    cv::Mat gBGR, sBGR, grid;
    cv::cvtColor(gray, gBGR, cv::COLOR_GRAY2BGR);
    cv::cvtColor(scaledOut, sBGR, cv::COLOR_GRAY2BGR);
    cv::hconcat(gBGR, sBGR, grid);
    cv::imwrite("/content/w11_gorev1_out/gorev1_karsilastirma.png", grid);

    std::cout << "[Gorev 1] Tamam (n=" << n << ", boyut=" << gray.cols << "x" << gray.rows << ")\n";
    return 0;
}
