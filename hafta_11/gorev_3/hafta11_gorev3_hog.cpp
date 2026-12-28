#include <algorithm>
#include <cmath>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <vector>

namespace {

cv::Mat renderHogGlyphs(const cv::Mat& gray, int cellSize = 16, int numBins = 9) {
    // 64'un kati boyuta kirp/olcekle (HOGDescriptor uyumu icin)
    int w = std::max(64, (gray.cols / cellSize) * cellSize);
    int h = std::max(64, (gray.rows / cellSize) * cellSize);
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(w, h));

    cv::Mat gx, gy, mag, angle;
    resized.convertTo(resized, CV_32F, 1.0 / 255.0);
    cv::Sobel(resized, gx, CV_32F, 1, 0, 1);
    cv::Sobel(resized, gy, CV_32F, 0, 1, 1);
    cv::cartToPolar(gx, gy, mag, angle, true);  // derece [0, 360)

    const int cellsY = h / cellSize;
    const int cellsX = w / cellSize;
    std::vector<std::vector<float>> cellHist(
        static_cast<size_t>(cellsY) * cellsX,
        std::vector<float>(numBins, 0.0f));

    const float binWidth = 180.0f / static_cast<float>(numBins);
    for (int y = 0; y < h; ++y) {
        const float* mRow = mag.ptr<float>(y);
        const float* aRow = angle.ptr<float>(y);
        int cy = std::min(cellsY - 1, y / cellSize);
        for (int x = 0; x < w; ++x) {
            int cx = std::min(cellsX - 1, x / cellSize);
            float deg = std::fmod(aRow[x], 180.0f);
            if (deg < 0.0f) deg += 180.0f;
            int bin = std::min(numBins - 1, static_cast<int>(deg / binWidth));
            cellHist[static_cast<size_t>(cy) * cellsX + cx][bin] += mRow[x];
        }
    }

    // Hucre histogramlarini normalize et ve yon cizgileri ciz
    cv::Mat canvas(h, w, CV_8UC3, cv::Scalar(18, 18, 22));
    const float radius = cellSize * 0.44f;

    for (int cy = 0; cy < cellsY; ++cy) {
        for (int cx = 0; cx < cellsX; ++cx) {
            const auto& hb = cellHist[static_cast<size_t>(cy) * cellsX + cx];
            float maxB = *std::max_element(hb.begin(), hb.end());
            if (maxB < 1e-5f) continue;

            float centerX = (cx + 0.5f) * cellSize;
            float centerY = (cy + 0.5f) * cellSize;

            for (int b = 0; b < numBins; ++b) {
                float strength = hb[b] / maxB;
                if (strength < 0.15f) continue;

                // Gradyana dik kenar yonunu goster
                float rad = ((b * binWidth + 90.0f) * static_cast<float>(CV_PI)) / 180.0f;
                float dx = std::cos(rad) * radius * strength;
                float dy = std::sin(rad) * radius * strength;

                cv::Point p1(cvRound(centerX - dx), cvRound(centerY - dy));
                cv::Point p2(cvRound(centerX + dx), cvRound(centerY + dy));
                int intensity = std::clamp(cvRound(strength * 255.0f), 60, 255);
                cv::line(canvas, p1, p2, cv::Scalar(intensity, 220, 80), 1, cv::LINE_AA);
            }
        }
    }
    return canvas;
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << path << "\n";
        return 1;
    }

    // OpenCV HOGDescriptor ile oznitelik vektoru boyutunu dogrula
    cv::Mat hogInput;
    cv::resize(gray, hogInput, cv::Size(128, 128));
    cv::HOGDescriptor hog(
        cv::Size(128, 128),  // winSize
        cv::Size(16, 16),    // blockSize
        cv::Size(8, 8),      // blockStride
        cv::Size(8, 8),      // cellSize
        9                    // nbins
    );
    std::vector<float> descriptors;
    hog.compute(hogInput, descriptors);

    cv::Mat hogViz = renderHogGlyphs(gray, 16, 9);

    cv::Mat grayBGR, overlay, grid;
    cv::cvtColor(gray, grayBGR, cv::COLOR_GRAY2BGR);
    cv::resize(grayBGR, grayBGR, hogViz.size());
    cv::addWeighted(grayBGR, 0.35, hogViz, 0.85, 0.0, overlay);

    cv::hconcat(std::vector<cv::Mat>{grayBGR, hogViz, overlay}, grid);

    cv::imwrite("/content/w11_gorev3_out/gorev3_hog_gorsel.png", hogViz);
    cv::imwrite("/content/w11_gorev3_out/gorev3_hog_bindirme.png", overlay);
    cv::imwrite("/content/w11_gorev3_out/gorev3_karsilastirma.png", grid);

    std::cout << "[Gorev 3] HOG tamam (boyut=" << gray.cols << "x" << gray.rows
              << ", 128x128 descriptor uzunlugu=" << descriptors.size() << ")\n";
    return 0;
}
