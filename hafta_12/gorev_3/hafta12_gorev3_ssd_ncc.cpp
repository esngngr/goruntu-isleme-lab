#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(const Clock::time_point& t0, const Clock::time_point& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Kendi SSD fonksiyonumuz (TM_SQDIFF karsiligi, CV_32F)
cv::Mat my_ssd(const cv::Mat& imgGray, const cv::Mat& tmplGray) {
    cv::Mat imgF, tmplF;
    imgGray.convertTo(imgF, CV_32F);
    tmplGray.convertTo(tmplF, CV_32F);

    const int th = tmplF.rows;
    const int tw = tmplF.cols;
    const int outH = imgF.rows - th + 1;
    const int outW = imgF.cols - tw + 1;

    cv::Mat out(outH, outW, CV_32F, 0.0f);
    for (int y = 0; y < outH; ++y) {
        float* outRow = out.ptr<float>(y);
        for (int x = 0; x < outW; ++x) {
            double sumSq = 0.0;
            for (int ty = 0; ty < th; ++ty) {
                const float* iPtr = imgF.ptr<float>(y + ty) + x;
                const float* tPtr = tmplF.ptr<float>(ty);
                for (int tx = 0; tx < tw; ++tx) {
                    double d = static_cast<double>(iPtr[tx]) - static_cast<double>(tPtr[tx]);
                    sumSq += d * d;
                }
            }
            outRow[x] = static_cast<float>(sumSq);
        }
    }
    return out;
}

// Kendi NCC (sifir ortalamali normalize korelasyon, TM_CCOEFF_NORMED karsiligi, CV_32F)
cv::Mat my_ncc(const cv::Mat& imgGray, const cv::Mat& tmplGray) {
    cv::Mat imgF, tmplF;
    imgGray.convertTo(imgF, CV_32F);
    tmplGray.convertTo(tmplF, CV_32F);

    const int th = tmplF.rows;
    const int tw = tmplF.cols;
    const int n = th * tw;
    const int outH = imgF.rows - th + 1;
    const int outW = imgF.cols - tw + 1;

    cv::Scalar tMean, tStd;
    cv::meanStdDev(tmplF, tMean, tStd);
    const double tm = tMean[0];

    double tNormSq = 0.0;
    for (int ty = 0; ty < th; ++ty) {
        const float* tPtr = tmplF.ptr<float>(ty);
        for (int tx = 0; tx < tw; ++tx) {
            double d = static_cast<double>(tPtr[tx]) - tm;
            tNormSq += d * d;
        }
    }
    const double tNorm = std::sqrt(tNormSq) + 1e-12;

    cv::Mat out(outH, outW, CV_32F, 0.0f);
    for (int y = 0; y < outH; ++y) {
        float* outRow = out.ptr<float>(y);
        for (int x = 0; x < outW; ++x) {
            double sumI = 0.0;
            for (int ty = 0; ty < th; ++ty) {
                const float* iPtr = imgF.ptr<float>(y + ty) + x;
                for (int tx = 0; tx < tw; ++tx) {
                    sumI += static_cast<double>(iPtr[tx]);
                }
            }
            const double im = sumI / static_cast<double>(n);

            double num = 0.0;
            double iNormSq = 0.0;
            for (int ty = 0; ty < th; ++ty) {
                const float* iPtr = imgF.ptr<float>(y + ty) + x;
                const float* tPtr = tmplF.ptr<float>(ty);
                for (int tx = 0; tx < tw; ++tx) {
                    double di = static_cast<double>(iPtr[tx]) - im;
                    double dt = static_cast<double>(tPtr[tx]) - tm;
                    num += di * dt;
                    iNormSq += di * di;
                }
            }
            double denom = std::sqrt(iNormSq) * tNorm;
            outRow[x] = (denom > 1e-9) ? static_cast<float>(num / denom) : 0.0f;
        }
    }
    return out;
}

void calcDiff(const cv::Mat& a, const cv::Mat& b, double& mae, double& maxDiff) {
    cv::Mat diff;
    cv::absdiff(a, b, diff);
    cv::Scalar m = cv::mean(diff);
    mae = m[0];
    cv::minMaxLoc(diff, nullptr, &maxDiff, nullptr, nullptr);
}

cv::Mat toHeatPanel(const cv::Mat& map, const std::string& label, cv::Point loc, int tw, int th, double val) {
    cv::Mat norm, heat;
    cv::normalize(map, norm, 0.0, 255.0, cv::NORM_MINMAX, CV_8U);
    cv::applyColorMap(norm, heat, cv::COLORMAP_JET);
    cv::resize(heat, heat, cv::Size(320, 240));

    double sx = 320.0 / std::max(1, map.cols);
    double sy = 240.0 / std::max(1, map.rows);
    cv::Rect box(cvRound(loc.x * sx), cvRound(loc.y * sy),
                 std::max(4, cvRound(tw * sx)), std::max(4, cvRound(th * sy)));
    cv::rectangle(heat, box, cv::Scalar(255, 255, 255), 2);

    cv::rectangle(heat, cv::Rect(0, 0, 320, 30), cv::Scalar(20, 20, 24), -1);
    std::ostringstream oss;
    oss << label << " (" << std::fixed << std::setprecision(3) << val << ")";
    cv::putText(heat, oss.str(), cv::Point(8, 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(255, 255, 255), 1);
    return heat;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataDir = (argc >= 2) ? argv[1] : "/content/tm_data";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w12_gorev3_out";

    cv::Mat img  = cv::imread(dataDir + "/fikstur_B.png", cv::IMREAD_GRAYSCALE);
    cv::Mat tmpl = cv::imread(dataDir + "/sablon_parca.png", cv::IMREAD_GRAYSCALE);
    if (img.empty() || tmpl.empty()) {
        std::cerr << "[HATA] fikstur_B.png veya sablon_parca.png okunamadi.\n";
        return 1;
    }

    auto t0 = Clock::now();
    cv::Mat ssdCustom = my_ssd(img, tmpl);
    auto t1 = Clock::now();
    double msSsdCustom = elapsedMs(t0, t1);

    t0 = Clock::now();
    cv::Mat ssdCv;
    cv::matchTemplate(img, tmpl, ssdCv, cv::TM_SQDIFF);
    t1 = Clock::now();
    double msSsdCv = elapsedMs(t0, t1);

    t0 = Clock::now();
    cv::Mat nccCustom = my_ncc(img, tmpl);
    t1 = Clock::now();
    double msNccCustom = elapsedMs(t0, t1);

    t0 = Clock::now();
    cv::Mat nccCv;
    cv::matchTemplate(img, tmpl, nccCv, cv::TM_CCOEFF_NORMED);
    t1 = Clock::now();
    double msNccCv = elapsedMs(t0, t1);

    double ssdMae = 0.0, ssdMax = 0.0, nccMae = 0.0, nccMax = 0.0;
    calcDiff(ssdCustom, ssdCv, ssdMae, ssdMax);
    calcDiff(nccCustom, nccCv, nccMae, nccMax);

    double minV, maxV;
    cv::Point minL, maxL;

    cv::minMaxLoc(ssdCustom, &minV, &maxV, &minL, &maxL);
    auto pSsdCustom = toHeatPanel(ssdCustom, "my_ssd", minL, tmpl.cols, tmpl.rows, minV);

    cv::minMaxLoc(ssdCv, &minV, &maxV, &minL, &maxL);
    auto pSsdCv = toHeatPanel(ssdCv, "TM_SQDIFF", minL, tmpl.cols, tmpl.rows, minV);

    cv::minMaxLoc(nccCustom, &minV, &maxV, &minL, &maxL);
    auto pNccCustom = toHeatPanel(nccCustom, "my_ncc", maxL, tmpl.cols, tmpl.rows, maxV);

    cv::minMaxLoc(nccCv, &minV, &maxV, &minL, &maxL);
    auto pNccCv = toHeatPanel(nccCv, "TM_CCOEFF_N", maxL, tmpl.cols, tmpl.rows, maxV);

    cv::Mat topRow, botRow, grid;
    cv::hconcat(pSsdCustom, pSsdCv, topRow);
    cv::hconcat(pNccCustom, pNccCv, botRow);
    cv::vconcat(topRow, botRow, grid);

    cv::imwrite(outDir + "/gorev3_ssd_ncc_karsilastirma.png", grid);

    std::ofstream rep(outDir + "/gorev3_rapor.txt");
    rep << "Girdi: fikstur_B.png (" << img.cols << "x" << img.rows << ") | Sablon: sablon_parca.png (" << tmpl.cols << "x" << tmpl.rows << ")\n";
    rep << std::fixed << std::setprecision(4);
    rep << "my_ssd sure: " << msSsdCustom << " ms | cv::TM_SQDIFF sure: " << msSsdCv << " ms | MAE=" << ssdMae << " MaxDiff=" << ssdMax << "\n";
    rep << "my_ncc sure: " << msNccCustom << " ms | cv::TM_CCOEFF_NORMED sure: " << msNccCv << " ms | MAE=" << nccMae << " MaxDiff=" << nccMax << "\n";
    rep << "Yorum: Egimli isikta my_ncc (ortalama cikarma + norm) parlaklik kaymalarina my_ssd'den daha dayaniklidir.\n";
    rep.close();

    std::cout << std::fixed << std::setprecision(3)
              << "[SSD] my_ssd=" << msSsdCustom << "ms, OpenCV=" << msSsdCv << "ms, MAE=" << ssdMae << ", Max=" << ssdMax << "\n"
              << "[NCC] my_ncc=" << msNccCustom << "ms, OpenCV=" << msNccCv << "ms, MAE=" << nccMae << ", Max=" << nccMax << "\n";
    return 0;
}
