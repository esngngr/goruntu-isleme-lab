#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <string>
#include <vector>

namespace {

void l2Normalize(std::vector<float>& v) {
    double sumSq = 0.0;
    for (float x : v) sumSq += static_cast<double>(x) * x;
    double norm = std::sqrt(sumSq);
    if (norm > 1e-12) {
        for (float& x : v) x = static_cast<float>(x / norm);
    }
}

std::vector<float> extractLbpHistVector(const cv::Mat& roiGray) {
    cv::Mat padded;
    cv::copyMakeBorder(roiGray, padded, 1, 1, 1, 1, cv::BORDER_REFLECT_101);

    static constexpr std::array<std::pair<int, int>, 8> offsets = {{
        {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
        {1, 1},   {1, 0},  {1, -1}, {0, -1}
    }};

    std::array<double, 256> counts{};
    for (int y = 0; y < roiGray.rows; ++y) {
        for (int x = 0; x < roiGray.cols; ++x) {
            uchar c = padded.at<uchar>(y + 1, x + 1);
            uchar code = 0;
            for (int i = 0; i < 8; ++i) {
                uchar nb = padded.at<uchar>(y + 1 + offsets[i].first,
                                           x + 1 + offsets[i].second);
                if (nb >= c) code |= static_cast<uchar>(1U << i);
            }
            counts[code] += 1.0;
        }
    }

    double total = std::max(1.0, static_cast<double>(roiGray.rows * roiGray.cols));
    std::vector<float> vec(256, 0.0f);
    for (int i = 0; i < 256; ++i) vec[i] = static_cast<float>(counts[i] / total);
    return vec;
}

std::vector<float> extractHogVector(const cv::Mat& roiGray) {
    cv::Mat patch;
    cv::resize(roiGray, patch, cv::Size(128, 128));
    cv::HOGDescriptor hog(
        cv::Size(128, 128),
        cv::Size(16, 16),
        cv::Size(8, 8),
        cv::Size(8, 8),
        9
    );
    std::vector<float> desc;
    hog.compute(patch, desc);
    l2Normalize(desc);
    return desc;
}

std::vector<float> extractExtraVector(const cv::Mat& roiGray, int& outOrbCount) {
    cv::Moments m = cv::moments(roiGray, false);
    double hu[7];
    cv::HuMoments(m, hu);

    std::vector<float> vec;
    vec.reserve(11);
    for (int i = 0; i < 7; ++i) {
        double sgn = (hu[i] >= 0.0) ? 1.0 : -1.0;
        double mag = std::log10(std::abs(hu[i]) + 1e-12);
        vec.push_back(static_cast<float>(sgn * mag));
    }

    cv::Scalar meanVal, stdVal;
    cv::meanStdDev(roiGray, meanVal, stdVal);
    vec.push_back(static_cast<float>(meanVal[0] / 255.0));
    vec.push_back(static_cast<float>(stdVal[0] / 255.0));

    auto orb = cv::ORB::create(200);
    std::vector<cv::KeyPoint> kps;
    orb->detect(roiGray, kps);
    outOrbCount = static_cast<int>(kps.size());

    double area = std::max(1.0, static_cast<double>(roiGray.rows * roiGray.cols));
    vec.push_back(static_cast<float>(kps.size() / area * 1000.0));
    vec.push_back(static_cast<float>(std::min(1.0, kps.size() / 200.0)));
    return vec;
}

cv::Mat renderVectorPng(const std::string& title,
                         const std::vector<float>& vec,
                         const std::vector<std::string>& labels = {}) {
    const int W = 900, H = 340, padL = 65, padR = 25, padT = 65, padB = 55;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    cv::putText(img, title + " (dim=" + std::to_string(vec.size()) + ")",
                cv::Point(padL, 36), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);

    int plotW = W - padL - padR;
    int plotH = H - padT - padB;
    cv::rectangle(img, cv::Rect(padL, padT, plotW, plotH), cv::Scalar(60, 65, 75), 1);

    if (vec.empty()) return img;

    float minV = *std::min_element(vec.begin(), vec.end());
    float maxV = *std::max_element(vec.begin(), vec.end());
    float span = std::max(1e-9f, maxV - minV);

    if (vec.size() <= 32) {
        // Kucuk vektorlerde (Ek oznitelik) etiketli cubuk grafigi
        double slotW = static_cast<double>(plotW) / vec.size();
        double barW = std::max(6.0, slotW * 0.65);
        for (size_t i = 0; i < vec.size(); ++i) {
            float normV = (vec[i] - minV) / span;
            int bh = std::max(2, static_cast<int>(normV * (plotH - 12)));
            int x0 = padL + static_cast<int>(i * slotW + (slotW - barW) * 0.5);
            int y0 = padT + plotH - bh;
            cv::rectangle(img, cv::Rect(x0, y0, static_cast<int>(barW), bh),
                          cv::Scalar(0, 210, 170), -1);
            std::string lbl = (i < labels.size()) ? labels[i] : std::to_string(i);
            cv::putText(img, lbl, cv::Point(x0 - 6, H - 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(210, 215, 220), 1);
        }
    } else {
        // Buyuk vektorlerde (LBP / HOG) isi seridi + profil cizgisi
        int stripH = static_cast<int>(plotH * 0.35);
        cv::Mat normMat(1, static_cast<int>(vec.size()), CV_8U);
        for (size_t i = 0; i < vec.size(); ++i) {
            float normV = (vec[i] - minV) / span;
            normMat.at<uchar>(0, static_cast<int>(i)) =
                static_cast<uchar>(std::clamp(normV * 255.0f, 0.0f, 255.0f));
        }
        cv::Mat stripColor, stripResized;
        cv::applyColorMap(normMat, stripColor, cv::COLORMAP_TURBO);
        cv::resize(stripColor, stripResized, cv::Size(plotW, stripH), 0, 0, cv::INTER_NEAREST);
        stripResized.copyTo(img(cv::Rect(padL, padT, plotW, stripH)));

        int lineTop = padT + stripH + 22;
        int lineH = std::max(20, padT + plotH - lineTop - 8);
        std::vector<cv::Point> pts;
        pts.reserve(vec.size());
        for (size_t i = 0; i < vec.size(); ++i) {
            float normV = (vec[i] - minV) / span;
            int px = padL + static_cast<int>((static_cast<double>(i) / std::max<size_t>(1, vec.size() - 1)) * (plotW - 1));
            int py = lineTop + lineH - static_cast<int>(normV * lineH);
            pts.emplace_back(px, py);
        }
        cv::polylines(img, pts, false, cv::Scalar(90, 235, 255), 2);
    }

    std::ostringstream info;
    info << std::fixed << std::setprecision(4) << "min=" << minV << "  max=" << maxV;
    cv::putText(img, info.str(), cv::Point(padL, H - 6),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(180, 190, 200), 1);
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string imgPath = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w13_g2_clean";

    cv::Mat bgr = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << imgPath << "\n";
        return 1;
    }

    const int w = bgr.cols;
    const int h = bgr.rows;
    const int rw = std::max(64, static_cast<int>(w * 0.24));
    const int rh = std::max(64, static_cast<int>(h * 0.34));
    cv::Rect roiA(static_cast<int>(w * 0.04), static_cast<int>(h * 0.28), rw, rh);
    roiA &= cv::Rect(0, 0, w, h);

    cv::Mat roiGray;
    cv::cvtColor(bgr(roiA), roiGray, cv::COLOR_BGR2GRAY);

    int orbCount = 0;
    std::vector<float> lbpVec   = extractLbpHistVector(roiGray);
    std::vector<float> hogVec   = extractHogVector(roiGray);
    std::vector<float> extraVec = extractExtraVector(roiGray, orbCount);

    std::vector<std::string> extraLabels = {
        "hu0", "hu1", "hu2", "hu3", "hu4", "hu5", "hu6",
        "mean", "std", "orb/k", "orb_r"
    };

    cv::imwrite(outDir + "/gorev2_lbp_vektor.png",
                renderVectorPng("Gorev 2 - LBP Vektoru", lbpVec));
    cv::imwrite(outDir + "/gorev2_hog_vektor.png",
                renderVectorPng("Gorev 2 - HOG Vektoru", hogVec));
    cv::imwrite(outDir + "/gorev2_ek_vektor.png",
                renderVectorPng("Gorev 2 - Ek Oznitelik Vektoru", extraVec, extraLabels));

    std::ofstream rep(outDir + "/gorev2_rapor.txt");
    rep << "Hafta 13 - Gorev 2 Raporu (C++ OpenCV)\n"
        << "Orijinal gorsel : " << imgPath << " (" << w << "x" << h << ")\n"
        << "ROI_A           : x=" << roiA.x << ", y=" << roiA.y << ", w=" << roiA.width << ", h=" << roiA.height << "\n"
        << "LBP vektor boyutu: " << lbpVec.size() << "\n"
        << "HOG vektor boyutu: " << hogVec.size() << "\n"
        << "Ek vektor boyutu : " << extraVec.size() << " (7 log-Hu + mean/std + ORB yogunlugu)\n"
        << "ORB anahtar nokta: " << orbCount << "\n";
    rep.close();

    std::cout << "[Gorev 2] LBP=" << lbpVec.size()
              << " | HOG=" << hogVec.size()
              << " | Ek=" << extraVec.size()
              << " | ORB=" << orbCount << "\n";
    return 0;
}
