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

struct RoiFeatures {
    std::string name;
    cv::Rect roi;
    std::vector<float> colorVec;
    std::vector<float> lbpVec;
    std::vector<float> hogVec;
    std::vector<float> extraVec;
    cv::Mat colorHistMat;
};

void l2Normalize(std::vector<float>& v) {
    double sumSq = 0.0;
    for (float x : v) sumSq += static_cast<double>(x) * x;
    double norm = std::sqrt(sumSq);
    if (norm > 1e-12) {
        for (float& x : v) x = static_cast<float>(x / norm);
    }
}

std::vector<float> extractColorHist(const cv::Mat& roiBgr, int binsPerChannel, cv::Mat& outHistMat) {
    cv::Mat hsv;
    cv::cvtColor(roiBgr, hsv, cv::COLOR_BGR2HSV);

    const int histSize[] = {binsPerChannel, binsPerChannel, binsPerChannel};
    const float hRange[] = {0.0f, 180.0f};
    const float sRange[] = {0.0f, 256.0f};
    const float vRange[] = {0.0f, 256.0f};
    const float* ranges[] = {hRange, sRange, vRange};
    const int channels[] = {0, 1, 2};

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);
    cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L1);
    outHistMat = hist.clone();

    std::vector<float> vec;
    vec.reserve(static_cast<size_t>(hist.total()));
    const float* p = hist.ptr<float>();
    for (size_t i = 0; i < hist.total(); ++i) vec.push_back(p[i]);
    return vec;
}

std::vector<float> extractLbpHist(const cv::Mat& roiGray) {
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

std::vector<float> extractHogVec(const cv::Mat& roiGray) {
    cv::Mat patch;
    cv::resize(roiGray, patch, cv::Size(128, 128));
    cv::HOGDescriptor hog(cv::Size(128, 128), cv::Size(16, 16), cv::Size(8, 8), cv::Size(8, 8), 9);
    std::vector<float> desc;
    hog.compute(patch, desc);
    l2Normalize(desc);
    return desc;
}

std::vector<float> extractExtraVec(const cv::Mat& roiGray) {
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
    double area = std::max(1.0, static_cast<double>(roiGray.rows * roiGray.cols));
    vec.push_back(static_cast<float>(kps.size() / area * 1000.0));
    vec.push_back(static_cast<float>(std::min(1.0, kps.size() / 200.0)));
    l2Normalize(vec);
    return vec;
}

double cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? (dot / denom) : 0.0;
}

double euclideanDistance(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - b[i];
        s += d * d;
    }
    return std::sqrt(s);
}

double manhattanDistance(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += std::abs(static_cast<double>(a[i]) - b[i]);
    return s;
}

double bhattacharyyaDistance(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = std::min(a.size(), b.size());
    double bc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        bc += std::sqrt(std::max(0.0, static_cast<double>(a[i])) *
                        std::max(0.0, static_cast<double>(b[i])));
    }
    bc = std::clamp(bc, 0.0, 1.0);
    return std::sqrt(std::max(0.0, 1.0 - bc));
}

RoiFeatures extractAll(const std::string& name, const cv::Mat& bgr, cv::Rect roi) {
    roi &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    cv::Mat crop = bgr(roi).clone();
    cv::Mat gray;
    cv::cvtColor(crop, gray, cv::COLOR_BGR2GRAY);

    RoiFeatures f;
    f.name = name;
    f.roi = roi;
    f.colorVec = extractColorHist(crop, 8, f.colorHistMat);
    f.lbpVec   = extractLbpHist(gray);
    f.hogVec   = extractHogVec(gray);
    f.extraVec = extractExtraVec(gray);
    return f;
}

cv::Mat renderSimilarityChart(const std::vector<std::string>& pairs,
                              const std::vector<double>& cosColor,
                              const std::vector<double>& cosLbp,
                              const std::vector<double>& cosHog,
                              const std::vector<double>& cosExtra) {
    const int W = 920, H = 420, padL = 70, padR = 30, padT = 70, padB = 75;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    cv::putText(img, "Gorev 3 - ROI Vektor Kosinus Benzerligi (0.0 - 1.0)",
                cv::Point(padL, 38), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);

    int plotW = W - padL - padR;
    int plotH = H - padT - padB;
    cv::rectangle(img, cv::Rect(padL, padT, plotW, plotH), cv::Scalar(65, 70, 80), 1);

    const std::array<cv::Scalar, 4> colors = {
        cv::Scalar(0, 210, 255),
        cv::Scalar(0, 230, 130),
        cv::Scalar(255, 150, 50),
        cv::Scalar(190, 110, 255)
    };
    const std::array<std::string, 4> names = {"Renk", "LBP", "HOG", "Ek"};

    size_t nPairs = pairs.size();
    double groupW = static_cast<double>(plotW) / std::max<size_t>(1, nPairs);
    double barW = groupW * 0.16;

    for (size_t i = 0; i < nPairs; ++i) {
        std::array<double, 4> vals = {cosColor[i], cosLbp[i], cosHog[i], cosExtra[i]};
        double gx = padL + i * groupW + groupW * 0.14;
        for (int k = 0; k < 4; ++k) {
            double v = std::clamp(vals[k], 0.0, 1.0);
            int bh = static_cast<int>(v * (plotH - 15));
            int x0 = static_cast<int>(gx + k * (barW + 6));
            int y0 = padT + plotH - bh;
            cv::rectangle(img, cv::Rect(x0, y0, static_cast<int>(barW), bh), colors[k], -1);

            std::ostringstream s;
            s << std::fixed << std::setprecision(2) << v;
            cv::putText(img, s.str(), cv::Point(x0 - 2, std::max(padT + 14, y0 - 6)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.38, cv::Scalar(230, 235, 240), 1);
        }
        cv::putText(img, pairs[i], cv::Point(padL + static_cast<int>(i * groupW + groupW * 0.18), H - 34),
                    cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(225, 230, 235), 1);
    }

    for (int k = 0; k < 4; ++k) {
        int lx = padL + k * 120;
        cv::rectangle(img, cv::Rect(lx, H - 18, 16, 12), colors[k], -1);
        cv::putText(img, names[k], cv::Point(lx + 22, H - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(210, 215, 220), 1);
    }
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string imgPath = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w13_g3_clean";

    cv::Mat bgr = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << imgPath << "\n";
        return 1;
    }

    const int w = bgr.cols;
    const int h = bgr.rows;
    const int rw = std::max(64, static_cast<int>(w * 0.24));
    const int rh = std::max(64, static_cast<int>(h * 0.34));

    RoiFeatures fA = extractAll("ROI_A", bgr, cv::Rect(static_cast<int>(w * 0.04), static_cast<int>(h * 0.28), rw, rh));
    RoiFeatures fB = extractAll("ROI_B", bgr, cv::Rect(static_cast<int>(w * 0.72), static_cast<int>(h * 0.20), rw, rh));
    RoiFeatures fC = extractAll("ROI_C", bgr, cv::Rect(static_cast<int>(w * 0.38), static_cast<int>(h * 0.32), rw, rh));

    struct PairItem { std::string title; const RoiFeatures* a; const RoiFeatures* b; };
    std::vector<PairItem> items = {
        {"ROI_A vs ROI_B", &fA, &fB},
        {"ROI_A vs ROI_C", &fA, &fC},
        {"ROI_A vs ROI_A", &fA, &fA}
    };

    std::vector<std::string> labels;
    std::vector<double> cCol, cLbp, cHog, cExt;

    std::ofstream rep(outDir + "/gorev3_rapor.txt");
    rep << "Hafta 13 - Gorev 3 Yakinlik Olcutleri Raporu (C++ OpenCV)\n"
        << "Orijinal gorsel: " << imgPath << " (" << w << "x" << h << ")\n\n";

    for (const auto& it : items) {
        double cc = cosineSimilarity(it.a->colorVec, it.b->colorVec);
        double cl = cosineSimilarity(it.a->lbpVec,   it.b->lbpVec);
        double ch = cosineSimilarity(it.a->hogVec,   it.b->hogVec);
        double ce = cosineSimilarity(it.a->extraVec, it.b->extraVec);

        double bhColor = bhattacharyyaDistance(it.a->colorVec, it.b->colorVec);
        double l1Lbp   = manhattanDistance(it.a->lbpVec, it.b->lbpVec);
        double l2Hog   = euclideanDistance(it.a->hogVec, it.b->hogVec);
        double chiSq   = cv::compareHist(it.a->colorHistMat, it.b->colorHistMat, cv::HISTCMP_CHISQR);

        labels.push_back(it.title);
        cCol.push_back(cc); cLbp.push_back(cl); cHog.push_back(ch); cExt.push_back(ce);

        rep << "[" << it.title << "]\n"
            << std::fixed << std::setprecision(4)
            << "  Kosinus -> Renk: " << cc << " | LBP: " << cl << " | HOG: " << ch << " | Ek: " << ce << "\n"
            << "  Mesafe  -> Renk Bhattacharyya: " << bhColor << " | ChiSq: " << chiSq
            << " | LBP L1: " << l1Lbp << " | HOG L2: " << l2Hog << "\n\n";
    }
    rep.close();

    cv::Mat vis = bgr.clone();
    auto drawRoi = [&](const RoiFeatures& f, cv::Scalar c) {
        cv::rectangle(vis, f.roi, c, 3);
        cv::putText(vis, f.name, cv::Point(f.roi.x, std::max(24, f.roi.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, c, 2);
    };
    drawRoi(fA, cv::Scalar(255, 180, 0));
    drawRoi(fB, cv::Scalar(0, 140, 255));
    drawRoi(fC, cv::Scalar(0, 255, 120));

    cv::imwrite(outDir + "/gorev3_roi_bolgeleri.png", vis);
    cv::imwrite(outDir + "/gorev3_benzerlik_karsilastirma.png",
                renderSimilarityChart(labels, cCol, cLbp, cHog, cExt));

    std::cout << "[Gorev 3] ROI_A vs ROI_B Kosinus -> Renk=" << std::fixed << std::setprecision(3)
              << cCol[0] << ", LBP=" << cLbp[0] << ", HOG=" << cHog[0] << "\n";
    return 0;
}
