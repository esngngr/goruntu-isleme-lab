#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Sample {
    std::string path;
    int label;
    std::string className;
};

struct MatrixBundle {
    cv::Mat color;     // N x 512 (CV_32F)
    cv::Mat lbp;       // N x 256 (CV_32F)
    cv::Mat hog;       // N x D_hog (CV_32F)
    cv::Mat combined;  // N x (512 + 256 + D_hog) (CV_32F)
    cv::Mat labels;    // N x 1 (CV_32S)
};

void l2NormalizeRow(cv::Mat& row) {
    double norm = cv::norm(row, cv::NORM_L2);
    if (norm > 1e-12) {
        row /= static_cast<float>(norm);
    }
}

cv::Mat extractColorHist1xN(const cv::Mat& bgr128) {
    cv::Mat hsv;
    cv::cvtColor(bgr128, hsv, cv::COLOR_BGR2HSV);

    const int histSize[] = {8, 8, 8};
    const float hRange[] = {0.0f, 180.0f};
    const float sRange[] = {0.0f, 256.0f};
    const float vRange[] = {0.0f, 256.0f};
    const float* ranges[] = {hRange, sRange, vRange};
    const int channels[] = {0, 1, 2};

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist, 3, histSize, ranges, true, false);
    cv::normalize(hist, hist, 1.0, 0.0, cv::NORM_L1);

    cv::Mat row = hist.reshape(1, 1).clone();
    row.convertTo(row, CV_32F);
    l2NormalizeRow(row);
    return row;
}

cv::Mat extractLbpHist1xN(const cv::Mat& gray128) {
    cv::Mat padded;
    cv::copyMakeBorder(gray128, padded, 1, 1, 1, 1, cv::BORDER_REFLECT_101);

    static constexpr std::array<std::pair<int, int>, 8> offsets = {{
        {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
        {1, 1},   {1, 0},  {1, -1}, {0, -1}
    }};

    std::array<double, 256> counts{};
    for (int y = 0; y < gray128.rows; ++y) {
        const uchar* pRow = padded.ptr<uchar>(y + 1);
        for (int x = 0; x < gray128.cols; ++x) {
            uchar c = pRow[x + 1];
            uchar code = 0;
            for (int i = 0; i < 8; ++i) {
                uchar nb = padded.at<uchar>(y + 1 + offsets[i].first,
                                           x + 1 + offsets[i].second);
                if (nb >= c) code |= static_cast<uchar>(1U << i);
            }
            counts[code] += 1.0;
        }
    }

    double total = std::max(1.0, static_cast<double>(gray128.rows * gray128.cols));
    cv::Mat row(1, 256, CV_32F);
    for (int i = 0; i < 256; ++i) {
        row.at<float>(0, i) = static_cast<float>(counts[i] / total);
    }
    l2NormalizeRow(row);
    return row;
}

cv::Mat extractHog1xN(const cv::Mat& gray128) {
    static cv::HOGDescriptor hog(
        cv::Size(128, 128),
        cv::Size(16, 16),
        cv::Size(8, 8),
        cv::Size(8, 8),
        9
    );
    std::vector<float> desc;
    hog.compute(gray128, desc);
    cv::Mat row(1, static_cast<int>(desc.size()), CV_32F, desc.data());
    row = row.clone();
    l2NormalizeRow(row);
    return row;
}

MatrixBundle buildMatrixBundle(const std::vector<Sample>& samples) {
    std::vector<cv::Mat> colorRows, lbpRows, hogRows, combRows;
    std::vector<int> lbls;

    for (const auto& s : samples) {
        cv::Mat bgr = cv::imread(s.path, cv::IMREAD_COLOR);
        if (bgr.empty()) continue;

        cv::Mat bgr128, gray128;
        cv::resize(bgr, bgr128, cv::Size(128, 128), 0, 0, cv::INTER_AREA);
        cv::cvtColor(bgr128, gray128, cv::COLOR_BGR2GRAY);

        cv::Mat cRow = extractColorHist1xN(bgr128);
        cv::Mat lRow = extractLbpHist1xN(gray128);
        cv::Mat hRow = extractHog1xN(gray128);

        cv::Mat cat;
        cv::hconcat(std::vector<cv::Mat>{cRow, lRow, hRow}, cat);

        colorRows.push_back(cRow);
        lbpRows.push_back(lRow);
        hogRows.push_back(hRow);
        combRows.push_back(cat);
        lbls.push_back(s.label);
    }

    MatrixBundle mb;
    cv::vconcat(colorRows, mb.color);
    cv::vconcat(lbpRows, mb.lbp);
    cv::vconcat(hogRows, mb.hog);
    cv::vconcat(combRows, mb.combined);

    mb.labels = cv::Mat(static_cast<int>(lbls.size()), 1, CV_32S);
    for (size_t i = 0; i < lbls.size(); ++i) {
        mb.labels.at<int>(static_cast<int>(i), 0) = lbls[i];
    }
    return mb;
}

void saveBundleXml(const std::string& path, const MatrixBundle& mb) {
    cv::FileStorage fsOut(path, cv::FileStorage::WRITE);
    fsOut << "color_features" << mb.color;
    fsOut << "lbp_features" << mb.lbp;
    fsOut << "hog_features" << mb.hog;
    fsOut << "combined_features" << mb.combined;
    fsOut << "labels" << mb.labels;
    fsOut.release();
}

cv::Mat renderMatrixSummaryPng(const MatrixBundle& trainMb, const MatrixBundle& testMb) {
    const int W = 920, H = 430, padL = 55, padR = 35, padT = 82, padB = 55;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    cv::putText(img, "Hafta 14 - Gorev 2: 128x128 Birlesik Oznitelik Matrisi (CV_32F)",
                cv::Point(padL, 38), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Egitim: " + std::to_string(trainMb.combined.rows) + "x" + std::to_string(trainMb.combined.cols) +
                     " | Test: " + std::to_string(testMb.combined.rows) + "x" + std::to_string(testMb.combined.cols) +
                     " | Etiket: CV_32S",
                cv::Point(padL, 64), cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(185, 195, 205), 1);

    // Ust kisim: Birlesik vektor blok genislikleri (Renk / LBP / HOG)
    int totalDim = std::max(1, trainMb.combined.cols);
    int barW = W - padL - padR;
    int wColor = static_cast<int>(static_cast<double>(trainMb.color.cols) / totalDim * barW);
    int wLbp   = static_cast<int>(static_cast<double>(trainMb.lbp.cols)   / totalDim * barW);
    int wHog   = std::max(1, barW - wColor - wLbp);

    int bx = padL, by = padT, bh = 46;
    cv::rectangle(img, cv::Rect(bx, by, wColor, bh), cv::Scalar(0, 195, 255), -1);
    cv::rectangle(img, cv::Rect(bx + wColor, by, wLbp, bh), cv::Scalar(0, 210, 130), -1);
    cv::rectangle(img, cv::Rect(bx + wColor + wLbp, by, wHog, bh), cv::Scalar(245, 135, 50), -1);

    cv::putText(img, "Renk (" + std::to_string(trainMb.color.cols) + ")", cv::Point(bx + 6, by + 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(15, 15, 15), 1);
    cv::putText(img, "LBP (" + std::to_string(trainMb.lbp.cols) + ")", cv::Point(bx + wColor + 6, by + 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(15, 15, 15), 1);
    cv::putText(img, "HOG (" + std::to_string(trainMb.hog.cols) + ")", cv::Point(bx + wColor + wLbp + 10, by + 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(15, 15, 15), 1);

    // Alt kisim: Egitim matrisinin ilk 120 satiri ve ilk 360 sutunu (isi haritasi)
    int rowsShow = std::min(120, trainMb.combined.rows);
    int colsShow = std::min(360, trainMb.combined.cols);
    cv::Mat sub = trainMb.combined(cv::Rect(0, 0, colsShow, rowsShow)).clone();

    double minV, maxV;
    cv::minMaxLoc(sub, &minV, &maxV);
    double span = std::max(1e-9, maxV - minV);
    cv::Mat norm8(rowsShow, colsShow, CV_8U);
    for (int r = 0; r < rowsShow; ++r) {
        for (int c = 0; c < colsShow; ++c) {
            double nv = (sub.at<float>(r, c) - minV) / span;
            norm8.at<uchar>(r, c) = static_cast<uchar>(std::clamp(nv * 255.0, 0.0, 255.0));
        }
    }
    cv::Mat heat, heatResized;
    cv::applyColorMap(norm8, heat, cv::COLORMAP_TURBO);
    int mapTop = by + bh + 32;
    int mapH = H - mapTop - padB;
    cv::resize(heat, heatResized, cv::Size(barW, mapH), 0, 0, cv::INTER_NEAREST);
    heatResized.copyTo(img(cv::Rect(padL, mapTop, barW, mapH)));

    cv::putText(img, "Egitim Matrisi Onizleme (satir=ornek, sutun=oznitelik)",
                cv::Point(padL, mapTop - 10), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(210, 215, 220), 1);
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataRoot = (argc >= 2) ? argv[1] : "/content/caltech101_raw";
    const std::string outDir   = (argc >= 3) ? argv[2] : "/content/w14_g2_out";
    const unsigned int seed    = 42U;
    const int maxPerClass      = 100;

    const std::vector<std::string> classes = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};
    std::mt19937 rng(seed);

    std::vector<Sample> trainSet, testSet;
    for (int clsId = 0; clsId < static_cast<int>(classes.size()); ++clsId) {
        fs::path clsDir = fs::path(dataRoot) / classes[clsId];
        if (!fs::exists(clsDir) || !fs::is_directory(clsDir)) {
            std::cerr << "[HATA] Sinif klasoru bulunamadi: " << clsDir << "\n";
            return 1;
        }

        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(clsDir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
                files.push_back(entry.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        std::shuffle(files.begin(), files.end(), rng);
        if (static_cast<int>(files.size()) > maxPerClass) {
            files.resize(maxPerClass);
        }

        int nTrain = static_cast<int>(std::round(files.size() * 0.70));
        for (size_t i = 0; i < files.size(); ++i) {
            Sample s{files[i], clsId, classes[clsId]};
            if (static_cast<int>(i) < nTrain) trainSet.push_back(s);
            else testSet.push_back(s);
        }
    }

    MatrixBundle trainMb = buildMatrixBundle(trainSet);
    MatrixBundle testMb  = buildMatrixBundle(testSet);

    saveBundleXml(outDir + "/train_features.xml", trainMb);
    saveBundleXml(outDir + "/test_features.xml",  testMb);

    cv::imwrite(outDir + "/gorev2_matris_ozeti.png", renderMatrixSummaryPng(trainMb, testMb));

    std::ofstream rep(outDir + "/gorev2_rapor.txt");
    rep << "Hafta 14 - Gorev 2: 128x128 Oznitelik Matrisi Cikarimi Raporu\n"
        << "Seed            : " << seed << "\n"
        << "Boyut           : 128x128 (ROI/tam goruntu)\n"
        << "Egitim Matrisi  : " << trainMb.combined.rows << " x " << trainMb.combined.cols << " (CV_32F)\n"
        << "Test Matrisi    : " << testMb.combined.rows  << " x " << testMb.combined.cols  << " (CV_32F)\n"
        << "  - Renk (HSV)  : " << trainMb.color.cols << " boyut\n"
        << "  - LBP (8-komsu) : " << trainMb.lbp.cols   << " boyut\n"
        << "  - HOG           : " << trainMb.hog.cols   << " boyut\n"
        << "Etiket Vektoru : CV_32S (Egitim=" << trainMb.labels.rows << ", Test=" << testMb.labels.rows << ")\n";
    rep.close();

    std::cout << "[Gorev 2] Train=" << trainMb.combined.rows << "x" << trainMb.combined.cols
              << " | Test=" << testMb.combined.rows << "x" << testMb.combined.cols << "\n";
    return 0;
}
