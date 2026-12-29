#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/ml.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Hafta 13 yakinlik olcutu: Kosinus uzakligi (1 - cos_sim)
double cosineDistanceRow(const cv::Mat& a, const cv::Mat& b) {
    double dot = a.dot(b);
    double na = cv::norm(a, cv::NORM_L2);
    double nb = cv::norm(b, cv::NORM_L2);
    double denom = na * nb;
    double sim = (denom > 1e-12) ? (dot / denom) : 0.0;
    return 1.0 - std::clamp(sim, -1.0, 1.0);
}

cv::Mat predictCustomKNN(const cv::Mat& trainX, const cv::Mat& trainY,
                         const cv::Mat& testX, int k, int numClasses) {
    cv::Mat preds(testX.rows, 1, CV_32S);
    for (int i = 0; i < testX.rows; ++i) {
        cv::Mat qi = testX.row(i);
        std::vector<std::pair<double, int>> dists;
        dists.reserve(trainX.rows);
        for (int j = 0; j < trainX.rows; ++j) {
            dists.emplace_back(cosineDistanceRow(qi, trainX.row(j)), trainY.at<int>(j, 0));
        }
        int limit = std::min(k, static_cast<int>(dists.size()));
        std::partial_sort(dists.begin(), dists.begin() + limit, dists.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<int> votes(numClasses, 0);
        std::vector<double> minDist(numClasses, 1e9);
        for (int m = 0; m < limit; ++m) {
            int lbl = dists[m].second;
            votes[lbl]++;
            minDist[lbl] = std::min(minDist[lbl], dists[m].first);
        }
        int bestCls = 0;
        for (int c = 1; c < numClasses; ++c) {
            if (votes[c] > votes[bestCls] ||
                (votes[c] == votes[bestCls] && minDist[c] < minDist[bestCls])) {
                bestCls = c;
            }
        }
        preds.at<int>(i, 0) = bestCls;
    }
    return preds;
}

double computeAccuracy(const cv::Mat& trueY, const cv::Mat& predY) {
    int correct = 0;
    for (int i = 0; i < trueY.rows; ++i) {
        if (trueY.at<int>(i, 0) == predY.at<int>(i, 0)) ++correct;
    }
    return (trueY.rows > 0) ? (100.0 * correct / trueY.rows) : 0.0;
}

cv::Mat renderComparisonChart(const std::vector<int>& ks,
                              const std::vector<double>& customAcc,
                              const std::vector<double>& cvAcc) {
    const int W = 860, H = 430, padL = 70, padR = 40, padT = 82, padB = 72;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    cv::putText(img, "Hafta 14 - Gorev 3: Ozel KNN (Kosinus) vs cv::ml::KNearest",
                cv::Point(padL, 38), cv::FONT_HERSHEY_SIMPLEX, 0.70, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Caltech-101 | 128x128 (Renk + LBP + HOG) | k = 1, 3, 5",
                cv::Point(padL, 62), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(185, 195, 205), 1);

    int plotW = W - padL - padR;
    int plotH = H - padT - padB;
    cv::rectangle(img, cv::Rect(padL, padT, plotW, plotH), cv::Scalar(65, 70, 80), 1);

    for (int g = 0; g <= 5; ++g) {
        int val = g * 20;
        int y = padT + plotH - static_cast<int>(val / 100.0 * plotH);
        cv::line(img, cv::Point(padL, y), cv::Point(padL + plotW, y), cv::Scalar(42, 46, 54), 1);
        cv::putText(img, std::to_string(val) + "%", cv::Point(20, y + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(180, 188, 198), 1);
    }

    int n = static_cast<int>(ks.size());
    int groupW = plotW / std::max(1, n);
    int barW = std::min(68, groupW / 3);

    for (int i = 0; i < n; ++i) {
        int cx = padL + i * groupW + groupW / 2;
        int h1 = static_cast<int>(customAcc[i] / 100.0 * plotH);
        int h2 = static_cast<int>(cvAcc[i] / 100.0 * plotH);

        cv::Rect r1(cx - barW - 6, padT + plotH - h1, barW, h1);
        cv::Rect r2(cx + 6,        padT + plotH - h2, barW, h2);

        cv::rectangle(img, r1, cv::Scalar(0, 200, 130), -1);
        cv::rectangle(img, r2, cv::Scalar(245, 150, 45), -1);

        std::ostringstream s1, s2;
        s1 << std::fixed << std::setprecision(1) << customAcc[i] << "%";
        s2 << std::fixed << std::setprecision(1) << cvAcc[i] << "%";

        cv::putText(img, s1.str(), cv::Point(r1.x + 2, std::max(padT + 14, r1.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(190, 255, 220), 1);
        cv::putText(img, s2.str(), cv::Point(r2.x + 2, std::max(padT + 14, r2.y - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(255, 220, 175), 1);
        cv::putText(img, "k = " + std::to_string(ks[i]), cv::Point(cx - 24, padT + plotH + 26),
                    cv::FONT_HERSHEY_SIMPLEX, 0.54, cv::Scalar(230, 235, 240), 1);
    }

    cv::rectangle(img, cv::Rect(padL, H - 30, 18, 14), cv::Scalar(0, 200, 130), -1);
    cv::putText(img, "Ozel KNN (Kosinus)", cv::Point(padL + 26, H - 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(215, 220, 225), 1);
    cv::rectangle(img, cv::Rect(padL + 230, H - 30, 18, 14), cv::Scalar(245, 150, 45), -1);
    cv::putText(img, "cv::ml::KNearest (Oklid)", cv::Point(padL + 256, H - 18),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(215, 220, 225), 1);
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string trainXml = (argc >= 2) ? argv[1] : "/content/w14_g2_out/train_features.xml";
    const std::string testXml  = (argc >= 3) ? argv[2] : "/content/w14_g2_out/test_features.xml";
    const std::string outDir   = (argc >= 4) ? argv[3] : "/content/w14_g3_out";

    cv::Mat trainX, trainY, testX, testY;
    {
        cv::FileStorage fsIn(trainXml, cv::FileStorage::READ);
        fsIn["combined_features"] >> trainX;
        fsIn["labels"] >> trainY;
    }
    {
        cv::FileStorage fsIn(testXml, cv::FileStorage::READ);
        fsIn["combined_features"] >> testX;
        fsIn["labels"] >> testY;
    }

    if (trainX.empty() || testX.empty()) {
        std::cerr << "[HATA] XML oznitelik matrisleri okunamadi.\n";
        return 1;
    }

    const int numClasses = 5;
    const std::vector<int> ks = {1, 3, 5};
    std::vector<double> customAcc, cvAcc;

    std::ofstream rep(outDir + "/gorev3_rapor.txt");
    rep << "Hafta 14 - Gorev 3: Ozel KNN (Kosinus) vs cv::ml::KNearest\n"
        << "Egitim: " << trainX.rows << "x" << trainX.cols
        << " | Test: " << testX.rows << "x" << testX.cols << "\n\n"
        << std::left << std::setw(8) << "k"
        << std::setw(22) << "Ozel KNN (Kosinus)"
        << std::setw(22) << "cv::ml::KNearest" << "\n";

    for (int k : ks) {
        cv::Mat pCustom = predictCustomKNN(trainX, trainY, testX, k, numClasses);
        double aCustom = computeAccuracy(testY, pCustom);

        cv::Ptr<cv::ml::KNearest> knn = cv::ml::KNearest::create();
        knn->setDefaultK(k);
        knn->setIsClassifier(true);
        knn->train(trainX, cv::ml::ROW_SAMPLE, trainY);
        cv::Mat pCv;
        knn->findNearest(testX, k, pCv);
        pCv.convertTo(pCv, CV_32S);
        double aCv = computeAccuracy(testY, pCv);

        customAcc.push_back(aCustom);
        cvAcc.push_back(aCv);

        rep << std::left << std::setw(8) << k
            << std::fixed << std::setprecision(2)
            << std::setw(22) << (std::to_string(aCustom).substr(0, 5) + "%")
            << std::setw(22) << (std::to_string(aCv).substr(0, 5) + "%") << "\n";

        std::cout << "[k=" << k << "] Ozel KNN: " << std::fixed << std::setprecision(2) << aCustom
                  << "% | cv::ml::KNearest: " << aCv << "%\n";
    }
    rep.close();

    cv::imwrite(outDir + "/gorev3_knn_karsilastirma.png",
                renderComparisonChart(ks, customAcc, cvAcc));
    return 0;
}
