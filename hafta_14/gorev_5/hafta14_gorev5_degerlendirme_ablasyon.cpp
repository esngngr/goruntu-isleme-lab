#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/ml.hpp>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Sample {
    std::string path;
    int label;
    std::string className;
};

struct FeatureBundle {
    cv::Mat color;
    cv::Mat lbp;
    cv::Mat hog;
    cv::Mat combined;
    cv::Mat labels;
};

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

cv::Mat computeConfusionMatrix(const cv::Mat& trueY, const cv::Mat& predY, int numClasses) {
    cv::Mat cm = cv::Mat::zeros(numClasses, numClasses, CV_32S);
    for (int i = 0; i < trueY.rows; ++i) {
        int t = trueY.at<int>(i, 0);
        int p = predY.at<int>(i, 0);
        if (t >= 0 && t < numClasses && p >= 0 && p < numClasses) {
            cm.at<int>(t, p) += 1;
        }
    }
    return cm;
}

cv::Mat trainSaveLoadSVM(const cv::Mat& trainX, const cv::Mat& trainY,
                       const cv::Mat& testX, int kernelType,
                       const std::string& xmlPath) {
    cv::Ptr<cv::ml::SVM> svm = cv::ml::SVM::create();
    svm->setType(cv::ml::SVM::C_SVC);
    svm->setKernel(kernelType);
    svm->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 200, 1e-4));

    cv::Ptr<cv::ml::TrainData> td = cv::ml::TrainData::create(trainX, cv::ml::ROW_SAMPLE, trainY);
    svm->trainAuto(td, 3);
    svm->save(xmlPath);

    cv::Ptr<cv::ml::SVM> loaded = cv::ml::SVM::load(xmlPath);
    cv::Mat preds;
    loaded->predict(testX, preds);
    preds.convertTo(preds, CV_32S);
    return preds;
}

FeatureBundle loadBundleXml(const std::string& path) {
    FeatureBundle b;
    cv::FileStorage fsIn(path, cv::FileStorage::READ);
    fsIn["color_features"] >> b.color;
    fsIn["lbp_features"] >> b.lbp;
    fsIn["hog_features"] >> b.hog;
    fsIn["combined_features"] >> b.combined;
    fsIn["labels"] >> b.labels;
    return b;
}

cv::Mat renderConfusionMatrixPng(const cv::Mat& cm,
                                 const std::vector<std::string>& classNames,
                                 const std::string& title) {
    int n = cm.rows;
    int cell = 96, padL = 145, padT = 86, padB = 34, padR = 34;
    cv::Mat img(padT + n * cell + padB, padL + n * cell + padR, CV_8UC3, cv::Scalar(20, 22, 26));
    cv::putText(img, title, cv::Point(22, 40), cv::FONT_HERSHEY_SIMPLEX, 0.70, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Satir: Gercek Sinif | Sutun: Tahmin Edilen Sinif", cv::Point(22, 66),
                cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(180, 190, 200), 1);

    int maxV = 1;
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            maxV = std::max(maxV, cm.at<int>(r, c));

    for (int r = 0; r < n; ++r) {
        cv::putText(img, classNames[r], cv::Point(18, padT + r * cell + 55),
                    cv::FONT_HERSHEY_SIMPLEX, 0.54, cv::Scalar(225, 230, 235), 1);
        for (int c = 0; c < n; ++c) {
            int v = cm.at<int>(r, c);
            double ratio = static_cast<double>(v) / maxV;
            cv::Scalar col(static_cast<int>(28 + 38 * ratio),
                           static_cast<int>(46 + 168 * ratio),
                           static_cast<int>(56 + 128 * ratio));
            cv::Rect rect(padL + c * cell, padT + r * cell, cell - 4, cell - 4);
            cv::rectangle(img, rect, col, -1);
            cv::putText(img, std::to_string(v), cv::Point(rect.x + 30, rect.y + 56),
                        cv::FONT_HERSHEY_SIMPLEX, 0.74, cv::Scalar(255, 255, 255), 2);
        }
    }
    return img;
}

cv::Mat renderAblationChart(const std::vector<std::string>& labels,
                             const std::vector<double>& accs,
                             const std::string& modelName) {
    const int W = 860, H = 400, padL = 70, padR = 40, padT = 82, padB = 64;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));
    cv::putText(img, "Hafta 14 - Gorev 5: Ozellik Ablasyonu (" + modelName + ")",
                cv::Point(padL, 38), cv::FONT_HERSHEY_SIMPLEX, 0.70, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Yalniz Renk | Yalniz LBP | Yalniz HoG | Tumu Birlikte",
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

    const std::vector<cv::Scalar> cols = {
        cv::Scalar(0, 195, 255),
        cv::Scalar(0, 210, 130),
        cv::Scalar(245, 150, 45),
        cv::Scalar(120, 245, 185)
    };

    int n = static_cast<int>(labels.size());
    int slotW = plotW / std::max(1, n);
    int barW = std::min(108, slotW / 2);

    for (int i = 0; i < n; ++i) {
        int cx = padL + i * slotW + slotW / 2;
        int bh = static_cast<int>(accs[i] / 100.0 * plotH);
        cv::Rect r(cx - barW / 2, padT + plotH - bh, barW, bh);
        cv::rectangle(img, r, cols[i % cols.size()], -1);

        std::ostringstream s;
        s << std::fixed << std::setprecision(1) << accs[i] << "%";
        cv::putText(img, s.str(), cv::Point(cx - 26, std::max(padT + 16, r.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(245, 245, 245), 2);
        cv::putText(img, labels[i], cv::Point(cx - 48, padT + plotH + 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(230, 235, 240), 1);
    }
    return img;
}

std::string inferErrorReason(const std::string& truthCls, const std::string& predCls) {
    if (truthCls == "airplanes" && (predCls == "bonsai" || predCls == "Motorbikes")) {
        return "Arka plan/govde dokusu veya kanat-kontur kaymasi";
    }
    if (truthCls == "watch" && (predCls == "butterfly" || predCls == "bonsai")) {
        return "Dairesel/radyaI simetri ve kenar yogunlugu benzerligi";
    }
    if (truthCls == "bonsai" && predCls == "butterfly") {
        return "Coklu yaprak/doku frekansinin LBP-HOG ile karismasi";
    }
    return "128x128 tam cerceve olcekleme ve renk/gradyan ortusmesi";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataRoot = (argc >= 2) ? argv[1] : "/content/caltech101_raw";
    const std::string trainXml = (argc >= 3) ? argv[2] : "/content/w14_g2_out/train_features.xml";
    const std::string testXml  = (argc >= 4) ? argv[3] : "/content/w14_g2_out/test_features.xml";
    const std::string outDir   = (argc >= 5) ? argv[4] : "/content/w14_g5_out";
    const std::string modelDir = (argc >= 6) ? argv[5] : "/content/w14_g5_models";

    const unsigned int seed = 42U;
    const int maxPerClass = 100;
    const std::vector<std::string> classes = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};

    // Gorev 1 ile birebir ayni test dosyasini sirala (hatali orneklerin orijinal gorselleri icin)
    std::mt19937 rng(seed);
    std::vector<Sample> testSamples;
    for (int clsId = 0; clsId < static_cast<int>(classes.size()); ++clsId) {
        fs::path clsDir = fs::path(dataRoot) / classes[clsId];
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(clsDir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") files.push_back(entry.path().string());
        }
        std::sort(files.begin(), files.end());
        std::shuffle(files.begin(), files.end(), rng);
        if (static_cast<int>(files.size()) > maxPerClass) files.resize(maxPerClass);
        int nTrain = static_cast<int>(std::round(files.size() * 0.70));
        for (size_t i = static_cast<size_t>(nTrain); i < files.size(); ++i) {
            testSamples.push_back(Sample{files[i], clsId, classes[clsId]});
        }
    }

    FeatureBundle trainB = loadBundleXml(trainXml);
    FeatureBundle testB  = loadBundleXml(testXml);
    if (trainB.combined.empty() || testB.combined.empty()) {
        std::cerr << "[HATA] XML matrisleri okunamadi.\n";
        return 1;
    }

    std::map<std::string, double> accs;
    std::map<std::string, cv::Mat> predsMap;

    for (int k : {1, 3, 5}) {
        cv::Mat pC = predictCustomKNN(trainB.combined, trainB.labels, testB.combined, k, 5);
        accs["CustomKNN_k" + std::to_string(k)] = computeAccuracy(testB.labels, pC);
        predsMap["CustomKNN_k" + std::to_string(k)] = pC;

        cv::Ptr<cv::ml::KNearest> knn = cv::ml::KNearest::create();
        knn->setDefaultK(k);
        knn->setIsClassifier(true);
        knn->train(trainB.combined, cv::ml::ROW_SAMPLE, trainB.labels);
        cv::Mat pCv;
        knn->findNearest(testB.combined, k, pCv);
        pCv.convertTo(pCv, CV_32S);
        accs["OpenCV_KNN_k" + std::to_string(k)] = computeAccuracy(testB.labels, pCv);
        predsMap["OpenCV_KNN_k" + std::to_string(k)] = pCv;
    }

    cv::Mat pLin = trainSaveLoadSVM(trainB.combined, trainB.labels, testB.combined,
                                   cv::ml::SVM::LINEAR, modelDir + "/svm_linear.xml");
    cv::Mat pRbf = trainSaveLoadSVM(trainB.combined, trainB.labels, testB.combined,
                                   cv::ml::SVM::RBF, modelDir + "/svm_rbf.xml");

    cv::Ptr<cv::ml::RTrees> rt = cv::ml::RTrees::create();
    rt->setMaxDepth(12);
    rt->setMinSampleCount(5);
    rt->train(trainB.combined, cv::ml::ROW_SAMPLE, trainB.labels);
    rt->save(modelDir + "/rtrees.xml");
    cv::Ptr<cv::ml::RTrees> rtLoaded = cv::ml::RTrees::load(modelDir + "/rtrees.xml");
    cv::Mat pRt;
    rtLoaded->predict(testB.combined, pRt);
    pRt.convertTo(pRt, CV_32S);

    accs["SVM_LINEAR"] = computeAccuracy(testB.labels, pLin);
    accs["SVM_RBF"]    = computeAccuracy(testB.labels, pRbf);
    accs["RTrees"]     = computeAccuracy(testB.labels, pRt);
    predsMap["SVM_LINEAR"] = pLin;
    predsMap["SVM_RBF"]    = pRbf;
    predsMap["RTrees"]     = pRt;

    std::string bestName = "SVM_RBF";
    double bestAcc = -1.0;
    for (const auto& kv : accs) {
        if (kv.second > bestAcc) { bestAcc = kv.second; bestName = kv.first; }
    }

    int bestKernel = (bestName == "SVM_LINEAR") ? cv::ml::SVM::LINEAR : cv::ml::SVM::RBF;
    cv::Mat pAbColor = trainSaveLoadSVM(trainB.color,    trainB.labels, testB.color,    bestKernel, modelDir + "/ab_color.xml");
    cv::Mat pAbLbp   = trainSaveLoadSVM(trainB.lbp,      trainB.labels, testB.lbp,      bestKernel, modelDir + "/ab_lbp.xml");
    cv::Mat pAbHog   = trainSaveLoadSVM(trainB.hog,      trainB.labels, testB.hog,      bestKernel, modelDir + "/ab_hog.xml");
    cv::Mat pAbAll   = trainSaveLoadSVM(trainB.combined, trainB.labels, testB.combined, bestKernel, modelDir + "/ab_all.xml");

    double accColor = computeAccuracy(testB.labels, pAbColor);
    double accLbp   = computeAccuracy(testB.labels, pAbLbp);
    double accHog   = computeAccuracy(testB.labels, pAbHog);
    double accAll   = computeAccuracy(testB.labels, pAbAll);

    cv::Mat bestPreds = predsMap[bestName];
    cv::Mat cm = computeConfusionMatrix(testB.labels, bestPreds, 5);

    cv::imwrite(outDir + "/gorev5_karisiklik_matrisi.png",
                renderConfusionMatrixPng(cm, classes, "Karisiklik Matrisi - " + bestName));
    cv::imwrite(outDir + "/gorev5_ablasyon_tablosu.png",
                renderAblationChart({"Yalniz Renk", "Yalniz LBP", "Yalniz HoG", "Tumu"},
                                    {accColor, accLbp, accHog, accAll}, bestName));

    // Yanlis siniflandirilan en az 5 resmi degistirilmis halleriyle tek toplu dosyada birlestir
    const int tileW = 300, tileH = 230;
    std::vector<cv::Mat> tiles;
    std::ostringstream errNotes;
    int errIdx = 0;

    for (int i = 0; i < testB.labels.rows && static_cast<int>(tiles.size()) < 6; ++i) {
        int t = testB.labels.at<int>(i, 0);
        int p = bestPreds.at<int>(i, 0);
        if (t == p) continue;

        std::string imgPath = (i < static_cast<int>(testSamples.size())) ? testSamples[i].path : "";
        cv::Mat orig = imgPath.empty() ? cv::Mat() : cv::imread(imgPath, cv::IMREAD_COLOR);
        if (orig.empty()) continue;

        cv::Mat tile;
        cv::resize(orig, tile, cv::Size(tileW, tileH), 0, 0, cv::INTER_AREA);
        cv::rectangle(tile, cv::Rect(2, 2, tileW - 4, tileH - 4), cv::Scalar(0, 65, 255), 4);
        cv::rectangle(tile, cv::Rect(0, 0, tileW, 54), cv::Scalar(18, 20, 24), -1);

        std::string line1 = "#" + std::to_string(++errIdx) + " G:" + classes[t];
        std::string line2 = "P:" + classes[p];
        cv::putText(tile, line1, cv::Point(10, 22), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(90, 225, 255), 2);
        cv::putText(tile, line2, cv::Point(10, 46), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(80, 110, 255), 2);

        tiles.push_back(tile);
        errNotes << "- #" << errIdx << " (" << fs::path(imgPath).filename().string()
                 << "): Gercek=" << classes[t] << ", Tahmin=" << classes[p]
                 << " -> " << inferErrorReason(classes[t], classes[p]) << "\n";
    }

    if (!tiles.empty()) {
        const int cols = 3;
        int rows = static_cast<int>((tiles.size() + cols - 1) / cols);
        cv::Mat collage(rows * tileH + 56, cols * tileW, CV_8UC3, cv::Scalar(20, 22, 26));
        cv::putText(collage, "Yanlis Siniflandirilan Ornekler (Toplu Dosya - " + bestName + ")",
                    cv::Point(18, 36), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);

        for (size_t k = 0; k < tiles.size(); ++k) {
            int r = static_cast<int>(k) / cols;
            int c = static_cast<int>(k) % cols;
            tiles[k].copyTo(collage(cv::Rect(c * tileW, 56 + r * tileH, tileW, tileH)));
        }
        cv::imwrite(outDir + "/gorev5_yanlis_siniflandirilanlar.png", collage);
    }

    std::ofstream rep(outDir + "/gorev5_rapor.txt");
    rep << "Hafta 14 - Gorev 5: Degerlendirme, Karisiklik Matrisi ve Ablasyon Raporu\n\n"
        << "Model Dogruluklari (Test Kumesi):\n";
    for (const auto& kv : accs) {
        rep << "  - " << std::setw(16) << std::left << kv.first << ": "
            << std::fixed << std::setprecision(2) << kv.second << "%\n";
    }
    rep << "\nEn Iyi Model: " << bestName << " (" << std::fixed << std::setprecision(2) << bestAcc << "%)\n\n"
        << "Ozellik Ablasyonu (" << bestName << "):\n"
        << "| Ozellik Seti | Dogruluk |\n"
        << "|---|---|\n"
        << "| Yalniz Renk | " << std::fixed << std::setprecision(2) << accColor << "% |\n"
        << "| Yalniz LBP  | " << std::fixed << std::setprecision(2) << accLbp   << "% |\n"
        << "| Yalniz HoG  | " << std::fixed << std::setprecision(2) << accHog   << "% |\n"
        << "| Tumu        | " << std::fixed << std::setprecision(2) << accAll   << "% |\n\n"
        << "Karisiklik Matrisi (" << bestName << "):\n" << cm << "\n\n"
        << "Yanlis Siniflandirilan Ornekler ve Olası Nedenleri:\n"
        << errNotes.str();
    rep.close();

    std::cout << "[Gorev 5] En iyi=" << bestName << " (" << std::fixed << std::setprecision(2) << bestAcc
              << "%) | Hata ornek sayisi=" << tiles.size() << "\n";
    return 0;
}
