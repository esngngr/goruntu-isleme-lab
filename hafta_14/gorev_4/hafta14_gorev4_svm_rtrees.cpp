#include <algorithm>
#include <chrono>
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

double computeAccuracy(const cv::Mat& trueY, const cv::Mat& predY) {
    int correct = 0;
    for (int i = 0; i < trueY.rows; ++i) {
        if (trueY.at<int>(i, 0) == predY.at<int>(i, 0)) ++correct;
    }
    return (trueY.rows > 0) ? (100.0 * correct / trueY.rows) : 0.0;
}

double trainSaveLoadEvalSVM(const cv::Mat& trainX, const cv::Mat& trainY,
                            const cv::Mat& testX, const cv::Mat& testY,
                            int kernelType, const std::string& xmlPath,
                            double& elapsedSec) {
    auto t0 = std::chrono::steady_clock::now();

    cv::Ptr<cv::ml::SVM> svm = cv::ml::SVM::create();
    svm->setType(cv::ml::SVM::C_SVC);
    svm->setKernel(kernelType);
    svm->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 200, 1e-4));

    cv::Ptr<cv::ml::TrainData> td = cv::ml::TrainData::create(trainX, cv::ml::ROW_SAMPLE, trainY);
    svm->trainAuto(td, 3);
    svm->save(xmlPath);

    // Test asamasinda modeli dosyadan yukle
    cv::Ptr<cv::ml::SVM> loaded = cv::ml::SVM::load(xmlPath);
    cv::Mat preds;
    loaded->predict(testX, preds);
    preds.convertTo(preds, CV_32S);

    auto t1 = std::chrono::steady_clock::now();
    elapsedSec = std::chrono::duration<double>(t1 - t0).count();
    return computeAccuracy(testY, preds);
}

cv::Mat renderModelChart(const std::vector<std::string>& names,
                         const std::vector<double>& accs,
                         const std::vector<double>& times) {
    const int W = 860, H = 410, padL = 70, padR = 40, padT = 82, padB = 72;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    cv::putText(img, "Hafta 14 - Gorev 4: SVM (LINEAR / RBF, trainAuto) ve RTrees",
                cv::Point(padL, 38), cv::FONT_HERSHEY_SIMPLEX, 0.70, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Modeller XML olarak kaydedilip test asamasinda dosyadan yuklendi",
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

    const std::vector<cv::Scalar> colors = {
        cv::Scalar(0, 195, 255),
        cv::Scalar(0, 210, 130),
        cv::Scalar(245, 150, 45)
    };

    int n = static_cast<int>(names.size());
    int slotW = plotW / std::max(1, n);
    int barW = std::min(120, slotW / 2);

    for (int i = 0; i < n; ++i) {
        int cx = padL + i * slotW + slotW / 2;
        int bh = static_cast<int>(accs[i] / 100.0 * plotH);
        cv::Rect r(cx - barW / 2, padT + plotH - bh, barW, bh);
        cv::rectangle(img, r, colors[i % colors.size()], -1);

        std::ostringstream topTxt, botTxt;
        topTxt << std::fixed << std::setprecision(1) << accs[i] << "%";
        botTxt << std::fixed << std::setprecision(1) << times[i] << "s";

        cv::putText(img, topTxt.str(), cv::Point(cx - 28, std::max(padT + 16, r.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(245, 245, 245), 2);
        cv::putText(img, names[i], cv::Point(cx - 54, padT + plotH + 26),
                    cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(230, 235, 240), 1);
        cv::putText(img, botTxt.str(), cv::Point(cx - 20, padT + plotH + 48),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(160, 172, 185), 1);
    }
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string trainXml = (argc >= 2) ? argv[1] : "/content/w14_g2_out/train_features.xml";
    const std::string testXml  = (argc >= 3) ? argv[2] : "/content/w14_g2_out/test_features.xml";
    const std::string outDir   = (argc >= 4) ? argv[3] : "/content/w14_g4_out";
    const std::string modelDir = (argc >= 5) ? argv[4] : "/content/w14_g4_models";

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

    double tLin = 0.0, tRbf = 0.0, tRt = 0.0;
    double accLin = trainSaveLoadEvalSVM(trainX, trainY, testX, testY,
                                         cv::ml::SVM::LINEAR, modelDir + "/svm_linear.xml", tLin);
    double accRbf = trainSaveLoadEvalSVM(trainX, trainY, testX, testY,
                                         cv::ml::SVM::RBF, modelDir + "/svm_rbf.xml", tRbf);

    auto t0 = std::chrono::steady_clock::now();
    cv::Ptr<cv::ml::RTrees> rt = cv::ml::RTrees::create();
    rt->setMaxDepth(12);
    rt->setMinSampleCount(5);
    rt->train(trainX, cv::ml::ROW_SAMPLE, trainY);
    rt->save(modelDir + "/rtrees.xml");

    cv::Ptr<cv::ml::RTrees> rtLoaded = cv::ml::RTrees::load(modelDir + "/rtrees.xml");
    cv::Mat pRt;
    rtLoaded->predict(testX, pRt);
    pRt.convertTo(pRt, CV_32S);
    double accRt = computeAccuracy(testY, pRt);
    auto t1 = std::chrono::steady_clock::now();
    tRt = std::chrono::duration<double>(t1 - t0).count();

    std::vector<std::string> names = {"SVM_LINEAR", "SVM_RBF", "RTrees"};
    std::vector<double> accs = {accLin, accRbf, accRt};
    std::vector<double> times = {tLin, tRbf, tRt};

    std::ofstream rep(outDir + "/gorev4_rapor.txt");
    rep << "Hafta 14 - Gorev 4: SVM (trainAuto) ve RTrees Kaydet/Yukle Raporu\n"
        << "Egitim: " << trainX.rows << "x" << trainX.cols
        << " | Test: " << testX.rows << "x" << testX.cols << "\n\n"
        << std::left << std::setw(15) << "Model"
        << std::setw(14) << "Dogruluk"
        << std::setw(12) << "Sure (s)"
        << "XML Dosyasi\n";
    const std::vector<std::string> files = {"svm_linear.xml", "svm_rbf.xml", "rtrees.xml"};
    for (size_t i = 0; i < names.size(); ++i) {
        std::ostringstream accStr, timeStr;
        accStr << std::fixed << std::setprecision(2) << accs[i] << "%";
        timeStr << std::fixed << std::setprecision(2) << times[i];
        rep << std::left << std::setw(15) << names[i]
            << std::setw(14) << accStr.str()
            << std::setw(12) << timeStr.str()
            << files[i] << "\n";
        std::cout << "[" << names[i] << "] Dogruluk=" << accStr.str() << " | Sure=" << timeStr.str() << "s\n";
    }
    rep.close();

    cv::imwrite(outDir + "/gorev4_model_ozeti.png", renderModelChart(names, accs, times));
    return 0;
}
