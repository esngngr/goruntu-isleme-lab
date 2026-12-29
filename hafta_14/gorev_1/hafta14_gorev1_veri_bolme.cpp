#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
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

struct ClassStats {
    std::string name;
    int total = 0;
    int trainCount = 0;
    int testCount = 0;
};

cv::Mat renderSplitChart(const std::vector<ClassStats>& stats, int totalTrain, int totalTest, unsigned int seed) {
    const int W = 900, H = 420, padL = 140, padR = 40, padT = 85, padB = 60;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(20, 22, 26));

    std::string title = "Hafta 14 - Gorev 1: Caltech-101 %70/%30 Bolum (seed=" + std::to_string(seed) + ")";
    cv::putText(img, title, cv::Point(25, 38), cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);
    cv::putText(img, "Toplam Egitim: " + std::to_string(totalTrain) + " | Toplam Test: " + std::to_string(totalTest),
                cv::Point(25, 66), cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(185, 195, 205), 1);

    int plotW = W - padL - padR;
    int plotH = H - padT - padB;
    int n = static_cast<int>(stats.size());
    int rowH = (n > 0) ? (plotH / n) : 40;
    int barH = std::max(18, rowH - 18);

    int maxTotal = 1;
    for (const auto& s : stats) maxTotal = std::max(maxTotal, s.total);

    for (int i = 0; i < n; ++i) {
        int y0 = padT + i * rowH + 6;
        cv::putText(img, stats[i].name, cv::Point(20, y0 + barH / 2 + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(225, 230, 235), 1);

        int trW = static_cast<int>(static_cast<double>(stats[i].trainCount) / maxTotal * plotW);
        int teW = static_cast<int>(static_cast<double>(stats[i].testCount) / maxTotal * plotW);

        cv::rectangle(img, cv::Rect(padL, y0, trW, barH), cv::Scalar(0, 195, 120), -1);
        cv::rectangle(img, cv::Rect(padL + trW, y0, teW, barH), cv::Scalar(245, 150, 45), -1);

        std::string txt = std::to_string(stats[i].trainCount) + " tr / " + std::to_string(stats[i].testCount) + " te";
        cv::putText(img, txt, cv::Point(padL + trW + teW + 10, y0 + barH / 2 + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(235, 240, 245), 1);
    }

    cv::rectangle(img, cv::Rect(padL, H - 30, 18, 14), cv::Scalar(0, 195, 120), -1);
    cv::putText(img, "Egitim (%70)", cv::Point(padL + 26, H - 18), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(210, 215, 220), 1);
    cv::rectangle(img, cv::Rect(padL + 170, H - 30, 18, 14), cv::Scalar(245, 150, 45), -1);
    cv::putText(img, "Test (%30 - izole)", cv::Point(padL + 196, H - 18), cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(210, 215, 220), 1);
    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataRoot = (argc >= 2) ? argv[1] : "/content/caltech101_raw";
    const std::string outDir   = (argc >= 3) ? argv[2] : "/content/w14_g1_out";
    const unsigned int seed    = 42U;
    const int maxPerClass      = 100;

    const std::vector<std::string> classes = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};
    std::mt19937 rng(seed);

    std::vector<Sample> trainSet, testSet;
    std::vector<ClassStats> stats;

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

        int nTotal = static_cast<int>(files.size());
        int nTrain = static_cast<int>(std::round(nTotal * 0.70));
        int nTest  = nTotal - nTrain;

        for (int i = 0; i < nTotal; ++i) {
            Sample s{files[i], clsId, classes[clsId]};
            if (i < nTrain) trainSet.push_back(s);
            else testSet.push_back(s);
        }

        stats.push_back(ClassStats{classes[clsId], nTotal, nTrain, nTest});
    }

    std::ofstream trOut(outDir + "/train_split.txt");
    for (const auto& s : trainSet) trOut << s.label << "\t" << s.className << "\t" << s.path << "\n";
    trOut.close();

    std::ofstream teOut(outDir + "/test_split.txt");
    for (const auto& s : testSet) teOut << s.label << "\t" << s.className << "\t" << s.path << "\n";
    teOut.close();

    std::ofstream rep(outDir + "/gorev1_rapor.txt");
    rep << "Hafta 14 - Gorev 1: Veri Kumesi Hazirlama ve Bolumleme Raporu\n"
        << "Veri Kumesi : Caltech-101\n"
        << "Seed        : " << seed << "\n"
        << "Sinif Limiti: en fazla " << maxPerClass << " resim / sinif\n"
        << "Oran        : %70 egitim / %30 test (sinif oranlari korunarak)\n\n"
        << std::left << std::setw(14) << "Sinif"
        << std::setw(8)  << "Toplam"
        << std::setw(8)  << "Egitim"
        << std::setw(8)  << "Test" << "\n";
    for (const auto& st : stats) {
        rep << std::left << std::setw(14) << st.name
            << std::setw(8)  << st.total
            << std::setw(8)  << st.trainCount
            << std::setw(8)  << st.testCount << "\n";
    }
    rep << "\nGenel Toplam -> Egitim: " << trainSet.size()
        << " | Test: " << testSet.size()
        << " | Toplam: " << (trainSet.size() + testSet.size()) << "\n";
    rep.close();

    cv::imwrite(outDir + "/gorev1_bolum_ozeti.png",
                renderSplitChart(stats, static_cast<int>(trainSet.size()), static_cast<int>(testSet.size()), seed));

    std::cout << "[Gorev 1] Egitim=" << trainSet.size() << " | Test=" << testSet.size() << "\n";
    return 0;
}
