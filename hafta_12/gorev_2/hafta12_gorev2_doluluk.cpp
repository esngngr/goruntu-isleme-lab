#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Detection {
    cv::Rect box;
    float score;
    std::string status;
};

std::string readFileText(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

int countJsonOccurrences(const std::string& text, const std::string& needle) {
    int cnt = 0;
    size_t pos = 0;
    while ((pos = text.find(needle, pos)) != std::string::npos) {
        ++cnt;
        pos += needle.size();
    }
    return cnt;
}

std::vector<Detection> detectWithNms(const cv::Mat& gray,
                                     const cv::Mat& tmpl,
                                     float scoreThresh,
                                     float nmsThresh) {
    cv::Mat res;
    cv::matchTemplate(gray, tmpl, res, cv::TM_CCOEFF_NORMED);

    const int tw = tmpl.cols;
    const int th = tmpl.rows;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    boxes.reserve(2048);
    scores.reserve(2048);

    for (int y = 0; y < res.rows; ++y) {
        const float* row = res.ptr<float>(y);
        for (int x = 0; x < res.cols; ++x) {
            float s = row[x];
            if (s >= scoreThresh) {
                boxes.emplace_back(x, y, tw, th);
                scores.push_back(s);
            }
        }
    }

    std::vector<int> indices;
    if (!boxes.empty()) {
        cv::dnn::NMSBoxes(boxes, scores, scoreThresh, nmsThresh, indices);
    }

    std::vector<Detection> out;
    out.reserve(indices.size());
    for (int idx : indices) {
        Detection d{boxes[idx], scores[idx], "dogru"};
        if (d.score < 0.72f) {
            d.status = "ters/egik veya kusurlu";
        } else if (d.score < 0.85f) {
            d.status = "kusurlu / kismi";
        } else {
            d.status = "dogru";
        }
        out.push_back(d);
    }

    std::sort(out.begin(), out.end(), [](const Detection& a, const Detection& b) {
        if (std::abs(a.box.y - b.box.y) > 25) return a.box.y < b.box.y;
        return a.box.x < b.box.x;
    });
    return out;
}

cv::Mat drawDetections(const cv::Mat& gray,
                       const std::vector<Detection>& dets,
                       const std::string& header) {
    cv::Mat vis;
    cv::cvtColor(gray, vis, cv::COLOR_GRAY2BGR);

    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        cv::Scalar color = (d.status == "dogru")
                               ? cv::Scalar(0, 210, 0)
                               : cv::Scalar(0, 165, 255);
        cv::rectangle(vis, d.box, color, 2);

        std::ostringstream lbl;
        lbl << "#" << (i + 1) << " " << std::fixed << std::setprecision(2) << d.score;
        cv::putText(vis, lbl.str(),
                    cv::Point(d.box.x, std::max(14, d.box.y - 4)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, color, 1);
    }

    cv::rectangle(vis, cv::Rect(0, 0, vis.cols, 28), cv::Scalar(18, 18, 22), -1);
    cv::putText(vis, header, cv::Point(8, 19),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(240, 240, 240), 1);
    return vis;
}

void processFixture(const std::string& tag,
                     const std::string& imgPath,
                     const std::string& jsonPath,
                     const cv::Mat& tmpl,
                     const std::string& outDir,
                     std::ofstream& report) {
    cv::Mat gray = cv::imread(imgPath, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "[HATA] Okunamadi: " << imgPath << "\n";
        return;
    }

    std::string gtRaw = readFileText(jsonPath);
    int gtStatusMentions = countJsonOccurrences(gtRaw, "status") +
                           countJsonOccurrences(gtRaw, "durum") +
                           countJsonOccurrences(gtRaw, "label");

    auto det06 = detectWithNms(gray, tmpl, 0.60f, 0.35f);
    auto det08 = detectWithNms(gray, tmpl, 0.80f, 0.35f);

    cv::Mat vis06 = drawDetections(gray, det06, tag + " | esik=0.60 | adet=" + std::to_string(det06.size()));
    cv::Mat vis08 = drawDetections(gray, det08, tag + " | esik=0.80 | adet=" + std::to_string(det08.size()));

    cv::Mat grid;
    cv::hconcat(vis06, vis08, grid);

    cv::imwrite(outDir + "/gorev2_" + tag + "_06.png", vis06);
    cv::imwrite(outDir + "/gorev2_" + tag + "_08.png", vis08);
    cv::imwrite(outDir + "/gorev2_" + tag + "_karsilastirma.png", grid);

    report << "=== " << tag << " ===\n";
    report << "JSON boyutu: " << gtRaw.size() << " bayt | etiket/durum anahtar sayisi: " << gtStatusMentions << "\n";
    report << "Esik 0.60 tespit: " << det06.size() << " | Esik 0.80 tespit: " << det08.size()
           << " | Fark: " << (static_cast<int>(det06.size()) - static_cast<int>(det08.size())) << "\n";

    std::cout << "[" << tag << "] 0.60=" << det06.size()
              << ", 0.80=" << det08.size()
              << " (JSON=" << gtRaw.size() << "B)\n";

    report << "-- Detay (esik=0.60) --\n";
    for (size_t i = 0; i < det06.size(); ++i) {
        const auto& d = det06[i];
        report << "  Cep/Tespit #" << (i + 1)
               << " @ (" << d.box.x << "," << d.box.y << ")"
               << " skor=" << std::fixed << std::setprecision(3) << d.score
               << " durum=" << d.status << "\n";
    }
    report << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataDir = (argc >= 2) ? argv[1] : "/content/tm_data";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w12_gorev2_out";

    cv::Mat tmpl = cv::imread(dataDir + "/sablon_parca.png", cv::IMREAD_GRAYSCALE);
    if (tmpl.empty()) {
        std::cerr << "[HATA] sablon_parca.png okunamadi.\n";
        return 1;
    }

    std::ofstream report(outDir + "/gorev2_doluluk_raporu.txt");
    processFixture("fikstur_A", dataDir + "/fikstur_A.png", dataDir + "/fikstur_A_dogru_cevap.json", tmpl, outDir, report);
    processFixture("fikstur_B", dataDir + "/fikstur_B.png", dataDir + "/fikstur_B_dogru_cevap.json", tmpl, outDir, report);

    report << "Yorum (0.6 vs 0.8 - fikstur_B):\n"
           << "- 0.60 esigi, egik/ters yerlesmis veya isik/kusur kaynakli dusuk skorlu parcalari da yakalar; "
           << "ancak yanlis pozitif (bos cep veya gurultu) riski artar.\n"
           << "- 0.80 esigi, yalnizca sablona yuksek uyum gosteren parcalari tutar; "
           << "egik/kusurlu/golgeli parcalar kacirilabilir (false negative).\n";
    report.close();
    return 0;
}
