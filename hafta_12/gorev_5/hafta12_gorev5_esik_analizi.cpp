#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Track {
    int id;
    cv::Point2f prevCenter;
    cv::Point2f currCenter;
    int missed;
    bool counted;
};

std::string readFileText(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return "";
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

std::vector<cv::Rect> detectParts(const cv::Mat& gray,
                                  const cv::Mat& tmpl,
                                  float scoreThresh,
                                  float nmsThresh) {
    if (gray.rows < tmpl.rows || gray.cols < tmpl.cols) return {};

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

    std::vector<cv::Rect> out;
    out.reserve(indices.size());
    for (int idx : indices) out.push_back(boxes[idx]);
    return out;
}

int countVideoWithTemplate(const std::string& videoPath,
                           const cv::Mat& tmpl,
                           float scoreThresh,
                           int lineX,
                           int* peakDetPerFrame = nullptr) {
    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) return -1;

    std::vector<Track> tracks;
    int nextId = 1;
    int totalCount = 0;
    int peakDet = 0;
    const float maxDist = 55.0f;

    cv::Mat frame, gray;
    while (cap.read(frame)) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        auto boxes = detectParts(gray, tmpl, scoreThresh, 0.35f);
        peakDet = std::max(peakDet, static_cast<int>(boxes.size()));

        std::vector<cv::Point2f> centers;
        centers.reserve(boxes.size());
        for (const auto& b : boxes) {
            centers.emplace_back(b.x + b.width * 0.5f, b.y + b.height * 0.5f);
        }

        for (auto& t : tracks) t.missed++;

        std::vector<bool> usedCenter(centers.size(), false);
        for (auto& t : tracks) {
            int bestIdx = -1;
            float bestDist = maxDist;
            for (size_t i = 0; i < centers.size(); ++i) {
                if (usedCenter[i]) continue;
                float d = static_cast<float>(cv::norm(centers[i] - t.currCenter));
                if (d < bestDist) {
                    bestDist = d;
                    bestIdx = static_cast<int>(i);
                }
            }
            if (bestIdx >= 0) {
                t.prevCenter = t.currCenter;
                t.currCenter = centers[bestIdx];
                t.missed = 0;
                usedCenter[bestIdx] = true;

                if (!t.counted && t.prevCenter.x < lineX && t.currCenter.x >= lineX) {
                    t.counted = true;
                    ++totalCount;
                }
            }
        }

        for (size_t i = 0; i < centers.size(); ++i) {
            if (!usedCenter[i]) {
                tracks.push_back(Track{nextId++, centers[i], centers[i], 0, false});
            }
        }

        tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                    [](const Track& t) { return t.missed > 6; }),
                     tracks.end());
    }

    if (peakDetPerFrame) *peakDetPerFrame = peakDet;
    return totalCount;
}

cv::Mat renderBarChart(const std::vector<float>& thresholds,
                       const std::vector<int>& counts,
                       int fixtureCount) {
    const int W = 760, H = 400, padL = 70, padR = 30, padT = 60, padB = 70;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(22, 22, 26));

    int maxVal = fixtureCount;
    for (int c : counts) maxVal = std::max(maxVal, c);
    maxVal = std::max(1, maxVal);

    cv::putText(img, "konveyor_zor.mp4 Esik Taramasi (x=480)", cv::Point(padL, 34),
                cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(245, 245, 245), 2);

    size_t n = thresholds.size();
    double slotW = static_cast<double>(W - padL - padR) / static_cast<double>(std::max<size_t>(1, n));
    double barW = slotW * 0.55;

    for (size_t i = 0; i < n; ++i) {
        double ratio = static_cast<double>(counts[i]) / static_cast<double>(maxVal);
        int barH = static_cast<int>(ratio * (H - padT - padB));
        int x0 = padL + static_cast<int>(i * slotW + (slotW - barW) * 0.5);
        int x1 = x0 + static_cast<int>(barW);
        int y0 = H - padB - barH;
        int y1 = H - padB;

        cv::rectangle(img, cv::Point(x0, y0), cv::Point(x1, y1), cv::Scalar(0, 200, 255), -1);

        std::ostringstream tLbl;
        tLbl << std::fixed << std::setprecision(1) << thresholds[i];
        cv::putText(img, tLbl.str(), cv::Point(x0 + 4, H - padB + 26),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(220, 220, 220), 1);

        cv::putText(img, std::to_string(counts[i]), cv::Point(x0 + 6, std::max(padT + 12, y0 - 8)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.60, cv::Scalar(120, 255, 160), 2);
    }

    std::ostringstream fNote;
    fNote << "Fikstur sablonu (sablon_parca.png) sayimi @ 0.70: " << fixtureCount;
    cv::putText(img, fNote.str(), cv::Point(padL, H - 16),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 160, 90), 1);

    return img;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataDir = (argc >= 2) ? argv[1] : "/content/tm_data";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w12_gorev5_out";

    cv::Mat tmplConv = cv::imread(dataDir + "/sablon_konveyor.png", cv::IMREAD_GRAYSCALE);
    cv::Mat tmplFix  = cv::imread(dataDir + "/sablon_parca.png", cv::IMREAD_GRAYSCALE);
    if (tmplConv.empty() || tmplFix.empty()) {
        std::cerr << "[HATA] sablon_konveyor.png veya sablon_parca.png okunamadi.\n";
        return 1;
    }

    const std::string videoPath = dataDir + "/konveyor_zor.mp4";
    const std::string gtRaw = readFileText(dataDir + "/konveyor_zor_dogru_cevap.json");

    const std::vector<float> thresholds = {0.5f, 0.6f, 0.7f, 0.8f, 0.9f};
    std::vector<int> counts;
    std::vector<int> peaks;

    std::ofstream md(outDir + "/gorev5_esik_tablosu.md");
    md << "# Hafta 12 - Gorev 5: Esik ve Sablon Analizi (`konveyor_zor.mp4`)\n\n";
    md << "| Esik | Sayim (x=480) | Kare Basi Maks. Tespit | Yorum |\n";
    md << "| :---: | :---: | :---: | :--- |\n";

    std::cout << "Esik | Sayim | Maks_Kutu\n";
    for (float th : thresholds) {
        int peak = 0;
        int cnt = countVideoWithTemplate(videoPath, tmplConv, th, 480, &peak);
        counts.push_back(cnt);
        peaks.push_back(peak);

        std::string yorum = "Dengeli bolge";
        if (th <= 0.6f) yorum = "Dusuk esik: kare pul/somun ve yanlis pozitif riski";
        else if (th >= 0.8f) yorum = "Yuksek esik: gercek parcalar kacmaya baslayabilir";

        std::ostringstream sTh;
        sTh << std::fixed << std::setprecision(1) << th;
        md << "| " << sTh.str() << " | " << cnt << " | " << peak << " | " << yorum << " |\n";
        std::cout << sTh.str() << "  |  " << cnt << "  |  " << peak << "\n";
    }

    int fixPeak = 0;
    int fixCount = countVideoWithTemplate(videoPath, tmplFix, 0.70f, 480, &fixPeak);
    std::cout << "[Fikstur Sablonu @ 0.70] sayim=" << fixCount << ", maks_kutu=" << fixPeak << "\n";

    md << "\n## Fikstur Sablonu Testi (`sablon_parca.png` @ 0.70)\n";
    md << "- Sayim: **" << fixCount << "** (kare basi maks. kutu: " << fixPeak << ")\n";
    md << "- Neden sahneden kirpilmali: Sablon boyutu, arka plan dokusu, kamera acisi ve isik kosullari "
       << "arandigi sahneyle uyusmadiginda korelasyon skoru bozulur; ya sahte eslesme ya da tamamen kacirma olur.\n";
    md << "\n## Dogru Cevap JSON Ozeti\n```json\n" << gtRaw.substr(0, 600) << "\n```\n";
    md.close();

    cv::Mat chart = renderBarChart(thresholds, counts, fixCount);
    cv::imwrite(outDir + "/gorev5_esik_grafik.png", chart);
    return 0;
}
