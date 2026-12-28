#include <algorithm>
#include <cmath>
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
    cv::Mat res;
    cv::matchTemplate(gray, tmpl, res, cv::TM_CCOEFF_NORMED);

    const int tw = tmpl.cols;
    const int th = tmpl.rows;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    boxes.reserve(1024);
    scores.reserve(1024);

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

int processVideo(const std::string& tag,
                 const std::string& videoPath,
                 const std::string& jsonPath,
                 const cv::Mat& tmpl,
                 const std::string& outDir,
                 float scoreThresh,
                 int lineX,
                 std::ofstream& report) {
    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        std::cerr << "[HATA] Video acilamadi: " << videoPath << "\n";
        return -1;
    }

    int width  = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (fps <= 1.0) fps = 25.0;

    const std::string outVideoPath = outDir + "/gorev4_" + tag + "_sayim.mp4";
    cv::VideoWriter writer(outVideoPath,
                           cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
                           fps, cv::Size(width, height));

    std::vector<Track> tracks;
    int nextId = 1;
    int totalCount = 0;
    int frameIdx = 0;
    const float maxDist = 55.0f;

    cv::Mat frame, gray, previewFrame;
    while (cap.read(frame)) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        auto boxes = detectParts(gray, tmpl, scoreThresh, 0.35f);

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

                // x = 480 cizgisini soldan saga gecis kontrolu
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

        // Gorsellestirme
        cv::line(frame, cv::Point(lineX, 0), cv::Point(lineX, height),
                 cv::Scalar(0, 220, 255), 2);
        for (const auto& b : boxes) {
            cv::rectangle(frame, b, cv::Scalar(0, 210, 0), 2);
        }
        for (const auto& t : tracks) {
            if (t.missed == 0) {
                cv::Scalar c = t.counted ? cv::Scalar(255, 160, 0) : cv::Scalar(0, 255, 0);
                cv::circle(frame, t.currCenter, 4, c, -1);
                cv::putText(frame, "#" + std::to_string(t.id),
                            cv::Point(cvRound(t.currCenter.x) + 6, cvRound(t.currCenter.y) - 6),
                            cv::FONT_HERSHEY_SIMPLEX, 0.45, c, 1);
            }
        }

        cv::rectangle(frame, cv::Rect(10, 10, 340, 44), cv::Scalar(18, 18, 22), -1);
        std::ostringstream hud;
        hud << tag << " | Sayac: " << totalCount << " | Esik: " << std::fixed << std::setprecision(2) << scoreThresh;
        cv::putText(frame, hud.str(), cv::Point(20, 39),
                    cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(255, 255, 255), 2);

        if (writer.isOpened()) writer.write(frame);
        if (frameIdx == 60 || (previewFrame.empty() && !boxes.empty())) {
            previewFrame = frame.clone();
        }
        ++frameIdx;
    }

    if (!previewFrame.empty()) {
        cv::imwrite(outDir + "/gorev4_" + tag + "_ornek_kare.png", previewFrame);
    }

    std::string gtRaw = readFileText(jsonPath);
    std::cout << "[" << tag << "] kare=" << frameIdx
              << " | bulunan sayim=" << totalCount
              << " | JSON boyutu=" << gtRaw.size() << "B\n";

    report << "=== " << tag << " ===\n";
    report << "Kare sayisi: " << frameIdx << " | x=" << lineX << " esik=" << scoreThresh << "\n";
    report << "Bulunan toplam sayim: " << totalCount << "\n";
    report << "Dogru cevap JSON icerigi:\n" << gtRaw << "\n\n";
    return totalCount;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dataDir = (argc >= 2) ? argv[1] : "/content/tm_data";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w12_gorev4_out";

    cv::Mat tmpl = cv::imread(dataDir + "/sablon_konveyor.png", cv::IMREAD_GRAYSCALE);
    if (tmpl.empty()) {
        std::cerr << "[HATA] sablon_konveyor.png okunamadi.\n";
        return 1;
    }

    std::ofstream report(outDir + "/gorev4_sayim_raporu.txt");
    processVideo("konveyor_kolay",
                 dataDir + "/konveyor_kolay.mp4",
                 dataDir + "/konveyor_kolay_dogru_cevap.json",
                 tmpl, outDir, 0.70f, 480, report);

    processVideo("konveyor_zor",
                 dataDir + "/konveyor_zor.mp4",
                 dataDir + "/konveyor_zor_dogru_cevap.json",
                 tmpl, outDir, 0.70f, 480, report);

    report.close();
    return 0;
}
