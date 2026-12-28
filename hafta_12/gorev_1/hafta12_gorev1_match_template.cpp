#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

namespace {

struct MethodSpec {
    std::string name;
    int mode;
    bool useMin;
    cv::Scalar color;
};

}  // namespace

int main(int argc, char** argv) {
    const std::string dataDir = (argc >= 2) ? argv[1] : "/content/tm_data";
    const std::string outDir  = (argc >= 3) ? argv[2] : "/content/w12_gorev1_out";

    const std::string imgPath  = dataDir + "/fikstur_A.png";
    const std::string tmplPath = dataDir + "/sablon_parca.png";

    cv::Mat img  = cv::imread(imgPath, cv::IMREAD_GRAYSCALE);
    cv::Mat tmpl = cv::imread(tmplPath, cv::IMREAD_GRAYSCALE);
    if (img.empty() || tmpl.empty()) {
        std::cerr << "[HATA] fikstur_A.png veya sablon_parca.png okunamadi.\n";
        return 1;
    }

    const int tw = tmpl.cols;
    const int th = tmpl.rows;

    const std::vector<MethodSpec> methods = {
        {"SQDIFF",   cv::TM_SQDIFF,          true,  cv::Scalar(0, 0, 255)},
        {"SQDIFF_N", cv::TM_SQDIFF_NORMED,   true,  cv::Scalar(0, 140, 255)},
        {"CCORR",    cv::TM_CCORR,           false, cv::Scalar(0, 220, 255)},
        {"CCORR_N",  cv::TM_CCORR_NORMED,    false, cv::Scalar(0, 200, 0)},
        {"CCOEFF",   cv::TM_CCOEFF,          false, cv::Scalar(255, 160, 0)},
        {"CCOEFF_N", cv::TM_CCOEFF_NORMED,   false, cv::Scalar(255, 0, 200)},
    };

    std::vector<cv::Mat> panels;
    panels.reserve(methods.size());

    cv::Mat visAll;
    cv::cvtColor(img, visAll, cv::COLOR_GRAY2BGR);

    std::ofstream report(outDir + "/gorev1_rapor.txt");
    report << "Sablon: " << tw << "x" << th
           << " | Fikstur A: " << img.cols << "x" << img.rows << "\n";

    std::cout << "Sablon: " << tw << "x" << th
              << " | Fikstur A: " << img.cols << "x" << img.rows << "\n";

    for (const auto& m : methods) {
        cv::Mat res;
        cv::matchTemplate(img, tmpl, res, m.mode);

        double minVal = 0.0, maxVal = 0.0;
        cv::Point minLoc, maxLoc;
        cv::minMaxLoc(res, &minVal, &maxVal, &minLoc, &maxLoc);

        const double score  = m.useMin ? minVal : maxVal;
        const cv::Point loc = m.useMin ? minLoc : maxLoc;

        cv::Mat norm, heat;
        cv::normalize(res, norm, 0.0, 255.0, cv::NORM_MINMAX, CV_8U);
        cv::applyColorMap(norm, heat, cv::COLORMAP_JET);
        cv::resize(heat, heat, cv::Size(300, 220));

        cv::rectangle(heat, cv::Rect(0, 0, 300, 28), cv::Scalar(20, 20, 24), -1);
        std::ostringstream title;
        title << m.name << ": " << std::fixed << std::setprecision(3) << score;
        cv::putText(heat, title.str(), cv::Point(8, 19),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1);
        panels.push_back(heat);

        cv::Rect box(loc.x, loc.y, tw, th);
        cv::rectangle(visAll, box, m.color, 2);
        cv::putText(visAll, m.name,
                    cv::Point(loc.x, std::max(15, loc.y - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, m.color, 1);

        std::ostringstream line;
        line << std::left << std::setw(10) << m.name
             << " -> skor=" << std::fixed << std::setprecision(4) << score
             << ", konum=(" << loc.x << ", " << loc.y << ")";
        std::cout << line.str() << "\n";
        report << line.str() << "\n";
    }

    cv::Mat skorYanYana;
    cv::hconcat(panels, skorYanYana);

    cv::imwrite(outDir + "/gorev1_6_skor_haritasi.png", skorYanYana);
    cv::imwrite(outDir + "/gorev1_tespitler.png", visAll);
    report.close();

    return 0;
}
