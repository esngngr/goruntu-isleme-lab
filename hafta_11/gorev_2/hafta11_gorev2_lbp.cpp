#include <algorithm>
#include <array>
#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc, char** argv) {
    const char* path = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << path << "\n";
        return 1;
    }

    cv::Mat padded;
    cv::copyMakeBorder(gray, padded, 1, 1, 1, 1, cv::BORDER_REFLECT_101);

    // Saat yonunde 8 komsu ofsetleri (0..7)
    static constexpr std::array<std::pair<int, int>, 8> offsets = {{
        {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
        {1, 1},   {1, 0},  {1, -1}, {0, -1}
    }};

    cv::Mat lbp(gray.size(), CV_8U, cv::Scalar(0));
    std::array<int, 256> hist{};

    for (int y = 0; y < gray.rows; ++y) {
        uchar* outRow = lbp.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            uchar center = padded.at<uchar>(y + 1, x + 1);
            uchar code = 0;
            for (int i = 0; i < 8; ++i) {
                uchar nb = padded.at<uchar>(y + 1 + offsets[i].first,
                                           x + 1 + offsets[i].second);
                if (nb >= center) {
                    code |= static_cast<uchar>(1U << i);
                }
            }
            outRow[x] = code;
            ++hist[code];
        }
    }

    // 256-bin LBP histogram grafigi
    const int hW = 512, hH = 260, pad = 20;
    cv::Mat histImg(hH, hW, CV_8UC3, cv::Scalar(24, 24, 28));
    int maxVal = *std::max_element(hist.begin(), hist.end());
    if (maxVal < 1) maxVal = 1;

    double barW = static_cast<double>(hW - 2 * pad) / 256.0;
    for (int b = 0; b < 256; ++b) {
        int barH = static_cast<int>((static_cast<double>(hist[b]) / maxVal) * (hH - 2 * pad));
        int x0 = pad + static_cast<int>(b * barW);
        int x1 = std::max(x0 + 1, pad + static_cast<int>((b + 1) * barW));
        cv::rectangle(histImg,
                      cv::Point(x0, hH - pad - barH),
                      cv::Point(x1, hH - pad),
                      cv::Scalar(90, 210, 255), -1);
    }

    cv::Mat lbpColored;
    cv::applyColorMap(lbp, lbpColored, cv::COLORMAP_JET);

    cv::Mat grayBGR, lbpBGR, panelTop, canvas;
    cv::cvtColor(gray, grayBGR, cv::COLOR_GRAY2BGR);
    cv::cvtColor(lbp, lbpBGR, cv::COLOR_GRAY2BGR);

    cv::resize(grayBGR, grayBGR, cv::Size(400, 300));
    cv::resize(lbpBGR, lbpBGR, cv::Size(400, 300));
    cv::resize(lbpColored, lbpColored, cv::Size(400, 300));
    cv::hconcat(std::vector<cv::Mat>{grayBGR, lbpBGR, lbpColored}, panelTop);

    cv::Mat histResized;
    cv::resize(histImg, histResized, cv::Size(panelTop.cols, 260));
    cv::vconcat(panelTop, histResized, canvas);

    cv::imwrite("/content/w11_gorev2_out/gorev2_lbp_harita.png", lbp);
    cv::imwrite("/content/w11_gorev2_out/gorev2_lbp_renkli.png", lbpColored);
    cv::imwrite("/content/w11_gorev2_out/gorev2_lbp_histogram.png", histImg);
    cv::imwrite("/content/w11_gorev2_out/gorev2_karsilastirma.png", canvas);

    std::cout << "[Gorev 2] LBP tamam (" << gray.cols << "x" << gray.rows << ")\n";
    return 0;
}
