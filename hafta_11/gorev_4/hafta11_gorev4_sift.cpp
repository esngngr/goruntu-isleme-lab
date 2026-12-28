#include <iostream>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

int main(int argc, char** argv) {
    const char* path = (argc >= 2) ? argv[1] : "/content/girdi.jpg";
    cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "[HATA] Gorsel okunamadi: " << path << "\n";
        return 1;
    }

    auto sift = cv::SIFT::create(0, 3, 0.04, 10.0, 1.6);
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    sift->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);

    cv::Mat outBasic, outRich;
    cv::drawKeypoints(gray, keypoints, outBasic,
                      cv::Scalar(0, 220, 255),
                      cv::DrawMatchesFlags::DEFAULT);
    cv::drawKeypoints(gray, keypoints, outRich,
                      cv::Scalar::all(-1),
                      cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    cv::Mat grayBGR, grid;
    cv::cvtColor(gray, grayBGR, cv::COLOR_GRAY2BGR);

    int targetH = 380;
    auto resizeKeep = [&](const cv::Mat& src) {
        double scale = static_cast<double>(targetH) / src.rows;
        cv::Mat dst;
        cv::resize(src, dst, cv::Size(cvRound(src.cols * scale), targetH));
        return dst;
    };

    cv::hconcat(std::vector<cv::Mat>{
        resizeKeep(grayBGR),
        resizeKeep(outBasic),
        resizeKeep(outRich)
    }, grid);

    cv::imwrite("/content/w11_gorev4_out/gorev4_sift_temel.png", outBasic);
    cv::imwrite("/content/w11_gorev4_out/gorev4_sift_zengin.png", outRich);
    cv::imwrite("/content/w11_gorev4_out/gorev4_karsilastirma.png", grid);

    std::cout << "[Gorev 4] SIFT tamam (boyut=" << gray.cols << "x" << gray.rows
              << ", keypoint=" << keypoints.size()
              << ", descriptor=" << descriptors.rows << "x" << descriptors.cols << ")\n";
    return 0;
}
