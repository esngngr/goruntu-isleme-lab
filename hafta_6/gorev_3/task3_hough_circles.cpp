#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static cv::Mat createSyntheticCirclesInput() {
    cv::Mat img(512, 512, CV_8UC3, cv::Scalar(240, 240, 240));

    // Farkli konum ve yaricaplarda belirgin cemberler
    cv::circle(img, cv::Point(150, 150), 65, cv::Scalar(25, 25, 25), 4, cv::LINE_AA);
    cv::circle(img, cv::Point(360, 160), 48, cv::Scalar(35, 35, 35), 4, cv::LINE_AA);
    cv::circle(img, cv::Point(256, 340), 85, cv::Scalar(20, 20, 20), 5, cv::LINE_AA);
    cv::circle(img, cv::Point(125, 380), 36, cv::Scalar(40, 40, 40), 3, cv::LINE_AA);
    cv::circle(img, cv::Point(400, 370), 55, cv::Scalar(30, 30, 30), 4, cv::LINE_AA);

    return img;
}

int main() {
    const std::string input_path = "/content/task3_circles_input.png";
    cv::Mat src = createSyntheticCirclesInput();
    cv::imwrite(input_path, src);

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // 1. Canny ile kenar bulma
    cv::Mat edges;
    cv::Canny(gray, edges, 60.0, 160.0, 3);

    // 2. Kenar resmini median filtreden gecirme (3x3)
    cv::Mat edges_median;
    cv::medianBlur(edges, edges_median, 3);

    // 3. OpenCV HoughCircles ile cember tespiti
    // Kenar goruntusu uzerinde de calisabilmesi icin hafif yumusatma ile dengeli parametreler
    cv::Mat hough_input;
    cv::GaussianBlur(edges_median, hough_input, cv::Size(5, 5), 1.2);

    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(
        hough_input,
        circles,
        cv::HOUGH_GRADIENT,
        1.0,                 // dp: akümülatör çözünürlüğü
        35.0,                // minDist: tespit edilen merkezler arası minimum mesafe
        120.0,               // param1: iç Canny üst eşiği
        22.0,                // param2: merkez birikim eşiği (düşük değer daha fazla çember yakalar)
        15,                  // minRadius
        130                  // maxRadius
    );

    // 4. Bulunan cemberleri orijinal resim uzerine farkli renkle (yesil/camgobegi + merkez noktasi) cizme
    cv::Mat detected_img = src.clone();
    for (size_t i = 0; i < circles.size(); ++i) {
        cv::Point center(cvRound(circles[i][0]), cvRound(circles[i][1]));
        int radius = cvRound(circles[i][2]);

        // Cember cevresi: parlak yesil (0, 220, 0)
        cv::circle(detected_img, center, radius, cv::Scalar(0, 220, 0), 2, cv::LINE_AA);
        // Cember merkezi: kirmizi nokta (0, 0, 255)
        cv::circle(detected_img, center, 4, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
    }

    // 5. 3'lu karsilastirma paneli
    int w = src.cols, h = src.rows;
    cv::Mat edges_bgr, median_bgr;
    cv::cvtColor(edges, edges_bgr, cv::COLOR_GRAY2BGR);
    cv::cvtColor(edges_median, median_bgr, cv::COLOR_GRAY2BGR);

    cv::Mat panel(h, w * 3, CV_8UC3);
    edges_bgr.copyTo(panel(cv::Rect(0, 0, w, h)));
    median_bgr.copyTo(panel(cv::Rect(w, 0, w, h)));
    detected_img.copyTo(panel(cv::Rect(w * 2, 0, w, h)));

    cv::putText(panel, "1. Canny Kenarlar", cv::Point(15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    cv::putText(panel, "2. Median Filtre", cv::Point(w + 15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);
    cv::putText(panel, "3. HoughCircles (Yesil)", cv::Point(w * 2 + 15, 32),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 180, 0), 2);

    cv::imwrite("/content/task3_canny.png", edges);
    cv::imwrite("/content/task3_median_edges.png", edges_median);
    cv::imwrite("/content/task3_detected_circles.png", detected_img);
    cv::imwrite("/content/task3_hough_circles_results.png", panel);

    std::cout << "==================================================\n";
    std::cout << "Goruntu Boyutu       : " << w << "x" << h << "\n";
    std::cout << "Bulunan Cember Sayisi: " << circles.size() << "\n";
    for (size_t i = 0; i < circles.size(); ++i) {
        std::cout << "  Cember " << (i + 1)
                  << " -> Merkez: (" << cvRound(circles[i][0]) << ", " << cvRound(circles[i][1]) << ")"
                  << ", Yaricap: " << cvRound(circles[i][2]) << "\n";
    }
    std::cout << "==================================================\n";
    return 0;
}
