# OpenCV Canny Kenar Tespiti ile Diğer Algoritmaların Kıyaslaması

Bu raporda OpenCV `cv::Canny` çıktısı; Prewitt, Sobel, 3x3 Laplacian ve 7x7 LoG yöntemleriyle çalışma zamanı ve kenar doğruluğu bakımından karşılaştırılmıştır.

## Kenar Doğruluğu ve Çıktı Kalitesi

* **OpenCV Canny:** Gradyan büyüklüğü üzerinde non-maximum suppression ve çift eşikli (hysteresis) bağlantılama uyguladığı için kalın ve çift çizgili yanıtlar yerine tek pikselli, daha temiz ve sürekliliği korunan kenar hatları üretir.
* **Sobel ve Prewitt:** Doğrudan gradyan büyüklüğü veya yönlü türev gösterdiğinden kenar çizgileri daha kalın ve doku kaynaklı yan tepkiler eşiklenmemiş halde daha belirgindir.
* **3x3 Laplacian ve 7x7 LoG:** İkinci türev tabanlı olduklarından geçiş noktalarında daha ince/seçici tepki verirler; ancak yön bilgisi veya kenar inceliği/bağlantılama adımları Canny kadar net ayrışmış kontur üretmez.

## Çalışma Zamanı Değerlendirmesi

* 3x3 çekirdekli operatörler (Prewitt, Sobel, Laplacian) küçük pencere boyutu ve paralel satır işleme sayesinde düşük gecikmeyle çalışır.
* 7x7 LoG çekirdeği pencere başına 49 çarpma-toplama yaptığı için 3x3 yöntemlere kıyasla daha fazla işlem süresi gerektirir.
* OpenCV `cv::Canny`, Gauss yumuşatma, gradyan, NMS ve eşikleme adımlarını optimize edilmiş kütüphane rutinleriyle bir arada yürütür; çalışma süresi seçilen yumuşatma çekirdeği ve görüntü boyutuna göre değişiklik gösterir.

## Özet

Net, ince ve gürültüden arındırılmış kenar konturları istendiğinde Canny öne çıkarken; temel gradyan veya ikinci türev davranışının doğrudan incelenmesi gereken durumlarda Sobel, Prewitt, Laplacian ve LoG referans olarak kullanılır.
