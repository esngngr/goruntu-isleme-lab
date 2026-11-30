# Sıfırdan Hough Line Dönüşümü ve Oylama Matrisi İncelemesi

Bu çalışmada sentetik doğru görüntüsü (`task2_hough_lines_input.png`) üzerinde $\sin(\theta)$ ve $\cos(\theta)$ değerleri $0^\circ\text{–}179^\circ$ aralığı için baştan hesaplanıp bellekte tutulmuş, kenar pikselleri üzerinden 2 boyutlu oylama matrisi oluşturulmuş ve görüntü olarak kaydedilmiştir.

## Oylama Matrisi İncelemesi

* Aynı doğru üzerindeki kenar noktalarının sinüzoidleri oylama matrisinde ortak $(\rho, \theta)$ hücresinde kesişerek belirgin tepe noktaları oluşturur.
* Eşik değerini aşan yerel maksimum noktaları seçilerek bulunan doğrular orijinal görüntü üzerinde kırmızı çizgilerle gösterilmiştir.
