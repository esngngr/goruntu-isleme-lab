# 3x3 Laplacian ile Sobel ve Prewitt Karşılaştırması

Bu dokümanda hafif Gauss yumuşatma sonrasında uygulanan 3x3 Laplacian kenar tespiti ile birinci türev tabanlı Sobel ve Prewitt sonuçları karşılaştırılmıştır.

## Yöntem Farkı

Sobel ve Prewitt operatörleri birinci türev mantığıyla çalışır ve yatay ($G_x$) ile dikey ($G_y$) yönlü gradyanları ayrı ayrı hesaplar; bu sayede kenar yönü hakkında bilgi verir. Laplacian ise tek bir çekirdekle ikinci türevi hesaplar ve yön ayrımı yapmadan tüm yönlerdeki ani yoğunluk değişimlerine tek seferde tepki verir:

$$L = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$

## Gözlemler

* **Kenar inceliği ve yön bilgisi:** Laplacian ikinci türev aldığı için ince kenar hatlarını daha dar ve keskin verir; ancak yönlü (yatay/dikey) ayrımı doğrudan sunmaz. Sobel ve Prewitt ise yatay ve dikey hatları ayrı ayrı öne çıkarır.
* **Gürültü ve doku duyarlılığı:** İkinci türev doğası gereği gürültü ve yüzey dokusuna karşı birinci türevden daha hassastır. Bu nedenle ön Gauss yumuşatma olmadan yüksek frekanslı pikselleri daha fazla büyütür.
* **Sobel ve Prewitt ile kıyas:** Sobel merkez ağırlığı sayesinde daha dengeli bir gradyan verirken, Prewitt eşit ağırlıklı ve daha sade bir tepki üretir; Laplacian ise çift kenar tepkisi ve ince çizgi vurgusuyla ayrılır.

## Özet

Yönlü gradyan ve kenar kalınlığı istendiğinde Sobel veya Prewitt, tüm yönlerdeki ani geçişlerin tek çekirdekle ve daha ince çizgilerle yakalanması istendiğinde ise Gauss yumuşatma destekli Laplacian tercih edilebilir.
