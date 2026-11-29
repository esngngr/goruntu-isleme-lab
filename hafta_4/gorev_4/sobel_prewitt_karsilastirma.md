# Prewitt ve Sobel Karşılaştırması

Bu çalışmada hafif Gauss yumuşatma sonrasında 3x3 Prewitt ve 3x3 Sobel filtreleriyle elde edilen kenar tespit sonuçları incelenmiştir. Görseldeki yatay ve dikey çizgiler ile yüzey dokusu, iki yaklaşımın davranış farkını net biçimde gösterir.

## Çekirdek Yapısı

Her iki operatör de parlaklık değişimlerini yatay ($G_x$) ve dikey ($G_y$) yönlerde birinci türev mantığıyla hesaplar. Temel fark çekirdek içindeki ağırlıklardadır.

Prewitt çekirdeklerinde satır veya sütun elemanları eşit ağırlığa (1) sahiptir:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}, \quad G_y = \begin{bmatrix} -1 & -1 & -1 \\ 0 & 0 & 0 \\ 1 & 1 & 1 \end{bmatrix}$$

Sobel çekirdeklerinde ise orta satır veya orta sütundaki elemanlar 2 katsayısıyla ağırlıklandırılır:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}, \quad G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$$

## Gözlemler

* Yatay ve dikey geçişlerde Sobel, merkezdeki 2 ağırlığı sayesinde ana hatları daha belirgin ve dolgun verir.
* Prewitt eşit ağırlıklı yapısıyla daha sade ve düz bir tepki üretir; ince geçişlerde Sobel kadar belirgin bir vurgu oluşturmaz.
* Ön Gauss yumuşatma her iki yöntemde de ani piksel değişimlerini azaltır; ortadaki ağırlıklandırma sayesinde Sobel yüzey dokusuna karşı daha dengeli bir sonuç verir.

## Özet

Aynı boyutlu (3x3) çekirdekler kullanıldığı için çalışma süreleri birbirine çok yakındır. Sade bir birinci türev çıktısı için Prewitt, kenarların daha net seçildiği ve gürültüye karşı daha dengeli bir sonuç için Sobel tercih edilebilir.
