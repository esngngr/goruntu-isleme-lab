# Hafta 7 - Görev 9: Ters DFT (IDFT) Geri Dönüşümü ve Benzerlik Metrikleri Raporu

## 1. Ters DFT (IDFT) ile Görüntü Geri Kazanımı ve ZNCC Değerlendirmesi
- Gürültü eklenmiş bir görüntüye doğrudan filtre uygulanmadan Ters DFT (IDFT) uygulanırsa matematiksel olarak gürültülü görüntünün kendisi geri elde edilir.
- Orijinal görüntüye yaklaşabilmek için 2D DFT spektrumunda yüksek frekanslı gürültü bileşenleri alçak geçiren ve genlik eşiklemeli filtre ile bastırılmış, ardından **2D Ters DFT (IDFT)** uygulanmıştır.
- **ZNCC (Zero Mean Normalized Cross Correlation)** skoru $[-1, +1]$ aralığındadır; $+1.0$ tam yapısal uyumu gösterir. Filtreli IDFT sonrası her iki gürültü türünde de ZNCC skoru gürültülü duruma kıyasla belirgin şekilde yükselir.

## 2. İki Piksel Matrisinin Yakınlığını Ölçen Metrikler ve Karşılaştırması

| Metrik | Formül / Yaklaşım | Aralık | Avantajları | Dezavantajları |
| :--- | :--- | :--- | :--- | :--- |
| **ZNCC** (Zero Mean Normalized Cross Correlation) | Ortalaması sıfırlanmış iki matrisin iç çarpımının standart sapmalar çarpımına oranı | $[-1, +1]$ | Parlaklık kayması (DC ofset) ve doğrusal kontrast değişimlerinden etkilenmez; yapısal korelasyonu net ölçer. | Yerel geometrik bozulmalara ve dönmelere duyarlıdır; hesaplama maliyeti SAD/MSE'den yüksektir. |
| **MSE / RMSE** (Mean / Root Mean Squared Error) | Piksel farklarının karelerinin ortalaması (ve karekökü) | $[0, \infty)$ | Hesaplaması çok hızlıdır, türevlenebilir ve optimizasyon problemlerinde standarttır. | Tek bir parlaklık kaymasında bile hata büyür; insan görsel algısıyla (yapısal bozulmayla) uyumu zayıftır. |
| **MAE / SAD** (Mean Absolute Error / Sum of Absolute Differences) | Piksel farklarının mutlak değerlerinin ortalaması/toplamı | $[0, \infty)$ | Aşırı uç değerlere (Salt & Pepper gibi) karşı MSE'ye kıyasla daha dayanıklıdır ve donanımda çok hızlıdır. | Parlaklık ve kontrast değişimlerine karşı değişmez değildir; küçük kaymalarda yüksek hata verebilir. |
| **PSNR** (Peak Signal-to-Noise Ratio) | Maksimum piksel değerinin ($255^2$) MSE'ye oranının logaritmik ($10\log_{10}$) ifadesi | $[0, \infty)\text{ dB}$ | Görüntü sıkıştırma ve gürültü giderme literatüründe evrensel kıyaslama birimidir. | MSE tabanlı olduğu için aynı PSNR değerine sahip iki görüntü algısal olarak çok farklı kalitede olabilir. |
| **SSIM** (Structural Similarity Index) | Yerel pencerelerde parlaklık, kontrast ve yapı bileşenlerinin birleşik ölçümü | $[-1, +1]$ | İnsan görsel sistemine (HVS) en yakın algısal kalite ölçütüdür; kenar ve doku kayıplarını yakalar. | Pencere boyutu ve Gauss ağırlıklarına bağlıdır; piksel bazlı basit fark metriklerine göre daha yavaş hesaplanır. |
