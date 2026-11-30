# Hafta 9 - 1. Görev: Görüntü İşlemede Kullanılan Renk Uzayları

## 1. Renk Uzaylarının İncelenmesi
- **Grayscale (Gri Tonlama):** Yalnızca parlaklık/yoğunluk değerini tek kanalda saklar. Renk ayrımı yapmaz; bellek ve işlem maliyeti çok düşüktür.
- **RGB / BGR:** Kırmızı, Yeşil ve Mavi (veya ters sırayla BGR) kanallarından oluşur. Ekran ve kamera donanımının doğal formatıdır; ancak parlaklık ve renk bilgisi aynı kanallarda birleşir.
- **HSV (Hue, Saturation, Value):** Rengi ton, doygunluk ve değer bileşenlerine ayırır. Renk eşiklemede sezgiseldir; fakat H açısının dairesel yapısı ve düşük doygunluk/parlaklıkta kararsızlaşması dezavantajdır.
- **HSI (Hue, Saturation, Intensity):** Yoğunluğu (I) renk tonu ve doygunluktan ayırır; düşük doygunluklu bölgelerde açısal dönüşüm hassasiyeti düşebilir.
- **YUV / YCbCr:** Parlaklık (Y) ile krominans (U, V veya Cb, Cr) bileşenlerini ayırır. Özellikle **YCbCr**, ten rengi tonlarının Cb-Cr düzleminde nispeten tutarlı bir küme oluşturması nedeniyle ten tespiti ve video işleme uygulamalarında öne çıkar.
- **CIE Lab (L*, a*, b*):** Algısal olarak düzgün bir uzaydır; iki renk arasındaki sayısal fark insan gözünün algısına daha yakındır, ancak dönüşüm maliyeti daha yüksektir.

## 2. Karşılaştırma Özeti
| Renk Uzayı | Avantajları | Dezavantajları | Tercih Edildiği Alanlar |
| :--- | :--- | :--- | :--- |
| **Grayscale** | Hızlı ve düşük bellek tüketimli | Renk bilgisi yok | Kenar/kontur bulma, morfoloji, şablon eşleme |
| **RGB / BGR** | Dönüşüm maliyeti yok, standart giriş | Işık ve gölge değişimlerine hassas | Görüntü okuma/yazma, temel piksel işlemleri |
| **HSV** | Ton ve parlaklığın kısmi ayrımı | Dairesel H sınırı, düşük S/V gürültüsü | Renk tabanlı nesne tespiti ve maskeleme |
| **HSI** | Yoğunluk ve kromatik bileşen ayrımı | Düşük doygunlukta gürültü artışı | Renk bölütlenmesi ve aydınlatma analizi |
| **YUV / YCbCr** | Parlaklık-krominans ayrımı, ten kümesi | Dönüşüm adımı gerekir | İnsan teni tespiti, video işleme |
| **CIE Lab** | Yüksek algısal düzgünlük | Daha ağır dönüşüm hesabı | Renk farkı ölçümü, kalite kontrol |
