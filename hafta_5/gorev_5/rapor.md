# Güvenlik X-Ray Görüntülerinde Gri Dönüşüm ve Sahte Renklendirme (JET)

Bu çalışmada güvenlik tarama görüntülerine ITU-R BT.601 ağırlıklandırmasıyla (`0.299 * R + 0.587 * G + 0.114 * B`) manuel gri dönüşüm uygulanmış, ardından `cv::COLORMAP_JET` renk haritası ile renklendirilip orijinal görüntü ile yan yana (`test1_results.png` – `test5_results.png`) kaydedilmiştir.

## Neden JET Renk Paleti Seçildi?

* `JET` paleti düşük yoğunluklu (koyu) bölgeleri mavi/camgöbeği, orta yoğunlukları yeşil/sarı ve yüksek yoğunluklu bölgeleri turuncu/kırmızı tonlarla ayırarak güvenlik operatörünün malzeme yoğunluk geçişlerini hızlı seçmesini sağlar.
* Tek bir gri kanalda birbirine yakın duran parlaklık tonlarının ayırt edilmesi zorlaşırken, geniş renk skalası yoğunluk farklarını görsel olarak belirginleştirir.

## Orijinal Renkli Görüntü ile Üretilen Görüntü Arasındaki Farklar

* Sol paneldeki orijinal görüntü ham renk/ton dağılımını korurken, sağ paneldeki görüntü önce tek kanallı gri parlaklık değerine indirgenir ve ardından yoğunluk seviyesine göre `JET` renk haritasıyla yeniden boyanır.
* Bu nedenle renkler doğal/orijinal görünümden çıkar; ancak yoğunluk kademeleri ve kontrast geçişleri operatör açısından daha okunaklı hale gelir.
