# 7x7 LoG ile Gauss Filtreli ve Filtresiz Kenar Tespiti Karşılaştırması

Bu raporda 7x7 boyutunda oluşturulan Laplacian of Gaussian (LoG) çekirdeği ile elde edilen kenar tespit sonuçları, Gauss filtresinden geçirilmiş ve geçirilmemiş diğer kenar filtrelerinin çıktılarıyla karşılaştırılmıştır.

## Yöntemlerin Davranışı

* **7x7 LoG:** Gauss yumuşatma ile Laplacian ikinci türevini tek bir çekirdekte birleştirir. 7x7 pencere genişliği ve yumuşatma etkisi sayesinde ince yüzey pütürlerini bastırırken ana kenar geçişlerini daha dengeli yakalar; ancak pencere boyutu büyüdüğü için 3x3 çekirdeklere göre daha fazla çarpma-toplama işlemi gerektirir.
* **Gauss ön filtreli kenar filtreleri (Prewitt, Sobel, 3x3 Laplacian):** Yumuşatma adımından sonra çalıştıkları için gürültü ve yüzey dokusunun ürettiği sahte tepkiler azalır; ana kenar hatları daha okunaklı hale gelir.
* **Gauss ön filtresiz kenar filtreleri:** Yumuşatma yapılmadan doğrudan türev alındığında yüksek frekanslı değişimler ve ince doku detayları daha fazla öne çıkar; bu da kenar haritasında daha yoğun ve kırıklı bir görünüm oluşturur.

## Özet

7x7 LoG, yumuşatma ve türev etkisini bir arada sunarak özellikle doku içeren görüntülerde daha sakin ve seçici bir kenar yanıtı verir; buna karşılık 3x3 operatörler daha düşük pencere maliyetiyle daha hızlı çalışır.
