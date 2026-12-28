# Hafta 10 - Gorev 1 (StereoBM ve StereoSGBM)

## Renklerin Anlami
- **Sicak tonlar (kirmizi, turuncu, sari):** Yuksek disparity (yatay piksel kaymasi), yani kameraya daha yakin yuzeyler.
- **Soguk tonlar (mavi, camgobegi/mor):** Dusuk disparity, yani kameradan daha uzak bolgeler.
- **Siyah alanlar:** Gecersiz veya guvenilir eslesme bulunamayan pikseller (okluzyon, dokusuz alanlar veya elenen eslesmeler).

## Gercek Bir Derinlik Olcumu Sagliyor mu?
Hayir. Dogrudan piksel cinsinden yatay fark (disparity) haritasi uretir. Metrik derinlik (Z = (f * B) / d) icin odak uzakligi (f), taban cizgisi (B) ve kalibrasyon/rektifikasyon bilgisi gerekir.
