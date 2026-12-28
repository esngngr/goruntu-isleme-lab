# Hafta 10 - Ev Odevi (Seyrek / Sparse Stereo)

## Hiz ve Dogruluk Kiyaslamasi (Seyrek vs Yogun)
- **Hiz:** Seyrek stereo yalnızca Canny kenar piksellerinde maliyet aradigi icin yogun (dense) blok eslestirmeye gore cok daha hizlidir.
- **Dogruluk ve Kapsama:** Kenarlarda konumsal netligi iyidir ve yanlis eslesme riski azalir; ancak duz/dokusu az yuzeylerde (duvar, masa, zemin) derinlik uretmez. Yogun stereo tam sahne haritasi verir fakat hesap maliyeti ve okluzyon/gurultu etkisi daha yuksektir.
