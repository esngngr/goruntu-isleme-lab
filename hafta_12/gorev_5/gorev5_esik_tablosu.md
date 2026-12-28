# Hafta 12 - Gorev 5: Esik ve Sablon Analizi (`konveyor_zor.mp4`)

| Esik | Sayim (x=480) | Kare Basi Maks. Tespit | Yorum |
| :---: | :---: | :---: | :--- |
| 0.5 | 21 | 8 | Dusuk esik: kare pul/somun ve yanlis pozitif riski |
| 0.6 | 18 | 8 | Dusuk esik: kare pul/somun ve yanlis pozitif riski |
| 0.7 | 18 | 8 | Dengeli bolge |
| 0.8 | 14 | 7 | Yuksek esik: gercek parcalar kacmaya baslayabilir |
| 0.9 | 10 | 5 | Yuksek esik: gercek parcalar kacmaya baslayabilir |

## Fikstur Sablonu Testi (`sablon_parca.png` @ 0.70)
- Sayim: **8** (kare basi maks. kutu: 4)
- Neden sahneden kirpilmali: Sablon boyutu, arka plan dokusu, kamera acisi ve isik kosullari arandigi sahneyle uyusmadiginda korelasyon skoru bozulur; ya sahte eslesme ya da tamamen kacirma olur.

## Dogru Cevap JSON Ozeti
```json
{
 "video": "konveyor_zor.mp4",
 "boyut": [
  960,
  540
 ],
 "fps": 30,
 "kare_sayisi": 600,
 "bant_hizi_px_kare": 6,
 "sayim_cizgisi_x": 480,
 "cizgiyi_gecen_hedef_parca": 14,
 "cizgiyi_gecen_diger_parca": 7,
 "gecisler": [
  {
   "kare": 113,
   "tur": "hedef"
  },
  {
   "kare": 125,
   "tur": "hedef"
  },
  {
   "kare": 138,
   "tur": "square"
  },
  {
   "kare": 164,
   "tur": "hedef"
  },
  {
   "kare": 192,
   "tur": "hedef"
  },
  {
   "kare": 209,
   "tur": "hedef"
  },
  {
   "kare": 242,
   "tur": "hedef"
  },
  {
   "kare": 261,
   "tur": "hedef"
  },
  {
   "kare": 292,
   "tur":
```
