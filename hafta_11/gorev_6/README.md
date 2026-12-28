# Hafta 11 - Oznitelik Cikarimi Karsilastirma Raporu (Gorev 6)

Girdi goruntusu: `girdi.jpg` (Gorev 1-5 ciktilariyla eslestirilmis teorik degerlendirme).

| Yontem | Temel Yaklasim | Tanimlayici Tipi | Avantajlari | Dezavantajlari |
| :--- | :--- | :--- | :--- | :--- |
| FAST | Dairesel piksel halkasinda ardisik parlaklik farki | Dedektor (keypoint) | Cok hizli, gercek zamanliya uygun | Olcek/yonelim yok, gurultuye duyarli |
| BRIEF | Duzeltilmis yamada ikili nokta karsilastirmasi | Ikili (Hamming) | Dusuk bellek, hizli eslestirme | Donmeye ve buyuk olcek farkina dayaniksiz |
| ORB | Yonlendirilmis FAST + dondurulmus BRIEF | Ikili (32 bayt) | Ucretsiz, hizli, donmeye kismen dayanikli | Agir perspektif/olcekte SIFT kadar kararli degil |
| HOG | Hucre bazli gradyan yonelim histogramlari | Kayan nokta vektoru | Sekil/kenar yapisinda guclu | Donme ve olcege duyarli, maliyeti orta-yuksek |
| SIFT | DoG olcek uzayi + gradyan yonelimi | Kayan nokta (128-D) | Olcek, donme ve aydinlatmada cok kararli | Agir hesaplama ve yuksek eslestirme maliyeti |
| LBP | Komsuluk esiklemesiyle ikili doku kodu | Histogram / harita | Monoton isik degisimine dayanikli | Geometrik donusumlere ve buyuk olcege zayif |
| Color Histogram | Renk uzayi frekans dagilimi | Frekans vektoru | Cok hizli, kaymalara toleransli | Mekansal/sekil bilgisini kaybeder |

## Gorev Baglantilari
- `gorev_1`: nxn komsulukta 8-seleli parlaklik histogrami (`bin_id * 32`)
- `gorev_2`: LBP oznitelik haritasi ve histogrami
- `gorev_3`: HOG gradyan yonelim gorsellestirmesi
- `gorev_4`: SIFT anahtar noktalari ve 128-D tanimlayicilar
- `gorev_5`: ORB anahtar noktalari ve ikili tanimlayicilar
