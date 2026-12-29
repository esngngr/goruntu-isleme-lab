# Hafta 14 — Caltech-101 Çok Sınıflı Görüntü Sınıflandırma (C++ / OpenCV)

**Veri kümesi:** Caltech-101 (`airplanes`, `Motorbikes`, `watch`, `bonsai`, `butterfly`)
**Bölümleme:** Sınıf başına en fazla 100 görsel, sabit `seed = 42`, **%70 eğitim / %30 test** (test seti eğitimin hiçbir aşamasında kullanılmadı).
**Öznitelik vektörü:** 128x128 yeniden boyutlandırma sonrası L2 normalize **HSV renk histogramı (512)** + **8-komşulu LBP (256)** + **HOG** birleşik `CV_32F` matrisi; etiketler `CV_32S`.

## Görev Yapısı

| Görev | Klasör | Ana Çıktılar |
|---|---|---|
| **Görev 1** | `hafta_14/gorev_1/` | `hafta14_gorev1_veri_bolme.cpp`, `train_split.txt`, `test_split.txt`, `gorev1_bolum_ozeti.png`, `gorev1_rapor.txt` |
| **Görev 2** | `hafta_14/gorev_2/` | `hafta14_gorev2_oznitelik_matrisi.cpp`, `train_features.xml`, `test_features.xml`, `gorev2_matris_ozeti.png`, `gorev2_rapor.txt` |
| **Görev 3** | `hafta_14/gorev_3/` | `hafta14_gorev3_knn_karsilastirma.cpp`, `gorev3_knn_karsilastirma.png`, `gorev3_rapor.txt` |
| **Görev 4** | `hafta_14/gorev_4/` | `hafta14_gorev4_svm_rtrees.cpp`, `svm_linear.xml`, `svm_rbf.xml`, `rtrees.xml`, `gorev4_model_ozeti.png`, `gorev4_rapor.txt` |
| **Görev 5** | `hafta_14/gorev_5/` | `hafta14_gorev5_degerlendirme_ablasyon.cpp`, `gorev5_karisiklik_matrisi.png`, `gorev5_ablasyon_tablosu.png`, `gorev5_yanlis_siniflandirilanlar.png`, `gorev5_rapor.txt` |
