# Canny Kenar Tespit Adımlarının Gerekliliği

Canny algoritması dört aşamalı bir yapı kurar ve her adım bir sonrakinin üreteceği hataları önlemek için gereklidir.

## 1. Gürültü Bastırma (5x5 Gauss Filtre)
Türev operatörleri parlaklık farklarını büyüttüğü için görüntüdeki küçük gürültü pikselleri bile güçlü kenar tepkisi verebilir. Türev almadan önce 5x5 Gauss filtre ile yumuşatma yapmak yüksek frekanslı dalgalanmaları bastırır; böylece sahte kenar oluşumu azalır.

## 2. Sobel Filtre ile Gradyan Hesaplama
Yumuşatılmış görüntü üzerinde yatay ($G_x$) ve dikey ($G_y$) yönlü değişimlerin ölçülmesi kenarların nerede ve ne şiddette olduğunu ortaya çıkarır. Gradyan büyüklüğü geçiş şiddetini, açı değeri ise geçişin hangi yönde gerçekleştiğini belirler.

## 3. Non-Maximum Suppression (NMS)
Yalnızca gradyan büyüklüğüne bakıldığında kenar çizgileri kalın ve yayvan görünür. NMS adımında her piksel kendi gradyan doğrultusundaki komşularıyla karşılaştırılır ve yerel maksimum olmayan değerler sıfırlanır. Bu sayede kenarlar inceltilerek tek piksellik hatlara indirgenir.

## 4. Hysteresis Thresholding
Tek bir eşik değeri kullanıldığında gerçek bir kenar çizgisi eşik sınırında gidip gelerek parça parça kopabilir ya da gürültü noktaları kenar gibi kalabilir. Alt ve üst eşik birlikte kullanıldığında güçlü kenarlar doğrudan korunur, zayıf kenarlar ise yalnızca güçlü bir kenara bağlıysa hat bütünlüğünü sürdürmek için tutulur; bağlantısız zayıf pikseller elenir.
