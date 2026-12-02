# Protokol v2 sonuçları (DE/ODE planı)

## Aşama 1: tüm öznitelikler, varsayılan ve ayarlanmış hiperparametreler

CV Macro-F1: eğitim kümesinde 5 katlı CV (karar bunun üzerinden). Test sütunları: 30 tohumun ortalaması ± std.

| Veri | Model | Ayar | CV Macro-F1 | Test Macro-F1 | Balanced acc | ROC-AUC | Accuracy | Eğitim süresi (s) | Ayar süresi (s) |
|---|---|---|---|---|---|---|---|---|---|
| wine | CatBoost | varsayılan | 0.9760 ± 0.0321 | 0.9829 ± 0.0045 | 0.9841 ± 0.0042 | 0.9999 ± 0.0003 | 0.9815 ± 0.0049 | 1.533 | 0.0 |
| wine | CatBoost | seçilen (varsayılan) | 0.9760 ± 0.0321 | 0.9829 ± 0.0045 | 0.9841 ± 0.0042 | 0.9999 ± 0.0003 | 0.9815 ± 0.0049 | 1.463 | 63.9 |
| wine | LightGBM | varsayılan | 0.9756 ± 0.0320 | 0.9829 ± 0.0000 | 0.9841 ± 0.0000 | 1.0000 ± 0.0000 | 0.9815 ± 0.0000 | 0.022 | 0.0 |
| wine | LightGBM | seçilen (Optuna) | 0.9774 ± 0.0308 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.024 | 2.6 |
| wine | XGBoost | varsayılan | 0.9601 ± 0.0353 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.025 | 0.0 |
| wine | XGBoost | seçilen (Optuna) | 0.9850 ± 0.0184 | 0.9832 ± 0.0143 | 0.9850 ± 0.0127 | 0.9998 ± 0.0005 | 0.9827 ± 0.0145 | 0.050 | 6.3 |

**wine için seçilen sınıflandırıcı: XGBoost** (en yüksek CV Macro-F1 = 0.9850). Seçimde test kümesi kullanılmadı.

## Aşama 2: başlatma stratejileri (I1–I5), uygunluk F1, DE

Sabit: sınıflandırıcı XGBoost (Aşama 1), uygunluk F1, NP=20, 1000 değerlendirme, 30 koşu.

| Varyant | Test Macro-F1 | Balanced acc | ROC-AUC | CV Macro-F1 (eğitim) | Seçilen oran | Kararlılık (Jaccard) | En iyiye ulaşma (değ.) | Arama süresi (s) |
|---|---|---|---|---|---|---|---|---|
| I1 | 0.9398 ± 0.0392 | 0.9428 ± 0.0371 | 0.9913 ± 0.0085 | 0.9711 ± 0.0079 | 0.318 ± 0.066 | 0.432 | 496 | 118.6 |
| I2 | 0.9362 ± 0.0425 | 0.9396 ± 0.0399 | 0.9902 ± 0.0103 | 0.9708 ± 0.0103 | 0.318 ± 0.072 | 0.414 | 428 | 116.1 |
| I3 | 0.9481 ± 0.0375 | 0.9502 ± 0.0357 | 0.9933 ± 0.0082 | 0.9713 ± 0.0094 | 0.328 ± 0.070 | 0.483 | 297 | 72.2 |
| I4 | 0.9493 ± 0.0318 | 0.9518 ± 0.0301 | 0.9936 ± 0.0078 | 0.9729 ± 0.0097 | 0.341 ± 0.066 | 0.462 | 288 | 74.5 |
| I5 | 0.9535 ± 0.0360 | 0.9565 ± 0.0337 | 0.9934 ± 0.0075 | 0.9693 ± 0.0099 | 0.321 ± 0.070 | 0.501 | 191 | 66.2 |

Başlangıç popülasyonunun kalitesi (optimizasyondan önce):

| Varyant | En iyi başlangıç uygunluğu | Ortalama başlangıç uygunluğu | En iyi başlangıç CV Macro-F1 | Ortalama seçilen oran |
|---|---|---|---|---|
| I1 | 0.0797 ± 0.0070 | 0.1212 ± 0.0096 | 0.9702 ± 0.0065 | 0.497 |
| I2 | 0.0806 ± 0.0086 | 0.1244 ± 0.0098 | 0.9700 ± 0.0088 | 0.500 |
| I3 | 0.0688 ± 0.0076 | 0.1057 ± 0.0083 | 0.9689 ± 0.0077 | 0.439 |
| I4 | 0.0688 ± 0.0076 | 0.1071 ± 0.0094 | 0.9696 ± 0.0089 | 0.442 |
| I5 | 0.0688 ± 0.0076 | 0.1124 ± 0.0095 | 0.9691 ± 0.0094 | 0.461 |

- **Macro-F1**: Friedman p = 0.19; I2 vs I1: Wilcoxon p = 0.39 (Holm 0.706); I3 vs I1: Wilcoxon p = 0.245 (Holm 0.706); I4 vs I1: Wilcoxon p = 0.235 (Holm 0.706); I5 vs I1: Wilcoxon p = 0.0878 (Holm 0.351)
- **Selected ratio**: Friedman p = 0.315; I2 vs I1: Wilcoxon p = 0.524 (Holm 1); I3 vs I1: Wilcoxon p = 0.881 (Holm 1); I4 vs I1: Wilcoxon p = 0.208 (Holm 0.833); I5 vs I1: Wilcoxon p = 0.848 (Holm 1)
- **CV Macro-F1 (train)**: Friedman p = 0.23; I2 vs I1: Wilcoxon p = 0.484 (Holm 1); I3 vs I1: Wilcoxon p = 0.801 (Holm 1); I4 vs I1: Wilcoxon p = 0.383 (Holm 1); I5 vs I1: Wilcoxon p = 0.198 (Holm 0.791)

![wine yakınsama](./convergence_init_wine.png)

## Aşama 3: uygunluk fonksiyonları (F1–F3)

Sabit: sınıflandırıcı XGBoost (Aşama 1), başlatma I4, NP=20, 1000 değerlendirme, 30 koşu.

| Varyant | Test Macro-F1 | Balanced acc | ROC-AUC | CV Macro-F1 (eğitim) | Seçilen oran | Kararlılık (Jaccard) | En iyiye ulaşma (değ.) | Arama süresi (s) |
|---|---|---|---|---|---|---|---|---|
| F1 | 0.9493 ± 0.0318 | 0.9518 ± 0.0301 | 0.9936 ± 0.0078 | 0.9729 ± 0.0097 | 0.341 ± 0.066 | 0.462 | 288 | 77.0 |
| F2 | 0.9678 ± 0.0323 | 0.9690 ± 0.0323 | 0.9956 ± 0.0086 | 0.9584 ± 0.0142 | 0.274 ± 0.066 | 0.738 | 98 | 55.4 |
| F3 | 0.9274 ± 0.0532 | 0.9279 ± 0.0540 | 0.9805 ± 0.0172 | 0.9387 ± 0.0195 | 0.203 ± 0.062 | 0.696 | 181 | 59.8 |

- **Macro-F1**: Friedman p = 0.00271; F2 vs F1: Wilcoxon p = 0.00723 (Holm 0.0145); F3 vs F1: Wilcoxon p = 0.0785 (Holm 0.0785)
- **Selected ratio**: Friedman p = 2.04e-09; F2 vs F1: Wilcoxon p = 0.000175 (Holm 0.000175); F3 vs F1: Wilcoxon p = 3.39e-06 (Holm 6.79e-06)
- **CV Macro-F1 (train)**: Friedman p = 2.88e-10; F2 vs F1: Wilcoxon p = 1.47e-05 (Holm 1.47e-05); F3 vs F1: Wilcoxon p = 2.86e-06 (Holm 5.72e-06)

![wine yakınsama](./convergence_fitness_wine.png)

## Aşama 4: DE ve ODE

Sabit: sınıflandırıcı XGBoost (Aşama 1), başlatma I4, uygunluk F1, NP=20, 1000 değerlendirme, 30 koşu.

| Varyant | Test Macro-F1 | Balanced acc | ROC-AUC | CV Macro-F1 (eğitim) | Seçilen oran | Kararlılık (Jaccard) | En iyiye ulaşma (değ.) | Arama süresi (s) |
|---|---|---|---|---|---|---|---|---|
| DE | 0.9493 ± 0.0318 | 0.9518 ± 0.0301 | 0.9936 ± 0.0078 | 0.9729 ± 0.0097 | 0.341 ± 0.066 | 0.462 | 288 | 77.8 |
| ODE | 0.9511 ± 0.0351 | 0.9539 ± 0.0330 | 0.9938 ± 0.0078 | 0.9720 ± 0.0091 | 0.336 ± 0.068 | 0.490 | 263 | 80.1 |

- **Macro-F1**: ODE vs DE: Wilcoxon p = 0.504
- **Selected ratio**: ODE vs DE: Wilcoxon p = 0.897
- **CV Macro-F1 (train)**: ODE vs DE: Wilcoxon p = 0.695

![wine yakınsama](./convergence_deode_wine.png)

## Aşama 4b: DE ve ODE, uygunluk F2 ile (ek deney)

Sabit: sınıflandırıcı XGBoost (Aşama 1), başlatma I4, uygunluk F2, NP=20, 1000 değerlendirme, 30 koşu.

| Varyant | Test Macro-F1 | Balanced acc | ROC-AUC | CV Macro-F1 (eğitim) | Seçilen oran | Kararlılık (Jaccard) | En iyiye ulaşma (değ.) | Arama süresi (s) |
|---|---|---|---|---|---|---|---|---|
| DE | 0.9678 ± 0.0323 | 0.9690 ± 0.0323 | 0.9956 ± 0.0086 | 0.9584 ± 0.0142 | 0.274 ± 0.066 | 0.738 | 98 | 56.2 |
| ODE | 0.9666 ± 0.0338 | 0.9680 ± 0.0336 | 0.9949 ± 0.0092 | 0.9565 ± 0.0132 | 0.264 ± 0.060 | 0.731 | 121 | 67.1 |

- **Macro-F1**: ODE vs DE: Wilcoxon p = 0.728
- **Selected ratio**: ODE vs DE: Wilcoxon p = 0.728
- **CV Macro-F1 (train)**: ODE vs DE: Wilcoxon p = 0.728

![wine yakınsama](./convergence_deode_F2_wine.png)

## Notlar

- Varyant seçimi (pick_best.py) yalnızca eğitim tarafındaki ortalama CV Macro-F1 ile yapılıyor. Aşama 3'te bu kural F1'i kayırır: F2 ve F3 hata dışında başka terimler de optimize ettiği için eğitim CV Macro-F1'leri doğal olarak daha düşük. Uygunluk fonksiyonları arasında seçim için eğitim kümesinden ayrılmış bir doğrulama kümesi (iç hold-out) kullanılması önerilir.
- Wine kolay bir veri kümesi: tüm öznitelikleri kullanan sınıflandırıcılar test Macro-F1 ≈ 0.98–1.00 veriyor. Farkları görmek için daha zor ve yüksek boyutlu veri kümeleri gerekli.

