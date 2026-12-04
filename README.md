# Canik TTI Combat · 17 Parçalı 3B Genetik Algoritma Karar Sistemi

Bu proje, **17 ayrı görsel parçadan oluşan [CANiK_TTI_Combat.glb](web/assets/CANiK_TTI_Combat.glb)** 3B modeli üzerinde, **genetik algoritma ve elitizm** ile eğitilmiş bir yapay zekâ modelinin **mevcut duruma göre verdiği kararları canlı 3B animasyonla** gösterir.

> **Kapsam ve kaynak notu:** Bu çalışma yalnızca 3B yazılım simülasyonu ve yapay zekâ dersi içindir. Kullanılan görsel 3B varlığın kaynak ve lisans uyarısı [web/assets/KAYNAK.txt](web/assets/KAYNAK.txt) dosyasındadır (oyun kodu içermez, yalnızca 17 görsel mesh bileşenini içerir).

## Canlı 3B Demoyu Çalıştırma

Proje klasöründe:

```powershell
python demo.py --open
```

veya doğrudan `Baslat.cmd` dosyasına çift tıkla. Varsayılan adres: `http://127.0.0.1:8770/`

- **Birleştir (Montaj)** / **Ayır (Demontaj):** Görev yönünü değiştirir.
- **Senaryo seçici:** Eğitimde hiç gösterilmemiş **Tam TTI Combat (17 gerçek parça)**, **Sade TTI Combat (14 parça)** ve 20 ek kısmi test başlangıcı içerir.
- **Sonraki hamle / Otomatik oynat:** Her adımda 17 parçanın güncel montaj durumu `POST /api/step` ile Python sunucusuna gider; `run1/canik_model.npz` ağırlıklarıyla tüm adaylar anlık puanlanır ve seçilen gerçek GLB parçası kendi mekanik ekseninde (kompanzatör 90° dönüşle) hareket eder.
- **Sürgü X-Ray:** `upper-Rail001` sürgüsünü saydamlaştırarak içteki namlu (`Barrel001`) ve kılavuz kapağı (`Barrel-Stop001`) yerleşimini gösterir.
- **`.GLB Bağla`:** İstersen başka bir yerel `.glb`/`.gltf` dosyasını da 17 GA parçasına eşleyerek deneyebilirsin.

## 17 Gerçek GLB Parçası ve Öncelik Ortamı ([assembly.py](assembly.py))

1. `Body001` — Polimer Gövde *(temel şasi)*
2. `Mag-Rel-Btn001` — Şarjör Bırakma Düğmesi *(önkoşul: gövde)*
3. `Trigger003` — Ana Tetik Gövdesi *(önkoşul: gövde)*
4. `Trigger004` — Tetik Emniyet Dili *(önkoşul: ana tetik)*
5. `Btn001` — Sökme Mandalı *(önkoşul: gövde)*
6. `Lever001` — Sürgü Salma Mandalı *(önkoşul: gövde, sökme mandalı)*
7. `Mag-Well001` — Şarjör Hunisi *(önkoşul: gövde)*
8. `Barrel001` — Yivli Namlu *(önkoşul: gövde, ana tetik)*
9. `Barrel-Stop001` — İcra Kılavuz Kapağı *(önkoşul: gövde, namlu)*
10. `upper-Rail001` — TTI Bronze Sürgü *(önkoşul: gövde, namlu, kılavuz kapağı, sürgü salma mandalı)*
11. `Barrel-Pin001` — Fişek Yatağı Göstergesi *(önkoşul: sürgü, namlu)*
12. `Extractor001` — Çıkarıcı Tırnak *(önkoşul: sürgü)*
13. `Optic-Plate001` — Optik Arayüz Plakası *(önkoşul: sürgü)*
14. `Back-sight001` — Arka Gez *(önkoşul: sürgü, optik plaka)*
15. `Front-sight001` — Ön Arpacık *(önkoşul: sürgü)*
16. `compensator001` — Hızlı Kompanzatör *(önkoşul: namlu, sürgü — çeyrek tur kilit)*
17. `Bullet-Mag001` — Şarjör *(önkoşul: gövde, şarjör hunisi, şarjör mandalı, sürgü — emniyet önceliğiyle sökümde sürgüden önce çıkar)*

## Model, Özellikler ve Genetik Algoritma ([train.py](train.py))

- **Model:** 10 gizli birimli `tanh` tek gizli katmanlı sinir ağı (**120 eğitilebilir parametre**). Montaj ve demontaj yönlerinin ikisinde aynı ağırlıklar kullanılır.
- **Gözlemlenebilir girdiler (parça kimliği veya yasal bayrağı verilmez):** `pos_x`, `pos_y`, `radial`, `size_norm`, `in_deg_norm`, `out_deg_norm`, `mounted_neighbors_norm` (yönsüz bağlı komşu doluluğu), `same_group`, `same_axis` + görev yönü (`+1`/`-1`).
- **Uygunluk (Fitness):** `%85` geçerli tamamlanan adım oranı + `%15` eksen/alt-grup sürekliliği.
- **Veri ayrımı (sıfır sızıntı):** **60 eğitim, 64 doğrulama, 160 test** senaryosu. Tam 17 parçalık sıfırdan montaj ve tam demontaj görevleri yalnızca **test** bölümünde tutulur.
- **Genetik algoritma:** 64 adaylık popülasyon, 75 nesil, 8 eşleştirilmiş başlangıç tohumu, turnuva seçimi (`k=3`), `%50` tekdüze çaprazlama, `%18` Gauss mutasyonu (`std=0.35`). Elitizmli kolda en iyi `2` birey doğrudan korunur.

## Kayıtlı Deney Sonuçları (`run1/`)

### Seçilen Evrimleşmiş Model (`run1/canik_model.npz`)
- **Tohum / Arşiv nesli:** Tohum `33`, Elitizmli kol, `70.` nesil (0. nesilde en iyi birey eğitimde yalnızca **%28,3** çözüyordu; 70. nesilde `4544` değerlendirmede %100 eğitim başarısına ulaştı).
- **Doğrulama:** **63/64 (%98,44)** · Süreklilik: **%48,76**
- **Test (hiç görülmemiş 160 senaryo):** **158/160 (%98,75)** — Montaj **80/80 (%100)**, Demontaj **78/80 (%97,5)** · Süreklilik: **%49,65**
- **Ayrılmış (held-out) vitrin görevleri:**
  - Tam TTI Combat (17 parça) · Sıfırdan Montaj: **17/17** (süreklilik **%50,0**)
  - Tam TTI Combat (17 parça) · Tam Demontaj: **17/17** (süreklilik **%62,5**)
  - Sade TTI Combat (14 parça) · Montaj: **14/14** (süreklilik **%42,3**)
  - Sade TTI Combat (14 parça) · Demontaj: **14/14** (süreklilik **%57,7**)

### Taban Çizgi Karşılaştırmaları (160 Test Senaryosu)
| Yöntem | Test Tam Çözüm |
|---|---:|
| Rastgele seçim (32 tekrar ortalaması) | %8,38 |
| Basit yükseklik kuralı (`height_rule`) | 18/160 (%11,25) |
| Basit içten-dışa / dıştan-içe kuralı (`radial_rule`) | 28/160 (%17,50) |
| **Evrimleşmiş GA + Elitizm modeli (`canik_model.npz`)** | **158/160 (%98,75)** |

### Elitizm Karşılaştırması (8 Eşleştirilmiş Tohum)
| Ölçü | Elitizm var (`k=2`) | Elitizm yok |
|---|---:|---:|
| Eğitimde %100'e ulaşan koşular | **1 / 8** | 0 / 8 |
| 8 koşu ortalama test tamamlama | **%76,64** | %57,27 |
| 8 koşu ortalama test sürekliliği | **%37,68** | %27,95 |
| 8 koşu ortalama test uygunluğu | **0,745** | 0,596 |

> **Bulgu:** 17 parçalı bu daha zor öncelik probleminde elitizm, 8 eşleştirilmiş tohumun 6'sında doğrulama ve test performansını belirgin biçimde artırdı ve ortalama test tamamlama oranında **+19,37 puan** üstünlük sağladı. Sonuçlar bu 17 parçalı öncelik grafı, seçilen özellikler ve deney bütçesi (`64 × 75`) için geçerlidir.

## Yeniden Doğrulama

```powershell
python train.py --evaluate run1/canik_model.npz
python plot_training.py
```

[Eğitim eğrisi](run1/egitim_egrisi.svg) · [Sonuçlar](run1/results.json) · [Yapılandırma](run1/config.json) · [Ham geçmiş](run1/history.csv)
