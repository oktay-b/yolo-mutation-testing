# odmut — YOLO Tabanlı Nesne Tespit Modellerinde Mutasyon Testi

İstinye Üniversitesi Yazılım Mühendisliği bitirme projesi (Bölüm II kodu).
Danışman: Doç. Dr. Bahman Arasteh.

`odmut`, bir YOLO nesne tespit modeline kasıtlı hatalar (mutantlar) ekler ve bir test kümesinin bu hataları
ne kadar iyi yakaladığını **nesne düzeyinde** ölçer:

- Görüntü düzeyi skor **MS_img**: en az bir görüntüde fark yaratılan mutantların oranı (rastgele işleçlerde 5 örnek + binom testi).
- Nesne düzeyi skor **MS_obj**: kaybolan (L) ve hayalet (G) tespitlerin oranı, yani hasarın büyüklüğü.

## Dizin yapısı

```
odmut/              çekirdek paket
  types.py          Detections, ImageRecord, MatchCounts
  matching.py       IoU ve açgözlü bire bir eşleştirme (C/L/G sayımı)
  corruptions.py    düşük ışık, sis, hareket bulanıklığı (5 şiddet)
  data.py           YOLO etiketleri, görüntü havuzu (ImagePool)
  operators.py      M1-M6 model işleçleri, C1-C4 yapılandırma işleçleri
  mutants.py        mutant tanımları (49 yapılandırma / 97 örnek), MutantFactory
  inference.py      Detector, OutputCache (her model havuzda bir kez çalışır)
  scoring.py        CountMatrix, ms_img, ms_obj
  testsets.py       T-R / T-K / T-B test kümesi stratejileri
  stats.py          Kruskal-Wallis, Vargha-Delaney A12, Kendall tau, bootstrap
  selection.py      prob filtresi; rastgele, tabakalı, kümeleme ve GA ile seçim
  training_faults.py E1-E4 eğitim düzeyi hatalar (8. dönem)
scripts/run_pilot.py  uçtan uca pilot çalışma
scripts/demo.py       tek fotoğrafta sağlam ve bozuk modeli karşılaştıran demo
tests/              birim testleri (pytest)
docs/uml/           UML diyagramlarını çizen betik
docs/figures/       rapor şekilleri
results/            pilot sonuçları (CSV, summary.json)
```

## Kurulum ve çalıştırma

Python 3.12 gerekir.

```bash
python -m venv .venv
source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                          # birim testleri
python scripts/demo.py                       # tek fotoğrafta demo
python scripts/run_pilot.py                  # pilot çalışma (cihaz otomatik: cuda > mps > cpu)
python docs/uml/draw_uml.py                  # Şekil 3-10 (UML)
python docs/figures/draw_sekil12.py           # Şekil 12
```

`data/raw/coco128` klasörü yoksa COCO128 önce indirilmelidir:

```bash
curl -L -o coco128.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
mkdir -p data/raw && unzip coco128.zip -d data/raw
```

`yolov8n.pt` yoksa ilk çalıştırmada otomatik indirilir. Pilot çalışma Apple M2 (8 GB) üzerinde MPS ile yaklaşık
15 dakika sürer. Model çıktıları `results/cache/` altında saklanır; betik yeniden çalıştırıldığında önbellekteki
modeller atlanır.
