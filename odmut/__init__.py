"""odmut: YOLO tabanlı nesne tespit modelleri için mutasyon testi aracı.

Paket yapısı
------------
types        Ortak veri yapıları (Detections, ImageRecord, MatchCounts)
corruptions  Sentetik bozulmalar (düşük ışık, sis, hareket bulanıklığı)
data         Görüntü havuzu: etiket okuma, koşul üretimi, üst veri
operators    Model düzeyi ve yapılandırma düzeyi mutasyon işleçleri
mutants      Mutant tanımları (MutantSpec) ve mutant fabrikası
inference    Dedektör sarmalayıcı ve çıktı önbelleği (OutputCache)
matching     IoU ve açgözlü eşleştirme; C / L / G sayımları
scoring      MS_img, MS_obj ve istatistiksel öldürme kararı
testsets     Test kümesi stratejileri (T-R, T-K, T-B)
selection    Prob filtresi, mutant alt kümesi seçimi (rastgele, tabakalı,
             kümeleme, genetik algoritma) ve göreli maliyet
stats        Kruskal-Wallis, Vargha-Delaney A12, bootstrap, korelasyon
training_faults  Eğitim düzeyi gerçek hata vekilleri (E1-E4)
"""

__version__ = "0.1.0"
