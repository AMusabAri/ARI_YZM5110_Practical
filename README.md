# Relation-Aware Human Deferral for Multimodal Disaster Triage under a Fixed Review Budget

**Author:** Abdullah Musab ARI, M.Sc. in Physics, Graduate School of Science and Engineering, Yıldız Technical University
**Course:** YZM5110 - Multimodal Learning, Practical Project

Afet paylaşımlarında metin-görsel ilişkisini kullanarak sınırlı insan inceleme bütçesini yönlendiren proje.
Tasarım: [özgünlük beyanı ve deney planı](ozgunluk-beyani-ve-deney-plani.md).

**Durum:** Veri doğrulandı, görsel tekrarları listelendi, E1-E5 ve keşifsel girdi denetimi (E4b, reddedildi) geliştirme kümesinde çalıştırıldı. Test kümesi `pre-test` etiketinde bir kez açıldı; sonuçlar `results/test_results.json` dosyasındadır.

## Klasörler

| Yol | İçerik |
|---|---|
| [report/ARI_YZM5110_Practical.pdf](report/ARI_YZM5110_Practical.pdf) | Ayrıntılı rapor (İngilizce) |
| [presentation/ARI_YZM5110_Presentation.pptx](presentation/ARI_YZM5110_Presentation.pptx) | 14 slaytlık sunum, konuşmacı notlarıyla (İngilizce) |
| `scripts/` | Veri hazırlama, eğitim, deney, şekil ve rapor betikleri |
| `results/` | Kayıtlı sonuçlar |
| `tests/` | Otomatik denetimler |

**Commit kimlikleri:** Yayımdan önce commit'lerdeki e-posta adresi değiştirildi, bu yüzden kimlikler değişti. `results/test_results.json` içindeki dondurulmuş `2ad09e9` commit'i burada `6917501` (`pre-test` etiketi) olarak yer alır; dosya içerikleri aynıdır.

## Kurulum (Windows, Python 3.12)

Sanal ortam bilerek OneDrive dışındadır.

```powershell
py -3.12 -m venv $HOME\venvs\yzm5110
& $HOME\venvs\yzm5110\Scripts\python.exe -m pip install -r requirements.txt
```

## Çalıştırma

Yaklaşık 2,5 GB indirme gerekir. Betikler sırayla çalıştırılır.

Kayıtlı sayıları birebir üretmek için önce iş parçacığı sayısını sabitleyin. Farklı değerde çözücü biraz farklı bir noktada durur; denememizde 2.237 test tahmininden 1'i değişti.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"
```

```powershell
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\01_prepare_data.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\02_download_assets.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\03_find_image_duplicates.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\04_clip_speed_pilot.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\05_extract_features.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\06_train_e1_e2.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\07_run_e3.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\08_corrupt_features.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\09_run_e4.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\10_run_e5.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\11_image_sharpness.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\12_run_guard.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\13_final_evaluation.py
& $HOME\venvs\yzm5110\Scripts\python.exe -m pytest -q tests
```

Veri ve CLIP modeli sabit Hugging Face sürümlerinden indirilir; CrisisMMD dosyalarının sağlama toplamları denetlenir.
Veri `~/yzm5110-data` klasörüne yazılır; `YZM5110_DATA` ortam değişkeniyle değiştirilebilir.
Toplu sonuçlar `results/` klasöründedir.

### Test kümesi

Test ölçümü `pre-test` git etiketinde bir kez yapılır. Betik, dosyalar etiketten farklıysa veya `results/test_results.json` varsa çalışmaz.

```powershell
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\05_extract_features.py --split test
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\08_corrupt_features.py --split test
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\13_final_evaluation.py --split test
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\14_measure_resources.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\15_failure_analysis.py
```

### Demo

Bir metin ve görsel için kanıt durumunu, tahmini hata riskini ve yönlendirmeyi canlı gösterir. Görseli bozma, metni kısaltma, eksik girdi ve kendi görselini yükleme seçenekleri vardır. Veri kümesi, CLIP ve `14_measure_resources.py` ile kaydedilen model gerekir; internet gerekmez.

```powershell
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\18_demo.py
```

Üç örnek (tipik, belirsiz, başarısız) geliştirme kümesinden elle seçildi; temsili değildir.

### Şekiller, rapor ve sunum

Veri veya model gerekmez; kayıtlı sonuçlar yeterlidir. Rapor için Chrome veya Edge, sunum için Node.js gerekir.

```powershell
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\16_make_figures.py
& $HOME\venvs\yzm5110\Scripts\python.exe scripts\17_build_report.py
npm install --prefix presentation
npm run build --prefix presentation
```

## Veri lisansı

[CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) CC BY-NC-SA 4.0 lisanslıdır. Tweet metinleri ve görseller bu repoya eklenmez.
