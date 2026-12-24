# YZM5110: Kanıt ilişkisine dayalı insana devretme

Afet paylaşımlarında metin-görsel ilişkisini kullanarak sınırlı insan inceleme bütçesini yönlendiren proje.
Tasarım: [özgünlük beyanı ve deney planı](ozgunluk-beyani-ve-deney-plani.md).

**Durum:** Veri doğrulandı, görsel tekrarları listelendi, E1-E5 ve keşifsel girdi denetimi (E4b, reddedildi) test kümesi açılmadan çalıştırıldı (sonuçlar `results/` altında). Test kümesi kapalı.

## Kurulum (Windows, Python 3.12)

Sanal ortam bilerek OneDrive dışındadır.

```powershell
py -3.12 -m venv $HOME\venvs\yzm5110
& $HOME\venvs\yzm5110\Scripts\python.exe -m pip install -r requirements.txt
```

## Çalıştırma

Yaklaşık 2,5 GB indirme gerekir. Betikler sırayla çalıştırılır.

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
& $HOME\venvs\yzm5110\Scripts\python.exe -m pytest -q tests
```

Veri ve CLIP modeli sabit Hugging Face sürümlerinden indirilir; CrisisMMD dosyalarının sağlama toplamları denetlenir.
Veri `~/yzm5110-data` klasörüne yazılır; `YZM5110_DATA` ortam değişkeniyle değiştirilebilir.
Toplu sonuçlar `results/` klasöründedir.

## Veri lisansı

[CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) CC BY-NC-SA 4.0 lisanslıdır. Tweet metinleri ve görseller bu repoya eklenmez.
