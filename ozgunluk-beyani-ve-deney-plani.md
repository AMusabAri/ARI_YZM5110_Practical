# Afet paylaşımlarında kanıt ilişkisine dayalı insana devretme

**İngilizce başlık:** Relation-Aware Human Deferral for Multimodal Disaster Triage under a Fixed Review Budget
**Hazırlayan:** Abdullah Musab ARI
**Kurum:** Yıldız Teknik Üniversitesi, Fen Bilimleri Enstitüsü, Fizik Yüksek Lisans Programı
**Ders:** YZM5110 Multimodal Learning (Çoklu Öğrenme), Practical Project
**Belge:** Özgünlük beyanı ve deney planı (24 Aralık 2026)
**Durum:** Plan ve ara sonuçlar. E1-E5 geliştirmede çalıştırıldı; test kümesi `pre-test` etiketinde (6917501; yayımdan önceki kimliği 2ad09e9) bir kez açıldı ve E1-E4 ölçüldü.

## 1. Problem ve kullanıcı

**Kullanıcı:** Afet koordinasyon merkezinde sosyal medya paylaşımlarını ayıklayan operatör.

**Elindeki bilgi:** Paylaşımın metni ve bir görseli. Biri eksik veya bozuk olabilir.

**İhtiyacı:** Paylaşımların çoğunun otomatik ayıklanması, sınırlı inceleme zamanının ise sistemin yanılma olasılığı en yüksek paylaşımlara ayrılması.

**Sistemin çıktısı:** Her paylaşım için iki şey üretilir.

1. **Kanıt durumu:** yardım açısından bilgi taşıyan kaynak hangisi?
   `ikisi de` / `yalnız metin` / `yalnız görsel` / `hiçbiri`
2. **Karar yolu:** `otomatik` veya `insana gönder`

Sistem paylaşımın **doğru olup olmadığını** denetlemez ve kaynak sevkiyatına karar vermez.

### Neden tek etiket yerine kanıt durumu?

CrisisMMD'de metin ve görsel ayrı ayrı etiketlenmiştir. 18.082 kayıtta dağılım şöyledir:

| Metin | Görsel | Sayı | Oran | Paylaşım düzeyi etiketi "bilgilendirici" olan |
|---|---|---:|---:|---:|
| Bilgilendirici | Bilgilendirici | 8.445 | %46,7 | 8.435 |
| Bilgilendirici | Değil | 4.410 | %24,4 | 2.192 |
| Değil | Bilgilendirici | 929 | %5,1 | 482 |
| Değil | Değil | 4.298 | %23,8 | 12 |

İki modalite kayıtların **%29,5'inde (5.339)** farklı etiket taşır. Bu kayıtlarda paylaşım düzeyindeki tek etiket yaklaşık yarı yarıya bölünür. Yani tek etiket, en zor grupta hangi kaynağın bilgi taşıdığını gizler.

## 2. Özgünlük beyanı

### Kısa beyan

> İncelediğimiz afet sınıflandırma çalışmaları metin-görsel uyuşmazlığını daha iyi bir füzyon kararı üretmek için kullanıyor. İnsan incelemesini bütçeleyen en yakın çalışma ise yalnızca metinle ve modelin kendi güveniyle çalışıyor. Bu proje ikisini birleştirir: metin ile görsel arasındaki kanıt ilişkisini, **sabit bir insan inceleme bütçesinde hangi paylaşımın operatöre gönderileceğini** öğrenmek için kullanır ve bu bilginin yalnızca güven skorlarına göre katkısını ölçer.

### Dört soruya yanıt

**1. En yakın alternatiflerde ne çözülmemiş?**
CandidateFusion-MKAN uyuşmazlığı, eksik girdiyi ve olaylar arası aktarımı zaten ele alıyor. Ancak her paylaşım için bir sınıf döndürüyor; makalede çekimserlik, risk-kapsam veya inceleme bütçesi deneyi yok. Dela Cruz ve ark. bütçeli insan incelemesini ölçüyor, fakat yalnızca metin kullanıyor. Çapraz modal uyuşmazlığın bütçeli afet triyajında güven skorlarına ek bilgi sağlayıp sağlamadığı açık kalıyor.

**2. Onlarda olmayan ne geliştirilecek?**
Temel modelin hata yapma olasılığını tahmin eden **ilişki farkındalıklı devretme modülü**. Girdileri tek modaliteli güvenler, iki tahmin arasındaki uyuşmazlık, metin-görsel anlamsal benzerliği ve kanıt durumu olasılıklarıdır.

**3. Çoklu modluluk neden gerekli?**
"Yalnız metin" ve "yalnız görsel" durumları tanım gereği iki kaynağa bağlıdır. Tek modaliteli model diğer kaynağın durumunu ancak istatistiksel olarak tahmin edebilir. Devretme sinyalinin kendisi de iki kaynağın karşılaştırılmasından doğar.

**4. Hangi deney sınayacak?**
Aynı temel model ve aynı %20 inceleme bütçesiyle iki devretme modülü karşılaştırılacak: biri yalnızca güven özelliklerini, diğeri buna ek olarak ilişki özelliklerini kullanacak (Deney E3).

### Neyi iddia etmiyoruz?

- Metin-görsel uyuşmazlığını ilk ele alan çalışma olduğumuzu
- Metin-görsel ilişkisini ilk tahmin eden çalışma olduğumuzu (DisRel bunu 2021'de yaptı)
- Uyuşmazlığı çekimserlik için ilk kullanan çalışma olduğumuzu (Multi-Shield bunu saldırgan görsellerde yapıyor)
- En yüksek sınıflandırma başarısını

Katkı, bu parçaların **bütçeli afet triyajında birleştirilmesi ve ilişki bilgisinin katkısının yalıtılarak ölçülmesidir**.

### Karşılaştırma tablosu

| Çalışma | Girdi | Uyuşmazlığı nasıl ele alıyor? | İnsan bütçesi | Bizim farkımız |
|---|---|---|---|---|
| [Ofli ve ark., 2020](https://arxiv.org/abs/2004.11838) | Metin + görsel | Yalnız aynı etiketli çiftleri kullanıyor; farklı etiketleri gelecek iş sayıyor | Yok | Farklı etiketli çiftler eğitimde ve testte |
| [Abavisani ve ark., 2020](https://arxiv.org/abs/2004.04917) | Metin + görsel | Çapraz dikkat; ek deneyde iki modaliteyi ayrı etiketliyor | Yok | Ayrı etiketleri devretme sinyaline dönüştürme |
| [DisRel, 2021](https://par.nsf.gov/biblio/10308598) † | Metin + görsel | Benzer/tamamlayıcı ilişkisini tahmin edip sınıflandırmayı iyileştiriyor | Bulunmadı | İlişkiyi devretme için kullanma |
| [Munia ve ark., 2025](https://arxiv.org/abs/2507.05165) | Metin + görsel | Yalnız aynı etiketli çiftler | Yok | Farklı etiketli çiftler ve devretme |
| [Dela Cruz ve ark., 2025](https://aclanthology.org/2025.findings-acl.836/) | Yalnız metin | Yok | **Var, %20** | Görsel ve çapraz modal sinyal |
| [CandidateFusion-MKAN, 2026](https://doi.org/10.21203/rs.3.rs-10740870/v1) (ön baskı) | Metin + görsel | **Aday etiket kümesi ve güvenilirlik yönlendiricisi** | Yok; güven eşiği ve insan incelemesi yalnızca olası kullanım | Zorunlu karar yerine ölçülen devretme |
| [Zhang ve ark., 2026](https://doi.org/10.1016/j.ress.2026.112674) | Metin + görsel | Hasar şiddeti ve açıklama üretimi | Düşük güvende inceleme öneriyor, kapsam deneyi bulunmadı | Politikayı deneyle sınama |
| [Multi-Shield](https://arxiv.org/abs/2412.10353) † | Görsel + sınıf metni | Sınıflandırıcı ile CLIP ayrışırsa çekimser kalıyor | Bulunmadı | Doğal uyuşmazlık, iki gerçek girdi, sabit bütçe |

† Tam metin okunmadı; satır özet ve kısmi metne dayanır. Teslimden önce tam metin kontrol edilmelidir.

## 3. Veri

**Kaynak:** [CrisisMMD v2.0, Hugging Face](https://huggingface.co/datasets/QCRI/CrisisMMD), yaklaşık 1,9 GB, CC BY-NC-SA 4.0. Yedi afet, 2017.

**Erişim notu:** Resmî `crisisnlp.qcri.org` adresi 24 Aralık 2026'da çözümlenemedi. Hugging Face'teki `informative/*.json` dosyalarında tek etiket vardır. Ayrı `text_info` ve `image_info` etiketleri ile etiketleyici güvenleri `files_individual_events/*.tsv` dosyalarındadır; ikisi `tweet_id` ve `image_path` ile birleştirilir.

| Bölüm | Kayıt | İkisi de | Yalnız metin | Yalnız görsel | Hiçbiri |
|---|---:|---:|---:|---:|---:|
| Eğitim | 13.608 | 6.359 | 3.272 | 700 | 3.277 |
| Geliştirme | 2.237 | 1.056 | 556 | 108 | 517 |
| Test | 2.237 | 1.030 | 582 | **121** | 504 |

Sayılar `scripts/01_prepare_data.py` ile üretilir ve `tests/test_data.py` ile denetlenir. Bir eğitim kaydında iki dosyanın `image_id` değeri farklıdır; kayıt `tweet_id` ve görsel yoluyla eşleştirilmiştir.

**Etiket gürültüsü:** Birden çok görselli 40 tweet'te (108 kayıt, hepsi eğitimde) aynı metne farklı metin etiketleri verilmiştir. Kayıtlar korunur; bunlar çıkarılarak yapılan eğitim E6'da duyarlılık analizi olarak raporlanır.

**Sızıntı kontrolü:** Bölümler arasında ortak `tweet_id` yok. Bağlantılar silinip metin normalleştirildiğinde eğitim-test arasında ortak metin yok, eğitim-geliştirme arasında 4 ortak metin var; bu 4 kayıt `drop_from_train` ile işaretlidir ve eğitime alınmaz.

**Tekrarlanan görseller:** Resmî bölümler tweet düzeyinde ayrıktır, görsel düzeyinde değildir. SHA-256 ve 64 bit pHash (en çok 8 bit fark) ile dev/test'te benzeri olan **604 eğitim** ve test'te benzeri olan **72 geliştirme** görseli bulundu; bunların 153'ü ve 21'i birebir aynı dosyadır. Hepsi çıkarılır, test kümesine dokunulmaz. Eşik, uzaklık başına 4 çiftin gözle incelenmesiyle seçildi: 10 bitte alakasız çiftler başlıyor, ancak kırpılmış bazı kopyalar 10-12 bitte kalıyor. Yani temizlik tam değildir.

| Temizlik sonrası | Kayıt | İkisi de | Yalnız metin | Yalnız görsel | Hiçbiri |
|---|---:|---:|---:|---:|---:|
| Eğitim | 13.001 | 6.000 | 3.154 | 659 | 3.188 |
| Geliştirme | 2.165 | 1.017 | 535 | 106 | 507 |
| Test | 2.237 | 1.030 | 582 | 121 | 504 |

Birebir aynı dosyanın birden çok kez geçtiği 181 grubun 15'inde görsel etiketleri çelişir; bu da etiket gürültüsünün göstergesidir.

**Eğitim ve kullanım farkı:** Etiketler ve etiketleyici güvenleri yalnızca eğitim ve değerlendirmede vardır. Kullanımda yalnızca metin, görsel ve bunların mevcut olup olmadığı bilinir. Afetin adı modele verilmez.

**Etik:** Repoda tweet metni veya görsel paylaşılmaz; indirme talimatı ve kimlikler verilir. Demoda kişi adları ve yüzler gizlenir. Veri İngilizce ağırlıklı ve 2017 tarihlidir; Türkiye'deki afetlere genelleme iddia edilmez.

## 4. Sistem tasarımı

```mermaid
flowchart LR
    T[Metin] --> TE[Donuk CLIP metin kodlayıcı]
    I[Görsel] --> IE[Donuk CLIP görsel kodlayıcı]
    TE --> TH[Metin başlığı]
    IE --> IH[Görsel başlığı]
    TE --> J[Birleşik başlık]
    IE --> J
    J --> S[Kanıt durumu: 4 sınıf]
    TH --> D[Devretme modülü]
    IH --> D
    J --> D
    D --> A{En riskli %B içinde mi?}
    A -->|Hayır| O[Otomatik karar]
    A -->|Evet| H[Operatör]
```

| Parça | Öğreniyor mu? | Görevi |
|---|---|---|
| CLIP ViT-B/32 | Hayır | Metin ve görseli ortak uzaya taşır; vektörler bir kez hesaplanıp saklanır |
| Metin ve görsel başlıkları | Evet | Her kaynağın bilgilendirici olma olasılığı |
| Birleşik başlık (sınıf ağırlıklı lojistik regresyon) | Evet | Dört kanıt durumunun olasılığı; **otomatik karar buradan gelir** |
| Devretme modülü | Evet | Birleşik başlığın bu örnekte yanılma olasılığı |

Hizalama CLIP uzayında, birleştirme birleşik başlıkta ve devretme modülünde gerçekleşir.

### Devretme modülünün özellikleri

- **Güven grubu (C):** birleşik başlığın en yüksek olasılığı, entropisi ve ilk iki sınıf farkı; metin ve görsel başlıklarının güvenleri
- **İlişki grubu (R):** metin ve görsel tahminleri arasındaki Jensen-Shannon uzaklığı; CLIP benzerliği; dört kanıt durumunun olasılıkları; birleşik başlık ile bağımsız başlıkların çarpımı arasındaki fark
- **Mevcutluk:** metin var mı, görsel var mı?

Dört olasılık birleşik başlıktan geldiği için C ile kısmen örtüşür. Bu yüzden R'nin alt grupları E3'te ayrı ayrı da çıkarılacaktır.

**Eğitim kuralı:** Devretme modülü, temel modelin **kendi eğitim örneklerindeki** hatalarından öğrenmemelidir; bu hatalar yapay biçimde azdır. Eğitim kümesi `tweet_id` gruplu 5 kata bölünür ve modül kat dışı tahminlerle eğitilir. Ayarlar ve epoch sayısı eğitim içindeki gruplu 5 katlı çapraz doğrulamada en düşük log-loss ile seçilir; ölçüt geliştirme sonuçları görülmeden belirlenmiştir. Geliştirme kümesi tasarım kararları ve ara rapor için, test kümesi ise plan dondurulduktan sonra kullanılır.

## 5. Hipotezler ve başarı ölçütleri

**Ana ölçüt: seçici risk.** Otomatik karar verilen paylaşımlarda yanlış kanıt durumu oranı. %20 bütçede testteki 2.237 paylaşımın 447'si insana gider, 1.790'ı otomatik kalır.

| | Hipotez | Destek koşulu |
|---|---|---|
| **H1 (ana)** | İlişki özellikleri, %20 bütçede yalnız güvenle çalışan aynı modüle göre seçici riski düşürür | Fark ≥ 1 yüzde puan **ve** eşleştirilmiş %95 güven aralığı sıfırı dışlıyor |
| **H1b (ikincil)** | Kazanç, sınıf olasılıklarının ötesinde çapraz modal özelliklerden gelir | %20 bütçede D5 - "C + durum olasılıkları" farkının %95 aralığı sıfırın altında |
| **H2** | Birleşik model tek modaliteli modellerden daha iyi kanıt durumu tahmin eder | Macro-F1 farkının %95 aralığı sıfırın üstünde |
| **H3** | Kazanç, modalitelerin ayrıştığı 703 test paylaşımında daha büyüktür | Uyuşmazlık ve uyum gruplarındaki farkların farkı sıfırın üstünde |
| **H4** | Bozuk girdide sistem daha çok devreder | Sabit eşikte devretme oranı temiz girdiye göre artar |

1 puanlık eşik, 1.790 otomatik kararda yaklaşık 18 hatalı karara karşılık gelir. Bu, operatör açısından anlamlı sayılan **proje varsayımıdır**.

**H1 tutmazsa** sonuç açıkça "ilişki bilgisi güvenin ötesinde ölçülebilir katkı sağlamadı" diye yazılır. Güven aralığı genişse "etki yok" değil, "karar verilemedi" denir.

## 6. Deneyler

### E1. Basit referanslar
- Çoğunluk sınıfı
- CLIP vektörlerini birleştir + lojistik regresyon + en yüksek olasılığa göre devret
- Metin ve görsel sınıflandırıcılarını bağımsız eğitip olasılıklarını çarp

### E2. Modalite katkısı
Yalnız metin, yalnız görsel ve birleşik model aynı 4 sınıfı tahmin eder. Macro-F1, sınıf bazında F1 ve karmaşıklık matrisi raporlanır.

#### E1 ve E2 ara sonuçları (geliştirme, 2.165 paylaşım)

| Model | Doğruluk | Macro-F1 | "Yalnız görsel" F1 | %20 bütçede hata |
|---|---:|---:|---:|---:|
| Çoğunluk | 0,470 | 0,160 | 0,000 | 0,525 |
| Yalnız metin (MLP) | 0,640 | 0,452 | 0,004 | 0,309 |
| Yalnız görsel (MLP) | 0,688 | 0,488 | 0,000 | 0,252 |
| Bağımsız olasılık çarpımı | 0,728 | **0,610** | **0,290** | 0,198 |
| Birleşik lojistik regresyon | 0,740 | 0,561 | 0,069 | 0,188 |
| Birleşik MLP | 0,741 | 0,556 | 0,048 | 0,187 |

MLP değerleri 5 seed ortalamasıdır. Son sütun, en az güvenilen %20 insana bırakıldığında otomatik kararların hatasıdır.

- **H2 geliştirme kümesinde destekleniyor.** Birleşik MLP'nin macro-F1 farkı yalnız metne göre +0,104 [0,088; 0,121], yalnız görsele göre +0,069 [0,054; 0,085].
- **MLP basit referansı geçmiyor.** Lojistik regresyona göre fark -0,005 [-0,020; 0,009]; bağımsız çarpıma göre -0,053 [-0,078; -0,031]. Doğrulukta ise çarpımı 1,4 puan geçiyor.
- **Neden:** Birleşik modeller "yalnız görsel" sınıfını neredeyse hiç tahmin etmiyor; 106 örneğin yaklaşık 83'üne "ikisi de" diyor.
- **Uyuşmazlık zor grup:** Birleşik MLP uyumlu etiketlerde %83,5, farklı etiketlerde %51,8 doğru.

Aralıklar yalnızca geliştirme örneklemindeki belirsizliği yansıtır.

### E3. Katkının ablation deneyi (ana deney)

Temel model sabittir; yalnızca devretme sırası değişir.

| Kod | Devretme yöntemi | Neyi ayırır? |
|---|---|---|
| D0 | Rastgele | Alt sınır |
| D1 | En düşük güven (sıcaklıkla kalibre) | Standart çözüm |
| D2 | En yüksek entropi | Standart çözüm |
| D3 | Yalnız Jensen-Shannon uzaklığı | Öğrenmesiz uyuşmazlık yeterli mi? |
| D4 | Öğrenilen modül, yalnız C | **Ana kontrol** |
| D5 | Öğrenilen modül, C + R | **Önerilen yöntem** |
| D6 | D5'ten R alt gruplarını tek tek çıkar | Hangi ilişki bilgisi önemli? |
| D7 | Kusursuz sıralama | Üst sınır |

#### Temel modelin sabitlenmesi

Sınıf ağırlığı (1/sıklık)^tau biçiminde bir kez denendi. Kural sonuçlardan önce koda yazıldı: eğitim içi doğruluk kaybı en çok 1 puan ve macro-F1 kazancının %95 aralığı sıfırın üstünde. **tau = 0,5** seçildi. Geliştirmede doğruluk 0,740'tan 0,737'ye indi, macro-F1 0,561'den **0,620**'ye, "yalnız görsel" F1 0,069'dan **0,290**'a çıktı. Bundan sonra temel model değiştirilmez.

#### E3 ara sonuçları (geliştirme)

| Yöntem | %10 bütçede hata | %20 bütçede hata | %30 bütçede hata | AURC |
|---|---:|---:|---:|---:|
| D0 Rastgele | 0,263 | 0,263 | 0,263 | 0,263 |
| D1 En düşük güven | 0,223 | 0,191 | 0,160 | 0,114 |
| D2 Entropi | 0,225 | 0,195 | 0,162 | 0,115 |
| D3 Yalnız uyuşmazlık | 0,273 | 0,255 | 0,226 | 0,189 |
| D4 Öğrenilen, yalnız güven | 0,221 | 0,190 | 0,158 | 0,111 |
| **D5 Öğrenilen, güven + ilişki** | 0,221 | **0,180** | **0,151** | 0,110 |
| C + durum olasılıkları (H1b kontrolü) | 0,219 | 0,183 | 0,153 | 0,110 |
| D7 Kusursuz | 0,182 | 0,079 | 0,000 | 0,038 |

- **H1 koşulları geliştirmede kıl payı sağlandı:** D5 - D4 = -1,04 puan [-1,67; -0,23]. Bu, 1.732 otomatik kararda 18 daha az hata demektir.
- **Etki bütçeye bağlı:** %10'da fark yok (-0,05 puan), %30'da aralık sıfırı içeriyor (-0,79 [-1,58; 0,26]). AURC farkının aralığı da sıfırı içeriyor.
- **Mekanizma gösterilemedi:** D5 ile H1b kontrolü arasındaki fark -0,33 puan [-0,96; 0,38]. Jensen-Shannon uzaklığını veya CLIP benzerliğini çıkarmak sonucu bozmuyor. Kazanç büyük ölçüde sınıf olasılıklarından geliyor olabilir.
- **Uyuşmazlık tek başına kötü bir devretme sinyali** (D3): farklı etiketli paylaşımları daha çok seçiyor, ama temel modelin hatalarını iyi bulmuyor.
- **H3 desteklenmiyor:** uyuşmazlık ve uyum gruplarındaki farkların farkı +1,0 puan [-0,8; 3,0]; beklenen yön negatifti.

H1b, bu geliştirme sonuçları görüldükten sonra ve test kümesi açılmadan önce eklendi. H1'in tanımı değişmedi. Seçilen D4 ve D5 modülleri lojistik regresyon olduğu için belirlenimcidir; seed değişkenliği yoktur.

H1 yalnızca **D5 - D4** farkıyla sınanır. D5'in D1 ve D2'yi de geçip geçmediği ayrıca raporlanır; geçemiyorsa öğrenilen modülün pratik değeri yoktur.

### E4. Bozuk, eksik ve çelişen girdiler

| Koşul | Gerçek hayattaki karşılığı | Beklenen davranış |
|---|---|---|
| Görsel yok / metin yok | Yüklenmeyen dosya, yalnız fotoğraf | Eksikliği bildir, kalan kaynağı değerlendir |
| Bulanıklık, düşük çözünürlük, yoğun JPEG (3 şiddet) | Mesajlaşma uygulamasında sıkışan görsel | Devretme şiddetle artmalı |
| Metnin ilk %50 / %25'i | Kesilmiş paylaşım | Devretme artmalı |
| Aynı afetten başka paylaşımın görseli | Yanlış eklenen, inandırıcı görsel | Zor uyuşmazlık testi |
| Başka afetten görsel | Eski veya alakasız fotoğraf | Kolay uyuşmazlık testi |

Eksik girdi için ayrı doğruluk hedefi mevcut modalitenin etiketidir. Takas edilen görselde kanıt durumu, metnin etiketi ile **yeni görselin kendi etiketinden** kurulur. Bu etiket görselin o metne ait olup olmadığını göstermez; bu yüzden takas edilen çiftlerin devretme oranı ayrıca ölçülür.

Hem sabit bütçe hem de geliştirme kümesinde seçilmiş **sabit eşik** raporlanır. Sabit bütçe her zaman %20 devrettiği için H4'ü tek başına sınayamaz.

#### E4 ara sonuçları (geliştirme kümesinden 1.000 paylaşım, D5)

| Koşul | Temel hata | Sabit eşikte devretme | Otomatik kararlarda hata |
|---|---:|---:|---:|
| Temiz | %26,8 | %20,3 | %18,3 |
| JPEG, en ağır | %32,1 | %22,9 | %24,5 |
| Düşük çözünürlük, hafif / en ağır | %31,1 / %62,5 | %20,4 / %15,0 | %23,1 / %61,2 |
| Bulanıklık, hafif / en ağır | %39,5 / %65,6 | %20,4 / **%11,9** | %33,3 / **%65,3** |
| Metnin %50'si / %25'i | %44,0 / %62,7 | %26,7 / %21,9 | %36,0 / %59,3 |
| Aynı afetten yanlış görsel | %32,9 | %21,3 | %23,8 |
| Başka afetten yanlış görsel | %32,0 | %20,8 | %23,5 |

- **H4 genel olarak desteklenmiyor.** Devretme yalnızca metnin yarısı kesildiğinde (+6,4 puan) ve en ağır JPEG'de (+2,6 puan) güvenilir biçimde arttı. Ağır bulanıklıkta **8,4 puan azaldı**.
- **Neden:** Model kanıtın okunamamasını kanıtın yokluğu sanıyor. En ağır bulanıklıkta 1.000 paylaşımın 806'sına "yalnız metin" diyor (gerçekte 237) ve ortalama güveni 0,70'ten 0,73'e çıkıyor.
- **Yanlış görseli devretme modülü fark etmiyor** (temiz-takas ayrımında AUROC 0,55-0,56). **CLIP benzerliği tek başına ayırıyor:** aynı afette 0,87, başka afette 0,96. Yani çapraz modal bilgi var, fakat temiz veride hata tahmini için eğitilen modül onu kullanmayı öğrenmiyor.
- **Eksik modalite:** Tek başlığa geçmek, sıfır vektörü vermekten daha az hata yapıyor (görsel yokken %18,6 / %24,3; metin yokken %11,4 / %15,7), ama yalnızca %3 devrediyor.

Bozulmuş görselde hedef, özgün görselin etiketidir; en ağır düzeylerde bir insan da göremeyebilir. Bu durumda beklenen doğru davranış devretmektir.

### E4b. Girdi güvenlik denetimi (keşifsel)

E4 sonuçları görüldükten sonra, test kümesi açılmadan önce eklendi. H1-H4'ü değiştirmez, doğrulayıcı hipotez sayılmaz. Aşağıdaki kural denetim çalıştırılmadan önce yazıldı.

- **Netlik:** Kısa kenarı 224 piksele getirilen gri görselde Laplace varyansı / parlaklık varyansı. Kontrasta bölmek, soluk ama net görsellerin elenmesini azaltır. Ham Laplace varyansı yalnızca karşılaştırma için raporlanır.
- **Uyuşma:** Metin ve görselin CLIP kosinüs benzerliği.
- **Eşik:** Her ölçünün temiz **eğitim** kümesindeki en düşük %5'i. İkisinden biri eşiğin altındaysa paylaşım insana gider. Duyarlılık için %1 ve %2,5 de raporlanır; seçim için kullanılmaz.
- **Aynı bütçe:** Toplam inceleme %20'de kalır. Önce denetime takılanlar, kalan yere D5'in en riskli buldukları gider. Sabit eşik deneyinde D5 eşiği, denetimle birlikte temiz veride toplam %20 olacak biçimde yeniden ayarlanır.
- **Karışık akış:** Paylaşımların %10'u bozulur (en ağır bulanıklık, en ağır düşük çözünürlük, aynı afetten ve başka afetten yanlış görsel; eşit olasılıkla), %90'ı temiz kalır.
- **Kabul kuralı:** Denetim son sisteme ancak iki koşul birlikte sağlanırsa girer: (a) temiz veride %20 bütçedeki hata en çok 1 puan artar; (b) karışık akışta otomatik kararların hatası azalır ve farkın %95 aralığı sıfırın altında kalır.

#### E4b sonucu: denetim reddedildi

| %20 toplam bütçe | Yalnız D5 | Denetim %1 | Denetim %2,5 | **Denetim %5 (ana)** |
|---|---:|---:|---:|---:|
| Temiz geliştirmede otomatik hata | %18,0 | %18,7 | %19,9 | **%21,5** |
| Karışık akışta otomatik hata | %21,1 | %21,9 | %23,3 | **%25,2** |
| Karışık akışta insana gitmeyen bozuk paylaşım | %82,9 | %25,4 | %20,2 | **%15,5** |

- **İki kabul koşulu da sağlanmadı:** temiz veride hata +3,5 puan [2,4; 4,6], karışık akışta +4,1 puan [2,0; 6,3]. Denetim son sisteme girmiyor; keşifsel, olumsuz sonuç olarak raporlanacak.
- **Denetim bozuk girdiyi buluyor:** netlik ölçüsü bulanıklık ve düşük çözünürlüğü AUROC 0,99 ve üstüyle, CLIP benzerliği yanlış görseli 0,87-0,96 ile ayırıyor. JPEG bozulmasını netlik ölçüsü görmüyor (0,51-0,53).
- **Neden yine de zararlı:** Temiz veride takılan paylaşımların hata oranı (%25,4) ortalamayla (%26,3) aynı. Denetim, D5'in hata yakalayan yerlerini sıradan paylaşımlara harcıyor. Karışık akışta bozuklardan gelen hata 1.000 paylaşımda yaklaşık 36'dan 5'e inerken temizlerden gelen hata 132'den 197'ye çıkıyor.
- **Eşik taşınabilirliği:** görülmemiş afette takılma oranı %3,2 ile %16,3 arasında.
- **Sınırlar:** Sonuç %10 bozulma payı, %20 bütçe ve seçilen dört ağır bozulma için geçerlidir. Takas edilen çiftte ölçülen hata yalnızca etiket hatasıdır; görselin metne ait olmamasının kendi zararını içermez.

%1 ve %2,5 eşikleri de karışık akışta hatayı azaltmadı. Sonuç görüldükten sonra yeni eşik veya ölçü denenmedi.

### E5. Görülmemiş afet
Her turda bir afet eğitim, ayar seçimi ve kalibrasyondan tamamen çıkarılır (7 tur). Makro ortalama, en kötü afet ve sabit eşikte gerçekleşen devretme oranı verilir. "Yalnız görsel" sınıfı İran-Irak depreminde 2, Sri Lanka selinde 23 örnektir; afet bazında bu sınıf için kesin sonuç çıkarılmaz.

#### E5 ara sonuçları

Her turda model diğer altı afetin eğitim bölümüyle kuruldu; dışarıdaki afetin eğitim ve geliştirme kayıtlarında ölçüldü. Sabit eşik de yalnızca kaynak afetlerden geldi.

| Dışarıdaki afet | Kayıt | Doğruluk | D4, %20 bütçede hata | D5, %20 bütçede hata | D5, sabit eşikte devretme |
|---|---:|---:|---:|---:|---:|
| Kaliforniya yangınları | 1.255 | %64,9 | %29,5 | %26,9 | %31,6 |
| Harvey kasırgası | 3.734 | %73,9 | %19,3 | %17,6 | %17,6 |
| Irma kasırgası | 3.797 | %68,0 | %25,9 | %25,7 | %24,0 |
| Maria kasırgası | 3.847 | %65,5 | %29,1 | %28,8 | %22,3 |
| İran-Irak depremi | 479 | %72,4 | %18,8 | %17,8 | %24,0 |
| Meksika depremi | 1.166 | %72,6 | %21,3 | %20,7 | %22,0 |
| Sri Lanka seli | 888 | %84,4 | %7,5 | %8,2 | %9,1 |
| **Makro ortalama** | | **%71,7** | **%21,6** | **%20,8** | **%21,5** |

- **D5'in D4'e üstünlüğü görülmemiş afetlerde de sürüyor:** -0,82 puan [-1,30; -0,44], yedi afetin altısında aynı yönde. Yön tutarlı, büyüklük 1 puanlık eşiğin altında.
- **H1b yine desteklenmiyor:** kontrolle fark -0,24 puan [-0,60; 0,12].
- **Sabit eşik afetler arasında taşınmıyor:** hedef %20 iken gerçekleşen oran %9 ile %32 arasında. Operatörün iş yükü yeni bir afette öngörülemez.
- Aynı geliştirme kayıtlarında, afeti eğitimde görmüş modele göre doğruluk kaybı 0,7-4,5 puandır.

### E6. Etiket güvenilirliği
Veri setindeki etiketleyici güvenleri kullanılarak ana sonuç yüksek güvenli test alt kümesinde tekrarlanır. Alt küme eşiği geliştirme kümesinde önceden belirlenir.

Ayrıca **geliştirme kümesinden** 100 uyuşmazlık örneği elle dört gruba ayrılır: tamamlayıcı, alakasız görsel, gerçek çelişki, etiket hatası. Farklı etiket, kaynakların birbirini yalanladığı anlamına gelmez; bu oran raporun yorumunu belirler. Tek etiketleyici sınırlılığı yazılır.

### E7. İnsan hatasına duyarlılık
İnceleyen kişinin doğruluğu %100, %90 ve %80 varsayılarak insan + sistem doğruluğu hesaplanır. Gerçek operatör deneyi yapılmadığı belirtilir.

### E8. Kaynak ölçümü
i7-1165G7 işlemcide, tekli girdiyle: ortanca ve p95 gecikme, en yüksek RAM, eğitilen parametre sayısı, disk boyutu. CLIP ve sonraki katmanlar ayrı ölçülür. 20 ısınma ve 200 ölçüm çağrısı kullanılır.

#### E8 sonuçları (i7-1165G7, GPU yok, tekli girdi, 200 ölçüm, iki tur)

| Kurulum | Ortanca | p95 | En yüksek RAM | İşlemci süresi | Test hatası, %20 bütçe |
|---|---:|---:|---:|---:|---:|
| Yalnız metin | 40-41 ms | 49-53 ms | 0,60 GB | 0,15 s | %30,5 |
| Yalnız görsel | 126-127 ms | 149-150 ms | 0,80 GB | 0,49 s | %25,6 |
| **Tüm sistem (D5)** | **166-169 ms** | **197-204 ms** | **0,96 GB** | **0,65 s** | **%18,2** |

- Sürenin yaklaşık %99'u CLIP ve görsel hazırlığıdır. Sınıflandırıcı 0,5 ms, devretme modülü 1,3 ms ekler.
- Eğitilen parametre 5.140 (sınıflandırıcı 4.100, tekli başlıklar 1.026, devretme 14), dosya 23 KB. Donuk CLIP 151,3 milyon parametre, 577 MB.
- Tek modaliteli hata, aynı ailedeki lojistik regresyonun en düşük güvene göre devretmesidir. RAM'e yaklaşık 0,40 GB Python ve kütüphane yükü dahildir.

### E9. Hata analizi
Yüksek güvenle otomatik verilen 50 yanlış karar incelenir: metin içeren görsel, eski fotoğraf, ironi, reklam veya bağış çağrısı, çok kısa metin, etiket hatası. Özellikle **"hiçbiri" denilen ama en az bir kaynağı bilgilendirici olan** paylaşımlar ayrıca sayılır; kullanıcı için en maliyetli hata budur.

#### E9 inceleme kuralı (test sonrası, keşifsel; örnekler görülmeden yazıldı)

- **Seçim:** %20 bütçede otomatik kalan yanlış kararlardan D5 riski en düşük 50 test paylaşımı. Kontrol olarak aynı risk aralığından seed 13 ile 25 doğru karar eklenir; 75 paylaşım karıştırılır.
- **Kör yargı:** Gerçek etiket, tahmin ve hangi grupta olduğu görülmeden metin ve görsele ayrı ayrı "afet yardımı için bilgilendirici mi?" kararı verilir. Ölçüt: hasar, yaralı veya kayıp, uyarı, ihtiyaç, yardım ve bağış, kurtarma ya da afetin durumu hakkında somut bilgi.
- **İşaretler:** görsel çoğunlukla yazı/afiş/ekran görüntüsü/harita; reklam veya bağış çağrısı; siyaset, yorum veya ironi; bağlamı eksik kısa metin; genel ya da afetle ilgisi belirsiz fotoğraf; kararsız kalınan metin veya görsel.
- **Karşılaştırma:** Yargı modelle aynıysa "etiket tartışmalı", gerçek etiketle aynıysa "model hatası", ikisi de değilse "belirsiz".
- **Sınır:** İncelemeyi tek değerlendirici olarak bir yapay zekâ asistanı (Claude) yapar; insan etiketinin yerine geçmez ve öğrenci tarafından gözden geçirilmelidir.

#### E9 sonuçları (test, %20 bütçe, 1.790 otomatik karar, 326 hata)

- **"Yalnız görsel" neredeyse hiç tanınmıyor:** Otomatik verilen 76 örneğin %84,2'si yanlış; 55'ine "ikisi de" deniyor. Metin afetten söz edince model onu bilgilendirici sayıyor.
- **En sık hatalar:** hiçbiri → yalnız metin 68, yalnız metin → ikisi de 61, yalnız görsel → ikisi de 55. Hataların %64'ünde metin kısmı, %46'sında görsel kısmı yanlış.
- **Kaçırılan bilgi:** "Hiçbiri" denen 350 otomatik kararın 58'inde (%16,6) en az bir kaynak bilgilendirici.
- **Etiketleyici güveni:** İki etiketi de tam güvenli paylaşımlarda hata %6,2, diğerlerinde %23,6. Bu fark hem etiket gürültüsünden hem örneklerin zorluğundan gelebilir.
- **Afet:** En yüksek hata Irma'da (%24,5), en düşük Sri Lanka'da (%3,0). Metin uzunluğunun etkisi küçük (%17-19).

**En güvenli 50 hatanın kör incelemesi** (model güveni 0,74-0,95):

| Yargı | Sayı |
|---|---:|
| Modelle aynı: etiket tartışmalı | 35 |
| Gerçek etiketle aynı: model hatası | 11 |
| İkisi de değil: belirsiz | 4 |

- 50 hatanın 44'ünde model "ikisi de" diyor; 27'sinde etiket "yalnız görsel".
- 11 model hatasının 8'i aynı türden: görsel hasar gösteriyor, metin ise yorum, ekonomi veya anma içeriyor.
- 25 doğru kontrolün 21'inde yargı etiketle aynı. 50 hatanın 18'inde değerlendirici kararsız kaldı.
- 11 görsel harita, afiş veya ekran görüntüsü.

Bu, en güvenli hataların bir bölümünün etiket sınırından geldiğini **düşündürür, kanıtlamaz**: tek değerlendirici bir yapay zekâdır ve modelle benzer eğilimler taşıyabilir. Test etiketleri değiştirilmedi, sonuçlar yeniden hesaplanmadı.

## 7. İstatistik protokolü

- **Tekrar:** Rastgelelik içeren her model 5 seed ile eğitilir (13, 29, 47, 71, 97); ortalama ve standart sapma verilir.
- **Güven aralığı:** Test paylaşımları üzerinde 2.000 eşleştirilmiş bootstrap; aynı görsel dosyasını paylaşan 24 test kaydı kümeler hâlinde örneklenir; her örneklemde devretme sırası yeniden kurulur, 5 seed'in farkı ortalanır.
- **Bütçeler:** %10, %20, %30. Ana sonuç %20'dir; diğerleri ve risk-kapsam eğrisi (AURC) ikincildir.
- **Çoklu test:** Ana hipotez tektir. H1b ve H2-H4 için Holm düzeltmesi uygulanır.
- **Ayar seçimi:** Tüm yöntemler aynı sayıda ayar denemesi alır.
- **Dondurma:** Test kümesi açılmadan önce kod ve ayarlar etiketlenir (`pre-test`).

### Test ölçümünün kesin kuralları (test açılmadan önce yazıldı)

`scripts/13_final_evaluation.py --split test` bir kez çalışır; dosyalar `pre-test` etiketinden farklıysa veya sonuç dosyası varsa başlamaz. Aynı betik geliştirme kümesinde prova edildi ve kayıtlı sonuçları yeniden üretti.

- **Kapsam:** E1-E3 testteki 2.237 paylaşımın tümünde, E4 geliştirmedeki gibi seed 13 ile seçilen sabit 1.000 test paylaşımında. E5 test kullanmaz, E4b reddedildiği için ölçülmez.
- **Sabit eşik:** Temiz geliştirme kümesinin en riskli %20'sini ayıran D4 ve D5 eşikleri teste aynen taşınır.
- **H1:** D5 - D4 farkı en çok -1,0 puan **ve** %95 aralığı sıfırın altında.
- **H1b:** D5 - "C + durum olasılıkları" farkının %95 aralığı sıfırın altında.
- **H2:** Aynı ailedeki MLP'lerle sınanır; birleşik model hem yalnız metni hem yalnız görseli macro-F1'de geçmelidir (p, iki karşılaştırmanın büyüğüdür). Sınıf ağırlıklı temel model ağırlıksız tekli modellerle karşılaştırılmaz; ayrıca raporlanır.
- **H3:** D5'in D4'e göre hata farkı, uyuşmazlık grubunda uyum grubuna göre daha negatif olmalıdır (%95 aralık sıfırın altında).
- **H4:** D5'in sabit eşikte devretme artışının 13 bozuk koşul üzerindeki ortalaması sıfırın üstünde olmalıdır. `resized` yalnızca kontroldür. Koşullar ayrıca tek tek raporlanır.
- **Çoklu test:** H1b, H2, H3 ve H4 için iki yönlü bootstrap p değerlerine Holm düzeltmesi; düzeltilmiş p < 0,05 da gerekir.
- **Sonrası:** Sonuç ne olursa olsun model, özellik, ayar ve eşik değişmez. Sonradan yapılan her analiz "test sonrası, keşifsel" diye işaretlenir.

### Test sonuçları (tek ölçüm, `results/test_results.json`)

| Hipotez | Test tahmini | Holm p | Sonuç |
|---|---|---:|---|
| **H1** | D5 - D4 = -1,01 puan [-1,63; -0,17] | - | Koşul **kıl payı** sağlandı |
| H1b | +0,08 puan [-0,64; 0,74] | 1,000 | Desteklenmedi |
| H2 | Metne göre +0,120 [0,102; 0,138], görsele göre +0,076 [0,060; 0,094] | 0,004 | Desteklendi |
| H3 | +0,58 puan [-1,34; 2,66] | 1,000 | Desteklenmedi |
| H4 | Ortalama devretme artışı +0,05 puan [-1,67; 1,73] | 1,000 | Desteklenmedi |

- **H1'in büyüklüğü:** 1.790 otomatik kararda hata 344'ten 326'ya iniyor. Bir hata daha fazla olsaydı 1 puanlık eşik tutmazdı. Aralık 1 puandan küçük etkileri de içeriyor.
- **Mekanizma:** Güven + durum olasılıkları (%18,1) D5 (%18,2) ile aynı. CLIP benzerliğini çıkarmak hiçbir şeyi değiştirmiyor (0,00 puan). Kazancın çapraz modal ilişkiden geldiği söylenemez.
- **Standart çözüme karşı:** D5, entropiyi (D2) geçiyor (-1,73 puan), ama en düşük güveni (D1) %20 bütçede güvenilir biçimde geçmiyor: -0,89 puan [-1,57; 0,11]. %10 bütçede (-0,94 [-1,49; -0,20]) ve AURC'de fark sıfırı dışlıyor.
- **Basit modele karşı:** Birleşik MLP, yalnız en yüksek olasılıkla %20 bütçede %18,1 hata veriyor. Seçilen sistemin üstünlüğü bu bütçede hata değil, sınıf dengesidir: macro-F1 0,633'e karşı 0,568.
- **Bozuk girdi:** Ağır bulanıklıkta devretme yine azalıyor (%19,8'den %13,4'e), otomatik kararların %64,0'ı yanlış. Metin kesilince artıyor (+7,2 ve +3,6 puan).
- **Sabit eşik:** Geliştirmeden taşınan eşik testte %19,4 devretti (hedef %20).

Bundan sonra model, özellik, ayar ve eşik değişmez.

## 8. Uygulama sırası ve durma noktaları

1. **Veri doğrulama (tamamlandı):** Sayılar yeniden üretildi, görsel tekrarları listelendi.
2. **Pilot (tamamlandı):** 200 geliştirme paylaşımında CLIP tekli girdide ortanca 173 ms, p95 241 ms; 16'lı grupta saniyede 8,9 paylaşım; en yüksek RAM 1,01 GB. Tüm veri için tahmin 34 dakika; Colab gerekmiyor. Kesin kaynak ölçümü E8'de tüm sistemle yapılır.
3. **E1 ve E2 (tamamlandı).** Birleşik MLP basit referansı geçmedi; temel model olarak sınıf ağırlıklı lojistik regresyon sabitlendi.
4. **E3, geliştirme kümesinde (tamamlandı).** Ayarlar eğitim içinde seçildi; test açılmadan yeni ayar denenmez.
5. **E4 ve E5 provası (tamamlandı).** Girdi güvenlik denetimi (E4b) denendi ve önceden yazılan kurala göre reddedildi; son sistem D5'tir. Kod ve kurallar `pre-test` etiketiyle donduruldu, test bir kez açıldı ve E1-E4 ölçüldü (Bölüm 7).
6. **E8 ve E9 (tamamlandı).** Şekil ve tablo betikleri, rapor PDF'i ve sunum hazır. Yerel demo hazır (`scripts/18_demo.py`). Kalan: veri kümesi olmadan çalışan küçük örnek; E6 ve E7 yapılmadı.

**Zaman daralırsa kısaltılacaklar:** önce E7, sonra E6'nın elle inceleme kısmı (100 yerine 50), sonra E4'teki şiddet düzeyleri. E1, E2, E3, eksik/bozuk/çelişen girdi testlerinden en az birer koşul, E8 ve E9 hocanın zorunlu değerlendirmeleri olduğu için çıkarılmaz.

**Ortam:** Python 3.12.10 ve CPU sürümü PyTorch, OneDrive dışında ayrı bir sanal ortamda kuruludur. Sürümler `requirements.txt` dosyasında sabittir.

## 9. Demo

1. **Tipik örnek:** Metin ve görsel aynı hasarı gösterir; sistem "ikisi de" der ve otomatik karar verir.
2. **Bozuk örnek:** Aynı paylaşımın görseli başka bir görselle değiştirilir; devretme skorunun nasıl değiştiği gösterilir.
3. **Başarısız örnek:** E9'dan, sistemin güvenle yanıldığı gerçek bir durum.

Her örnek ilgili deney sonucuna bağlanır. Yedek ekran kaydı hazırlanır.

## 10. Hocanın şartlarıyla eşleşme

| Şart | Karşılığı |
|---|---|
| Gerçek problem, kullanıcı, başarı ölçütü | Bölüm 1 ve 5 |
| En az iki modalite | Metin + görsel |
| Özgünlük beyanı ve karşılaştırma tablosu | Bölüm 2 |
| Basit referans sistem | E1 |
| Tek modaliteli alternatifler | E2 |
| Katkının ablation'ı | E3 |
| Eksik, bozuk, çelişen girdi | E4 |
| Kalite ve kaynak ölçümü | E8 |
| Hata analizi | E9 |
| Tekrar ve rastgelelik | Bölüm 7 |
| Eğitim/kullanım girdisi farkı | Bölüm 3 |
| Demo ve yedek kayıt | Bölüm 9 |

## 11. Bilinen riskler

| Risk | Önlem |
|---|---|
| CandidateFusion-MKAN çok yakın | İddia yalnızca bütçeli devretme; sonuçlar farklı görev ve ölçüt kullandığı için doğrudan sayısal kıyas yapılmaz |
| CandidateFusion kodu yayımlanmamış (makale "kabulden sonra" diyor) | Yeniden üretildiği iddia edilmez; rapora sınırlılık olarak yazılır |
| D5 - D4 farkı küçük kalabilir | Önceden belirlenmiş yorum kuralı (Bölüm 5) |
| "Yalnız görsel" testte 121 örnek | Sınıf bazında güven aralığı; kesin iddiadan kaçınma |
| Etiket farkı gerçek çelişki olmayabilir | E6 elle inceleme; raporda "uyuşmazlık" terimi |
| Literatür taraması sınırlı | "İncelediğimiz çalışmalar arasında" ifadesi; † satırlarının tamamlanması |
