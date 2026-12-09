# Transfer Learning ile Çiçek Türleri Görüntü Sınıflandırma ve Model Karşılaştırması
https://colab.research.google.com/drive/18xpXPUTMxRId7KLKykdZ4xGLMH1Z_XRR?usp=sharing

Bu proje, derin öğrenmede **Transfer Learning (Öğrenme Aktarımı)** yöntemini kullanarak farklı çiçek türlerini görseller üzerinden sınıflandırmak ve iki farklı önceden eğitilmiş mimarinin (**MobileNetV2** ve **ResNet50**) performanslarını aynı veri seti üzerinde karşılaştırmak amacıyla geliştirilmiştir.

## Proje Özeti ve Mimari Akış

1. **Veri Hazırlığı:** 5 farklı çiçek sınıfından oluşan toplam 3.670 görüntü `%80` eğitim ve `%20` doğrulama (test) olarak ayrılmıştır. Görüntüler `224x224` piksel boyutuna getirilmiş ve performans optimizasyonu (`cache` ve `prefetch`) uygulanmıştır.
2. **Transfer Learning Uygulaması:** ImageNet veri seti üzerinde önceden eğitilmiş temel modellerin ağırlıkları dondurulmuş (`trainable = False`), son katmanları çıkarılarak yerine `GlobalAveragePooling2D`, `Dropout(0.2)` ve 5 sınıflı `Softmax` çıkış katmanları eklenmiştir.
3. **Eğitim ve Karşılaştırma:** Her iki model de `Adam` optimizasyon algoritması (`learning_rate=0.001`) ve `Sparse Categorical Crossentropy` kayıp fonksiyonu ile 10 epoch boyunca eğitilmiş; doğruluk, kayıp, parametre sayısı ve eğitim süresi açısından karşılaştırılmıştır.

---

## Kullanılan Teknolojiler ve Kurulum

* **Ortam:** Google Colab (T4 GPU Donanım Hızlandırıcı)
* **Dil ve Kütüphaneler:** Python 3, TensorFlow / Keras, NumPy, Pandas, Matplotlib

Projeyi çalıştırmak için `.ipynb` dosyasını Google Colab üzerinde açıp **Çalışma Zamanı > Tümünü Çalıştır** adımlarını izlemeniz yeterlidir. Veri seti kod içerisinden otomatik olarak indirilmektedir.

---

## Değerlendirme Soruları ve Yanıtları

### 1. Hangi problemi seçtiniz?
Doğa ve botanik alanında farklı çiçek türlerinin dijital görüntüler üzerinden otomatik olarak ayırt edilmesini amaçlayan **5 sınıflı bir görüntü sınıflandırma problemi** seçilmiştir.

### 2. Hangi veri setini kullandınız?
TensorFlow bünyesinde yer alan, toplam **3.670** adet renkli görüntüden ve **5 farklı sınıftan** (`daisy` - papatya, `dandelion` - karahindiba, `roses` - gül, `sunflowers` - ayçiçeği, `tulips` - lale) oluşan **Flower Photos (`tf_flowers`)** veri seti kullanılmıştır.
* **Veri Seti Bağlantısı:** `https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz`

### 3. Hangi hazır modeli kullandınız?
Çalışmada tek bir model yerine performans kıyaslaması yapabilmek adına ImageNet üzerinde önceden eğitilmiş iki farklı mimari kullanılmıştır:
* **MobileNetV2** (~2.26 milyon parametre)
* **ResNet50** (~23.59 milyon parametre)

### 4. Neden bu modelleri tercih ettiniz?
* **MobileNetV2:** Derinlemesine ayrılabilir evrişim (*depthwise separable convolutions*) yapısı sayesinde parametre sayısı çok düşük olan, donanım kaynaklarını verimli kullanan ve çok hızlı eğitilebilen hafif (mobil uyumlu) bir model olduğu için tercih edilmiştir.
* **ResNet50:** Derin artık bağlantıları (*residual connections*) sayesinde gradyan kaybolması sorununu önleyen ve karmaşık görsel detayları yakalamada yüksek başarı sunan güçlü bir mimari olduğu için kıyaslama amacıyla tercih edilmiştir.

### 5. Modelinizin elde ettiği başarı sonucu nedir?
Aynı veri seti ve hiperparametrelerle (10 epoch) gerçekleştirilen eğitim sonucunda elde edilen doğrulama (test) sonuçları aşağıdadır:

| Model Adı | Doğrulama Başarısı (%) | Doğrulama Kaybı (Loss) | Eğitim Süresi |
| :--- | :---: | :---: | :---: |
| **MobileNetV2** | `[%89.XX]` | `[0.XXXX]` | `[XX.X sn]` |
| **ResNet50** | `[%91.XX]` | `[0.XXXX]` | `[XX.X sn]` |

*(Not: ResNet50 daha derin katmanları sayesinde doğruluk oranında öne çıkarken, MobileNetV2 çok daha kısa eğitim süresi ve düşük bellek tüketimiyle yüksek verimlilik sağlamıştır.)*

### 6. Model hangi örneklerde hata yaptı?
* **Başarılı Tahminler:** Çiçeğin kadrajı net şekilde kapladığı, tekil ve yakın plan çekimlerde (örneğin gül, ayçiçeği ve karahindiba örneklerinde) modeller `%90 - %100` aralığında yüksek güven oranlarıyla doğru tahminler yapmıştır.
* **Hatalı Tahminler:** Modellerin yanıldığı örnekler incelendiğinde; arka plan karmaşasının yoğun olduğu (örneğin uzaktan ağaç dalı şeklinde çekilmiş bir lale fotoğrafının karahindiba olarak tahmin edilmesi) veya renk ve taç yaprağı yapısı birbirine çok benzeyen türlerin (örneğin beyaz arka planlı bir vazodaki küçük ayçiçeklerinin papatya olarak sınıflandırılması) karıştırıldığı gözlemlenmiştir.

### 7. Sizce uygulama nasıl geliştirilebilir?
* **Veri Artırma (Data Augmentation):** Eğitim setine rastgele döndürme (`RandomRotation`), yatay çevirme (`RandomFlip`) ve yakınlaştırma (`RandomZoom`) katmanları eklenerek modelin farklı açı ve ölçeklerdeki görsellere karşı genelleme yeteneği artırılabilir.
* **İnce Ayar (Fine-Tuning):** Dondurulan temel modellerin son birkaç evrişim bloğu eğitime açılarak çok düşük bir öğrenme oranı (`1e-5`) ile yeniden eğitilebilir; bu sayede ağırlıklar doğrudan çiçek veri setine optimize edilebilir.
* **Veri Setinin Zenginleştirilmesi:** Sınıf başına düşen görüntü sayısı artırılarak, farklı ışık koşulları ve karmaşık arka planlara sahip örnekler eklenerek hatalı sınıflandırmalar azaltılabilir.
