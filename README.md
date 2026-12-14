# Panorama Stitching — Görüntü Birleştirme

Aynı sahnenin farklı açılardan çekilmiş fotoğraflarını birleştirerek panorama oluşturan,
OpenCV tabanlı bir Python projesi.

Temel adımlar şunlardır:
1. SIFT, ORB veya AKAZE ile anahtar nokta tespiti ve eşleştirme.
2. Homografi hesabı.
3. Homografiye göre warp ve birleştirme.

Bu adımlar şu yöntemlerle geliştirilmiştir:
- Homografilerden kamera modeli (odak uzaklığı ve rotasyonlar).
- Demet ayarlaması (bundle adjustment) ve dalga düzeltme.
- Silindirik ve küresel izdüşüm.
- Pozlama dengeleme.
- Dinamik programlamayla dikiş bulma.
- Çok bantlı karıştırma.

![Girdi](docs/ornek_girdi.jpg)
![Panorama](docs/ornek_panorama.jpg)

*Yukarıda `ornek_veri.py` ile üretilen 5 sentetik görüntü ve birleştirilmiş panoraması görülüyor.*

## Özellikler

- **3 dedektör:** SIFT, ORB, AKAZE. Eşleştirmede Lowe oran testi ve çapraz kontrol kullanılır.
- **Sağlam homografi:** MAGSAC++ ya da RANSAC.
- **Otomatik sıra:** Fotoğraflar karışık sırada verilebilir. İlgisiz fotoğraflar atlanır.
- **Kamera modeli:** Odak uzaklığı homografilerden tahmin edilir, demet ayarlaması birikmiş hatayı dağıtır, dalga düzeltme ufku düzleştirir.
- **3 izdüşüm yüzeyi:** Silindirik, küresel ve düzlemsel.
- **Görünmez geçişler:** Pozlama dengeleme, dikiş bulma ve çok bantlı karıştırma.
- **Ölçüm:** Yeniden izdüşüm hatası, SSIM/PSNR, dikiş görünürlüğü ve aşama süreleri.
- **Web arayüzü (Streamlit),** komut satırı aracı ve 20 test.

## Kurulum

```bash
git clone https://github.com/<kullanici-adi>/panorama-stitching.git
cd panorama-stitching
pip install -r requirements.txt
```

> Daha önce `opencv-python` kurduysanız, `opencv-contrib-python` ile çakışmaması için
> önce `pip uninstall opencv-python` çalıştırın.

## Hızlı başlangıç

```bash
python ornek_veri.py                                  # veri/ornek/ altına 5 sentetik görüntü
python panorama.py veri/ornek/*.jpg -o panorama.jpg   # panoramayı oluştur
```

Kendi fotoğraflarınız için:

```bash
python panorama.py foto1.jpg foto2.jpg foto3.jpg -o panorama.jpg       # soldan sağa sırayla
python panorama.py fotograflar/*.jpg --order auto -o panorama.jpg      # sıra otomatik bulunur
python panorama.py fotograflar/*.jpg --debug sonuc/debug               # ara adım görselleri + metrikler
```

> `*.jpg` gibi joker ifadeleri Windows PowerShell'de de çalışır, çünkü dosyaları
> program kendisi bulur.

### Seçenekler

| Seçenek | Değerler | Açıklama |
|---|---|---|
| `--detector` | `sift` (varsayılan), `orb`, `akaze` | Anahtar nokta dedektörü |
| `--ratio` | 0.75 | Lowe oran testi eşiği |
| `--ransac` | `magsac` (varsayılan), `ransac` | Sağlam homografi kestirimi |
| `--projection` | `cylindrical` (varsayılan), `spherical`, `planar` | İzdüşüm yüzeyi |
| `--focal` | otomatik | Odak uzaklığı (px) |
| `--no-ba`, `--no-wave`, `--no-exposure` | | İlgili adımı kapatır |
| `--seam` | `dp` (varsayılan), `voronoi` | Dikiş bulma |
| `--blend` | `multiband` (varsayılan), `feather`, `none` | Karıştırma |
| `--order` | `given`, `auto` | Fotoğraf sırası |
| `--max-size` | 1600 | Çalışma çözünürlüğü (uzun kenar, px) |
| `--debug KLASÖR` | | Anahtar nokta, eşleşme, dikiş ve pozlama görselleri ile `metrikler.json` |

### Web arayüzü

```bash
streamlit run app.py
```

### Python'dan kullanım

```python
import cv2
from stitching import Config, stitch, load_images

images = load_images(["a.jpg", "b.jpg", "c.jpg"], max_size=1600)
result = stitch(images, Config(detector="sift", projection="cylindrical", order="auto"))
cv2.imwrite("panorama.jpg", result.panorama)
print(result.metrics["overlap"])        # örtüşme SSIM/PSNR
```

### Deneyler ve testler

```bash
python evaluate.py              # veri/ altındaki tüm setlerde karşılaştırmalar → sonuc/deneyler/
python -m pytest -q             # 20 test
```

`evaluate.py` her set için şu karşılaştırmaları yapar:
- Dedektörler.
- Oran testi eşiği.
- RANSAC ile MAGSAC.
- İzdüşüm yüzeyleri.
- Ablasyon (her adımı tek tek kapatarak).
- OpenCV `Stitcher` ile karşılaştırma.

## Yöntem

```
fotoğraflar
  └─► anahtar nokta tespiti (SIFT/ORB/AKAZE + CLAHE) ─► eşleştirme (k-NN, oran testi, çapraz kontrol)
  └─► homografi (MAGSAC/RANSAC) ─► sıra bulma (maksimum kapsayan zincir)
  └─► odak tahmini (Shum–Szeliski) ─► homografiden rotasyon ─► demet ayarlaması ─► dalga düzeltme
  └─► warp (silindir / küre / düzlem)
  └─► pozlama dengeleme ─► dikiş bulma (dinamik programlama) ─► çok bantlı karıştırma ─► kırpma
```

| Modül | İçerik |
|---|---|
| `stitching/features.py` | Dedektörler, CLAHE, oran testi ve çapraz kontrollü eşleştirme |
| `stitching/homography.py` | MAGSAC/RANSAC homografi, yeniden izdüşüm hatası, normalize DLT |
| `stitching/ordering.py` | Çift eşleştirme, otomatik sıra bulma |
| `stitching/camera.py` | Odak tahmini, rotasyonlar, demet ayarlaması, dalga düzeltme |
| `stitching/warping.py` | Homografi zinciri ve düzlemsel warp; silindirik/küresel izdüşüm |
| `stitching/blending.py` | Pozlama dengeleme, dikiş bulma, çok bantlı / ağırlıklı karıştırma |
| `stitching/crop.py` | Siyah kenarsız en büyük dikdörtgen |
| `stitching/metrics.py` | SSIM, PSNR, dikiş sıçraması, süre ölçümü |
| `stitching/visualize.py` | Ara adım görselleri |
| `stitching/pipeline.py` | Uçtan uca hat (`stitch()`) ve ayarlar (`Config`) |

## Gerçek fotoğraflarla sonuçlar

Telefonla elde çekilmiş 3, 4 ve 9 fotoğraflık setlerle elde edilen sonuçlar aşağıda.
Fotoğraflarda başka kişiler bulunduğu için veri seti depoya eklenmemiştir.

| Set | Fotoğraf | Bu proje | OpenCV Stitcher | Yeniden izdüşüm hatası (BA öncesi → sonrası) | Örtüşme SSIM |
|---|---|---|---|---|---|
| 3 fotoğraf | 3 | 3/3 birleşti | 2/3 | 67,4 → 2,4 px | 0,723 |
| 4 fotoğraf | 4 | 4/4 birleşti | 2/4 | 76,7 → 5,3 px | 0,718 |
| 9 fotoğraf (~200°) | 9 | 9/9 birleşti | 2/9 | 17,7 → 2,8 px | 0,757 |

OpenCV `Stitcher` her sette "başarılı" durum kodu döndürdü. Ancak eşleşme güveni düşük
bulduğu fotoğrafları uyarı vermeden dışarıda bıraktı. Bu durum yalnızca
`stitcher.component()` sorgulanarak fark edilebiliyor.

## Sınırlamalar

- **Paralaks:** Rotasyon modeli kameranın yer değiştirmediğini varsayar. Elde çekimde kameraya yakın nesnelerde hafif kırılmalar kalabilir.
- **Desteklenmeyen çekimler:** Yalnızca tek sıralı (yatay) panoramalar desteklenir. Çok satırlı ve 360° kapanan çekimler desteklenmez.
- **Hız:** Python gerçeklemesi, C++ ile yazılmış OpenCV Stitcher'dan yaklaşık 10–20 kat yavaştır.

## Kaynaklar

- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV, 2004.
- E. Rublee vd., "ORB: An efficient alternative to SIFT or SURF", ICCV, 2011.
- P. F. Alcantarilla vd., "Fast Explicit Diffusion for Accelerated Features in Nonlinear Scale Spaces", BMVC, 2013.
- M. A. Fischler, R. C. Bolles, "Random Sample Consensus", Comm. ACM, 1981.
- D. Barath vd., "MAGSAC++, a fast, reliable and accurate robust estimator", CVPR, 2020.
- M. Brown, D. G. Lowe, "Automatic Panoramic Image Stitching using Invariant Features", IJCV, 2007.
- H.-Y. Shum, R. Szeliski, "Construction of Panoramic Image Mosaics with Global and Local Alignment", IJCV, 2000.
- P. J. Burt, E. H. Adelson, "A Multiresolution Spline with Application to Image Mosaics", ACM ToG, 1983.
- R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2. baskı, 2004.
- Z. Wang vd., "Image Quality Assessment: From Error Visibility to Structural Similarity", IEEE TIP, 2004.

## Lisans

MIT. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
