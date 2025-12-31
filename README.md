# 🎯 OpenCV Nesne Tespiti (YOLOX)

OpenCVSharp ve YOLOX modeli kullanarak gerçek zamanlı nesne tespiti yapan bir konsol uygulamasıdır.

## 📋 Özellikler

- **Gerçek Zamanlı Tespit**: Kamera veya video dosyasından canlı nesne tespiti
- **YOLOX Modeli**: ONNX formatında YOLOX-Tiny model desteği
- **80 Sınıf Desteği**: COCO dataset sınıfları (insan, araba, köpek vb.)
- **Performans Optimizasyonu**: Frame skipping, GPU kullanımı
- **Letterbox Ön-İşleme**: Oran koruyarak görüntü yeniden boyutlandırma

## 🧮 Teknik Detaylar

### Model Parametreleri
| Parametre | Değer |
|-----------|-------|
| Giriş Boyutu | 416x416 |
| Confidence Threshold | 0.25 (tespit), 0.4 (çizim) |
| NMS Threshold | 0.45 |
| Frame Skip | Her 3. karede tespit |

### Sobel Operatörü (Post-process)
```
Gx = [-1, 0, 1]    Gy = [ 1,  2,  1]
     [-2, 0, 2]         [ 0,  0,  0]
     [-1, 0, 1]         [-1, -2, -1]
```

## 🛠️ Teknolojiler

| Teknoloji | Açıklama |
|-----------|----------|
| OpenCvSharp4 | OpenCV C# wrapper |
| ONNX Runtime | Deep learning inference |
| YOLOX-Tiny | Nesne tespit modeli |
| DNN Modülü | Neural network işleme |

## 📦 Gereksinimler

1. **YOLOX Model dosyası**: `yolox_tiny.onnx`
   - Assets klasöründe bulunmalı
   - [YOLOX Releases](https://github.com/Megvii-BaseDetection/YOLOX) sayfasından indirilebilir

2. **NuGet Paketleri**:
   ```
   Install-Package OpenCvSharp4
   Install-Package OpenCvSharp4.runtime.win
   ```

## 🚀 Kurulum ve Çalıştırma

### Kamera ile
```bash
dotnet run
```

### Video dosyası ile
```bash
dotnet run video.mp4
```

## 🎮 Kontroller

| Tuş | İşlev |
|-----|-------|
| `ESC` veya `Q` | Çıkış |

## 📁 Proje Yapısı

```
OpenCVNesne/
├── Assets/
│   └── yolox_tiny.onnx  # YOLOX model dosyası
├── Program.cs           # Ana uygulama mantığı
│   ├── Main()           # Giriş noktası, video döngüsü
│   ├── PostprocessYoloX() # NMS ve kutu çözümleme
│   ├── BuildGridsSafe() # Grid/stride hesaplama
│   └── LetterboxTopLeft() # Ön-işleme
└── OpenCVNesne.csproj   # Proje dosyası
```

## 📊 Tespit Edilen Sınıflar (80 COCO Sınıfı)

İnsan, Bisiklet, Araba, Motosiklet, Uçak, Otobüs, Tren, Kamyon, Tekne, Trafik Işığı, Yangın Musluğu, Dur İşareti, Park Sayacı, Bank, Kuş, Kedi, Köpek, At, Koyun, İnek, Fil, Ayı, Zebra, Zürafa, ...ve daha fazlası.

## ⚡ Performans İpuçları

- `DETECT_EVERY` değerini artırarak FPS yükseltilebilir
- Daha düşük çözünürlük ile daha hızlı işlem
- GPU desteği için CUDA backend kullanılabilir

## 👨‍💻 Geliştirici

Yazılım Mühendisliği 2. Sınıf - Haftalık Proje
