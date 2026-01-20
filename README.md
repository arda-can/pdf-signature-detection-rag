# 📑 PDF İmza Tespit Sistemi

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/AI-YOLOv8-magenta)
![NLP](https://img.shields.io/badge/NLP-Embedding-green)

**PDF İmza Tespit Sistemi**, PDF belgelerini analiz eden, içerisindeki imzaları yapay zeka ile tespit eden ve metinleri işleyerek vektör haline getiren gelişmiş bir veri işleme hattıdır.

Proje, **Bilgisayar Görüsü (Computer Vision)** ve **Doğal Dil İşleme (NLP)** tekniklerini bir arada kullanır.

## 🚀 Temel Özellikler

* **✍️ İmza Tespiti:** Eğitilmiş **YOLOv8** modeli ile belgelerdeki ıslak imzaların konumunu tespit eder.
* **🛡️ Hassas Veri Doğrulama:** Regex ve algoritma kontrolleriyle **TC Kimlik Numaralarını** doğrular.
* **🧩 Anlamsal Parçalama (Chunking):** Metinleri rastgele bölmek yerine paragraf yapısına göre anlamlı parçalara ayırır.
* **🤖 Vektörleştirme (Embedding):** Metin parçalarını `sentence-transformers` kullanarak yapay zeka modellerinin anlayacağı sayısal vektör formatına dönüştürür.

## 🛠️ Kullanılan Teknolojiler

* **Dil:** Python
* **Görüntü İşleme:** Ultralytics YOLOv8, OpenCV
* **PDF İşleme:** PyMuPDF (Fitz)
* **NLP:** SentenceTransformers, Torch

## 📂 Proje Yapısı

```text
PDF-Imza-Tespit-Sistemi/
│
├── src/
│   └── pipeline.py       # Ana işlem kodu
├── data/
│   └── test_doc.pdf      # Test edilecek PDF dosyası
├── models/
│   └── best.pt           # YOLO modeli
├── outputs/
│   ├── images/           # İmzası tespit edilen sayfalar
│   └── vector_db/        # Oluşturulan vektör verileri
├── requirements.txt      # Gerekli kütüphaneler
└── README.md             # Dokümantasyon
