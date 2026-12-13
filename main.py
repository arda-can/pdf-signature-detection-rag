import fitz          # PDF işlemleri
import re            # Düzenli ifadeler
from ultralytics import YOLO  # AI imza tespiti
import os            # Dosya/klasör işlemleri
import shutil        # Klasör silme/taşıma
import json          # JSON veri kaydetme
from datetime import datetime  # Zaman damgası
import hashlib       # Metin hash oluşturma
import cv2           # Görüntü işleme
import numpy as np   # Sayısal hesaplamalar
from sentence_transformers import SentenceTransformer  # Vektör embedding

#Dosya Yolu
pdf_path = r"path\to\your\document.pdf"  # PDF dosya yolu buraya
pdf_dir = os.path.dirname(pdf_path)
resim_klasoru = os.path.join(pdf_dir, "resim")
vektor_klasoru = os.path.join(pdf_dir, "vektor_db")

#Dosyalar Temizleme
def klasorleri_temizle():
    print("Eski dosyalar temizleniyor")
    for klasor in [resim_klasoru, vektor_klasoru]:
        if os.path.exists(klasor):
            shutil.rmtree(klasor)
            print(f"   {klasor}/ silindi")
    os.makedirs(resim_klasoru, exist_ok=True)
    os.makedirs(vektor_klasoru, exist_ok=True)
    print("Temiz klasörler oluşturuldu\n")

klasorleri_temizle()

#Model
def load_model():
    try:
        if os.path.exists("best.pt"):
            print("İmza modeli (best.pt) yüklendi")
            return YOLO("best.pt")
        else:
            print("Varsayılan YOLOv8n modeli yüklendi")
            return YOLO("yolov8n.pt")
    except Exception as e:
        print(f"Model yükleme hatası: {e}")
        raise

def load_embedding_model():
    models = [
        'emrecan/bert-base-turkish-cased-mean-nli-stsb-tr', 
        'paraphrase-multilingual-MiniLM-L12-v2',
        'all-MiniLM-L6-v2'
    ]
    last_err = None
    for model_name in models:
        try:
            model = SentenceTransformer(model_name)     # Model yüklemeyi dene
            print(f"Embedding modeli yüklendi: {model_name}") 
            model._loaded_name = model_name  # rapor için sakla
            return model
        except Exception as e:
            last_err = e
            continue
    print(f"Hiç embedding model yüklenemedi: {last_err}")
    raise RuntimeError("Embedding modeli açılamadı")

model = load_model()
embedding_model = load_embedding_model()

#TC
def tc_kimlik_dogrula(tc: str) -> bool:
    if not re.fullmatch(r"[1-9]\d{10}", tc):
        return False
    digits = list(map(int, tc))
    if digits[0] == 0:

        return False
    # 10. hane
    c10 = ((sum(digits[0:9:2]) * 7) - sum(digits[1:8:2])) % 10
    if c10 != digits[9]:
        return False
    # 11. hane
    c11 = (sum(digits[:10])) % 10
    return c11 == digits[10]

#if not re.fullmatch(r"[1-9]\d{10}", tc):
#return False
#burası ilk 11 haneli tc nin ilk 9 una bakadar ve string ifade var ise false çeker bide ilk hane 0 olamaz
#10 da tek sayılar toplanıyo sonra 7 ile çarpılır ve çift sayılar toplanır çıkarılı %10 alınır kalan sayı 10 hane o sayıdır dogruysa true döner
#11 ise tüm haneler toplanır ve %10 alınır kalan sayı 11 hane o sayıdır



#Metin
def paragraf_ayir(metin):
    paragraflar = re.split(r'\n\s*\n|\r\n\s*\r\n|\n\n+', metin)
    temiz_paragraflar = []
    for p in paragraflar:
        p = p.strip() # Başındaki ve sonundaki boşlukları temizle
        if len(p) > 20: # karakter sayısı 20den kısa olanı atlama
            p = re.sub(r'\n+', ' ', p)
            p = re.sub(r'\s+', ' ', p)
            p = re.sub(r'[^\w\s.,!?;:()\-\'"âçêğıîöşûüÂÇĞIİÖŞÜ]', ' ', p)  #karekter filtreleme 
            p = re.sub(r'\s+', ' ', p).strip()
            if len(p) > 20:
                temiz_paragraflar.append(p)
    return temiz_paragraflar

def chunk_olustur(paragraflar, sayfa_no):
    chunks = []
    for idx, paragraf in enumerate(paragraflar):  #enumerate her elemana otomatik sıra numarası verir #idx 0dan başlama sağlar 
        chunks.append({
            "text": paragraf,
            "type": "paragraf",
            "paragraf_no": idx + 1
        })
    return chunks

def chunk_id_olustur(chunk_data, sayfa_no, chunk_index):
    text_hash = hashlib.md5(chunk_data["text"].encode('utf-8')).hexdigest()[:8] # 8 karakterli hash :8 görevi
    #hashlib.md5 MD5 hash algoritması ile şifreleme herhangi bir veriyi 16byte sabit uznlukta bir hash değerine dönüştürür
    #hashdigest kodu 16'lık sisteme çevirir
    return f"s{sayfa_no:02d}_p{chunk_index:02d}_{text_hash}"

def chunk_metadata_olustur(chunk_data, sayfa_no, chunk_index, total_chunks, tc_list=None, imza_sayisi=0):
    text = chunk_data["text"]
    kelimeler = text.split()
    t = text.lower()
    if any(k in t for k in ['imza', 'onay', 'kabul']):
        content_type = "imza_alani"
    elif any(k in t for k in ['tc', 'kimlik']):
        content_type = "kimlik_bilgisi"
    else:
        content_type = "genel"
    return {
        "sayfa_no": sayfa_no,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "chunk_type": "paragraf",
        "paragraf_no": chunk_data.get("paragraf_no"),
        "karakter_sayisi": len(text),
        "kelime_sayisi": len(kelimeler),
        "content_type": content_type,
        "tc_kimlik": tc_list if tc_list else [],
        "imza_sayisi": imza_sayisi,
        "dosya_adi": os.path.basename(pdf_path),
        "olusturma_tarihi": datetime.now().isoformat()
    }

#imza
def imza_ara(page, page_num, model, output_dir):
    print(f"    Sayfa {page_num + 1} imza analizi")
    try:
        rect = page.rect
        imza_alani = fitz.Rect(0, rect.height*0.6, rect.width, rect.height)
        configs = [(4, 0.1), (6, 0.2), (8, 0.3), (3, 0.05), (10, 0.5)]
        # Zoom seviyeleri ve confidence değerleri
        # 1. karakter zoom seviyesi 2. karakter confidence değeri
        en_iyi_sonuc = None
        en_fazla_tespit = 0

        for zoom, conf in configs:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=imza_alani) 
                #get_pixmap pdfi görüntülemek için kullanılır
                #fitz.matrix büyültme matrixi x ve y olarak aynı zoom atma işlemi
                #clip pdf sayfasının belirli bir alanını kesmek için kullanılır
                if pix.width < 50 or pix.height < 20:
                    continue
                temp_path = os.path.join(output_dir, f"temp_z{zoom}_c{conf}.png")
                pix.save(temp_path)
                # Geçici dosya oluşturma yeri pdf görüntünü png formatında kaydet
                results = model(temp_path, conf=conf, verbose=False)
                # Model sonuçlarını işleme
                if results and results[0].boxes is not None:
                    tespit_sayisi = len(results[0].boxes)
                    if tespit_sayisi > en_fazla_tespit:
                        en_fazla_tespit = tespit_sayisi
                        en_iyi_sonuc = results[0]
                    print(f"        Z{zoom} C{conf}: {tespit_sayisi} imza")
                    # imza tespit etme en iyi seçimi bulma çıktı oluşturma burda yapılıyor
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                    # Geçici dosyayı sil    
            except Exception as e: #exception hata yakalama 
                print(f"Z{zoom} C{conf} hatası: {str(e)[:60]}") #{str(e)[:60]} ilk 60 karekteri gösterme
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except:
                    pass
                continue
            #Temizlik yeri 
                
        if en_iyi_sonuc and en_fazla_tespit > 0:
            # Güvenli kaydetme: plot() -> numpy -> imwrite
            output_path = os.path.join(output_dir, f"imza_sayfa_{page_num+1}.png")
            annotated = en_iyi_sonuc.plot()  # np.ndarray
            cv2.imwrite(output_path, annotated)
            # numpy dizisini görüntü dosyasına kaydet

            print(f"Sonuç: {en_fazla_tespit} imza tespit edildi (kaydedildi: {output_path})")
            return en_fazla_tespit
        else:
            print(f"        İmza bulunamadı")
            return 0
    except Exception as e:
        print(f"        Hata: {e}")
        return 0

#Veri Kaydetme
def vektor_db_kaydet(chunks_data):
    print("Vektör embedding'ler oluşturuluyor")
    texts = [chunk["text"] for chunk in chunks_data]
    embeddings = embedding_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    # convert_to_numpy=True: NumPy array formatında çıkış
    # normalize_embeddings=True: Vektörleri normalize et (0-1 aralığı)

    for i, chunk in enumerate(chunks_data):
        chunk["embedding"] = embeddings[i].tolist()
        chunk["embedding_dimension"] = embeddings.shape[1]
    # Chunk objesine "embedding" anahtarı ekle
    json_path = os.path.join(vektor_klasoru, "chunks_with_embeddings.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        # embedding'li chunk verilerini JSON dosyasına kaydetme


    
    stats = {
        "total_chunks": len(chunks_data),  # Toplam chunk sayısı
        "embedding_dimension": int(embeddings.shape[1]),  # Vektör boyutu (384)
        "embedding_model_name": getattr(embedding_model, "_loaded_name", str(embedding_model)), # Model adı
        "created_at": datetime.now().isoformat(),  # Oluşturulma zamanı 
        "embedding_shape": [int(x) for x in embeddings.shape] # Embedding matrisi boyutları
    }
    stats_path = os.path.join(vektor_klasoru, "embedding_stats.json")
    with open(stats_path, 'w', encoding='utf-8') as f:  #w dosya açma modularından write anlamına gelir
        json.dump(stats, f, ensure_ascii=False, indent=2)
        #Dosya kaydetme yeri

    print(f"Veritabanı kaydedildi: {json_path}")
    print(f"Embedding boyutu: {embeddings.shape[1]} boyutlu vektörler")

#Program
print("PDF Analiz Başlatılıyor...")
try:
    doc = fitz.open(pdf_path)
    print(f"PDF açıldı - {len(doc)} sayfa\n")

    all_chunks_data = []
    sayfa_istatistik = []  # rapor için

    for page_num in range(len(doc)):
        page = doc[page_num]
        metin = page.get_text()
        print(f"SAYFA {page_num + 1}")
       

        #TC Kimlik arama + doğrulama
        raw_tc_list = re.findall(r"\b[1-9][0-9]{10}\b", metin or "") # 11 haneli TC kimlik numaralarını bulma
        tc_list = [tc for tc in raw_tc_list if tc_kimlik_dogrula(tc)] 
        if tc_list:
            print(f"TC Kimlik(geçerli): {list(sorted(set(tc_list)))}")

        #İmza tespiti
        imza_sayisi = imza_ara(page, page_num, model, resim_klasoru)
        if imza_sayisi > 0:
            print(f"İmza: {imza_sayisi} adet")

        #Metin analizi
        if metin and metin.strip():
            paragraflar = paragraf_ayir(metin)
            if paragraflar:
                print(f"    {len(paragraflar)} paragraf bulundu")
                # Paragrafları chunk'lara ayırma
                chunk_objects = chunk_olustur(paragraflar, page_num + 1)
                print(f"    {len(chunk_objects)} chunk oluşturuldu")
                # Her paragrafı chunk objesine çevir
                for chunk_idx, chunk_obj in enumerate(chunk_objects):
                    chunk_id = chunk_id_olustur(chunk_obj, page_num + 1, chunk_idx + 1)
                    metadata = chunk_metadata_olustur(
                        chunk_obj, page_num + 1, chunk_idx + 1,
                        len(chunk_objects), tc_list, imza_sayisi
                    )
                    chunk_data = {"id": chunk_id, "text": chunk_obj["text"], "metadata": metadata}
                    all_chunks_data.append(chunk_data)
                    # chunk verileri benzersiz şekilde id ile eşleştirildi
                    # metadatalarda sayfa numarası, chunk numarası ve diğer bilgiler yer alıyor
                    # chunk data objeyi oluşturuyor
                    print(f"   P{chunk_idx + 1}: {chunk_obj['text'][:1000]}...")
                     # 1000 karakteri göster
            else:
                print(f"Paragraf bulunamadı")
                sayfa_istatistik.append({"sayfa": page_num+1, "paragraf": 0, "chunks": 0, "kelime": 0, "imza": imza_sayisi})
                continue
        else:
            print(f"    Metin yok")
            sayfa_istatistik.append({"sayfa": page_num+1, "paragraf": 0, "chunks": 0, "kelime": 0, "imza": imza_sayisi})
            continue

        #Sayfa istatistiği
        kelime_top = sum(len(c["text"].split()) for c in all_chunks_data if c["metadata"]["sayfa_no"] == page_num+1)
        #Bu sayfadaki tüm chunk'ların kelimelerini say
        chunk_say = sum(1 for c in all_chunks_data if c["metadata"]["sayfa_no"] == page_num+1)
        sayfa_istatistik.append({"sayfa": page_num+1, "paragraf": chunk_say, "chunks": chunk_say, "kelime": kelime_top, "imza": imza_sayisi})
        print()

        #c["metadata"]["sayfa_no"] == page_num+1 (sadece bu sayfa)
        #Her sayfa işlendikten sonra o sayfanın özet istatistikleri kaydedilir ve sonunda genel raporda kullanılır.


    doc.close()


    if all_chunks_data:
        print("ÖZET RAPOR")
        print(f"Toplam chunk: {len(all_chunks_data)}")

      
        tum_tc_list = []
        for chunk in all_chunks_data:
            if chunk["metadata"]["tc_kimlik"]:
                tum_tc_list.extend(chunk["metadata"]["tc_kimlik"])
        if tum_tc_list:
            print(f"Bulunan geçerli TC'ler: {sorted(list(set(tum_tc_list)))}")
        else:
            print(f"Geçerli TC kimlik numarası bulunamadı")

    
        toplam_imza = sum(c["metadata"]["imza_sayisi"] for c in all_chunks_data)
        print(f"Toplam imza tespit sayısı: {toplam_imza}")

        
        toplam_kelime = sum(c["metadata"]["kelime_sayisi"] for c in all_chunks_data)
        print(f"Toplam kelime sayısı: {toplam_kelime}")
        sayfa_bilgi = "; ".join([f"S{r['sayfa']}: chunks={r['chunks']}, kelime={r['kelime']}, imza={r['imza']}" for r in sayfa_istatistik])
        print(f"Sayfa özetleri -> {sayfa_bilgi}")

        # Vektör
        vektor_db_kaydet(all_chunks_data)
    else:
        print("Hiç veri bulunamadı")

except Exception as e:
    print(f"Sistem hatası: {e}")
    import traceback
    traceback.print_exc()

print("\nProgram bitti.")
