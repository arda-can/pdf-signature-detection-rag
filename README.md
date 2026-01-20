# 📑 PDF İmza Tespit Sistemi (PDF Signature Detection & RAG Pipeline)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv8](https://img.shields.io/badge/AI-YOLOv8-magenta)
![RAG](https://img.shields.io/badge/NLP-RAG%20Pipeline-green)

**PDF İmza Tespit Sistemi**, is an intelligent document processing pipeline designed to bridge the gap between **Computer Vision** and **NLP**. 

This project automatically detects handwritten signatures in PDF documents using **YOLOv8**, validates sensitive information (Turkish Identity Numbers), and processes the text into semantic chunks with vector embeddings for **Retrieval-Augmented Generation (RAG)** systems.

## 🚀 Key Features

* **✍️ Signature Detection (Computer Vision):** Utilizes a fine-tuned **YOLOv8** model to locate and classify handwritten signatures within documents with high precision.
* **🛡️ PII Validation (Data Privacy):** Implements regex and algorithmic validation to detect and verify **Turkish Identity Numbers (TCKN)**, ensuring sensitive data awareness.
* **🧩 Semantic Chunking (NLP):** Instead of arbitrary splitting, the system divides text based on paragraph structure to preserve semantic meaning.
* **vector Embedding Generation:** Converts processed text chunks into 384-dimensional vector embeddings using `sentence-transformers` (HuggingFace), ready for Vector Databases (e.g., Pinecone, ChromaDB).

## 🛠️ Tech Stack

* **Language:** Python
* **Computer Vision:** Ultralytics YOLOv8, OpenCV
* **PDF Processing:** PyMuPDF (Fitz)
* **NLP & Embeddings:** SentenceTransformers, Torch
* **Data Handling:** NumPy, JSON

## 📂 Project Structure

```text
PDF-Imza-Tespit-Sistemi/
│
├── src/
│   └── pipeline.py       # Main processing logic (ETL Pipeline)
├── data/
│   └── test_doc.pdf      # Input PDF files
├── models/
│   └── best.pt           # Custom trained YOLO model (optional)
├── outputs/
│   ├── images/           # Annotated pages with detected signatures
│   └── vector_db/        # JSON-based Vector Database & embeddings
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation