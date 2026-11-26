# Dashboard Klasterisasi Berita Kesehatan (NER-GA + K-Means)

Dashboard interaktif berbasis **Streamlit** untuk menampilkan hasil klasterisasi berita kesehatan Indonesia (CNN Indonesia) menggunakan kombinasi **TF-IDF**, **Named Entity Recognition (IndoBERT NER)**, seleksi fitur **Genetic Algorithm (GA)**, dan **K-Means Clustering**.

## Struktur Direktori

```text
dashboard-ner-ga-kmeans/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── hasil_klaster_dokumen.csv
    ├── tabel_perbandingan_4_model.csv
    ├── log_evolusi_ga.csv
    ├── laporan_evaluasi_ner.csv
    └── daftar_fitur_gabungan.csv
```

## Cara Menjalankan di Lokal

1. Salin 5 file CSV hasil Google Colab ke dalam folder `data/`.
2. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
