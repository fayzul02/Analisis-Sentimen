# Proyek Analisis Sentimen Ulasan Aplikasi (3 Skema Model)

Proyek ini adalah implementasi *pipeline* *machine learning* dan *deep learning* untuk melakukan analisis sentimen pada ulasan pengguna aplikasi. Proyek ini membandingkan tiga skema pemodelan yang berbeda untuk mengklasifikasikan ulasan ke dalam tiga kategori sentimen: **positif**, **netral**, dan **negatif**.

Dataset yang digunakan tampaknya adalah ulasan aplikasi (berdasarkan *custom stopwords* seperti 'ml', 'moonton', 'game', dll., kemungkinan besar Mobile Legends), yang diambil dari Google Play Store.

## Fitur Utama
* **3 Kelas Sentimen**: Mengklasifikasikan ulasan menjadi `negatif`, `netral`, dan `positif`.
* **Preprocessing Teks Bahasa Indonesia**: Termasuk *case folding*, pembersihan karakter, dan *stopword removal* menggunakan Sastrawi + *custom stopwords*.
* **Perbandingan 3 Model**:
    1.  *Machine Learning* Klasik: **SVM** dengan fitur **TF-IDF**.
    2.  *Deep Learning* (RNN): **Bidirectional LSTM** dengan *Word Embeddings*.
    3.  *Deep Learning* (CNN): **CNN (Conv1D)** dengan *Word Embeddings*.
* **Visualisasi Data**: Termasuk distribusi sentimen, *confusion matrix*, dan kurva *training history* (Akurasi & Loss).
* **Inferensi Model**: Fungsi untuk memprediksi sentimen dari teks ulasan baru.
* **Penyimpanan Model**: Menyimpan semua model, *vectorizer*, dan *tokenizer* yang telah dilatih untuk *deployment*.

## Alur Kerja Proyek

1.  **Instalasi & Impor**: Memasang semua *library* yang diperlukan seperti TensorFlow, Sastrawi, dan Scikit-learn.
2.  **Data Loading**: Memuat dataset CSV (misalnya `mobile_legends_20kreviews...csv`).
3.  **Eksplorasi Data (EDA)**: Melihat distribusi skor (bintang 1-5) dan data yang hilang.
4.  **Labeling**: Membuat kolom `sentiment` berdasarkan kolom `score`:
    * **Negatif**: Skor 1 atau 2
    * **Netral**: Skor 3
    * **Positif**: Skor 4 atau 5
5.  **Preprocessing Teks**:
    * Mengubah teks menjadi *lowercase*.
    * Menghapus URL, *mention* (@), *hashtag* (#), angka, dan karakter spesial.
    * Menghapus *stopword* Bahasa Indonesia (Sastrawi) dan *stopword* kustom (cth: 'game', 'ml', 'moonton').
    * Menghapus ulasan yang terlalu pendek setelah dibersihkan.
6.  **Train-Test Split**: Membagi data menjadi 80% data latih dan 20% data uji.
7.  **Pemodelan & Pelatihan**: Melatih ketiga skema model (SVM, LSTM, CNN).
8.  **Evaluasi**: Mengevaluasi model menggunakan *Accuracy*, *Classification Report*, dan *Confusion Matrix*.
9.  **Perbandingan**: Membuat tabel dan plot perbandingan performa ketiga model.
10. **Inferensi**: Menguji model dengan contoh ulasan baru.
11. **Penyimpanan**: Menyimpan artefak model (file `.pkl` dan `.h5`).

## Dataset
Dataset yang digunakan adalah file CSV berisi ulasan pengguna. Kolom utama yang digunakan adalah:
* `reviewText`: Teks ulasan mentah dari pengguna.
* `score`: Peringkat bintang (1-5) yang diberikan pengguna.

Dataset ini dibersihkan dan dilabeli menjadi tiga kelas (`negatif`, `netral`, `positif`) selama proses *preprocessing*.

## Instalasi
Untuk menjalankan proyek ini, Anda memerlukan Python 3. Anda dapat menginstal semua *library* yang diperlukan menggunakan pip:

```bash
# Install library utama
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow

# Install library NLP
pip install sastrawi wordcloud nltk

# Install library tambahan (jika diperlukan untuk handling imbalanced data)
pip install imbalanced-learn

# Install library transformer (meskipun tidak digunakan di 3 skema ini)
pip install transformers torch
```

## Tiga Skema Pemodelan

### Skema 1: SVM + TF-IDF
* **Feature Extraction**: **TF-IDF Vectorizer** (dengan `max_features=5000`, `ngram_range=(1, 2)`) digunakan untuk mengubah teks menjadi representasi numerik.
* **Model**: **Support Vector Classifier (SVC)** dengan kernel linear.
* **Kelebihan**: Cepat dilatih, bagus untuk *baseline*, dan interpretasi fitur (kata) lebih mudah.

### Skema 2: Bidirectional LSTM
* **Feature Extraction**: **Word Embeddings** (Lapisan `Embedding` Keras) dengan `max_words=10000` dan `output_dim=128`.
* **Model**: Jaringan **Bidirectional LSTM** bertumpuk. Ini memungkinkan model untuk memahami konteks dari kedua arah (kiri-ke-kanan dan kanan-ke-kiri).
* **Arsitektur**: `Embedding` -> `Bidirectional(LSTM(64))` -> `Dropout` -> `Bidirectional(LSTM(32))` -> `Dropout` -> `Dense(64, 'relu')` -> `Dense(3, 'softmax')`.
* **Kelebihan**: Sangat baik dalam menangkap konteks sekuensial dan dependensi jangka panjang dalam teks.

### Skema 3: CNN (Convolutional Neural Network)
*Catatan: Skrip menyebut ini "CNN-LSTM Hybrid", namun arsitektur Keras yang didefinisikan di `PART 7` adalah model CNN murni untuk klasifikasi teks.*

* **Feature Extraction**: **Word Embeddings** (Sama seperti Skema 2).
* **Model**: **Convolutional Neural Network 1D (Conv1D)**.
* **Arsitektur**: `Embedding` -> `Conv1D(128, kernel_size=5, 'relu')` -> `GlobalMaxPooling1D` -> `Dense(128, 'relu')` -> `Dropout` -> `Dense(64, 'relu')` -> `Dense(3, 'softmax')`.
* **Kelebihan**: Sangat efisien dalam mengidentifikasi fitur lokal atau *n-grams* (frasa kunci) yang penting untuk sentimen, dan umumnya lebih cepat dilatih daripada LSTM.

## Hasil
Setelah menjalankan skrip, tabel perbandingan dan plot akan dihasilkan. Tabel ini merangkum akurasi pelatihan dan pengujian dari ketiga model.

**Contoh Tabel Perbandingan:**

| Model | Training Accuracy | Testing Accuracy | Feature Extraction | Algorithm Type |
| :--- | :---: | :---: | :--- | :--- |
| SVM + TF-IDF | XX.XX% | XX.XX% | TF-IDF | Traditional ML |
| LSTM + Embeddings | XX.XX% | XX.XX% | Word Embeddings | Deep Learning |
| CNN-LSTM Hybrid | XX.XX% | XX.XX% | Word Embeddings | Deep Learning |

Skrip juga akan menghasilkan *plot* visual yang membandingkan akurasi *testing* dan *training* untuk setiap model, serta *confusion matrix* individual.

## Cara Menjalankan
1.  **Kloning/Unduh Repositori**: Dapatkan semua file proyek.
2.  **Instal Dependensi**: Jalankan perintah `pip install` dari bagian [Instalasi](#instalasi).
3.  **Siapkan Dataset**: Pastikan file dataset CSV Anda (misal `stockbit_20kreviews_20251029_164638.csv`) berada di direktori yang sama dengan skrip atau *notebook*.
4.  **Jalankan Skrip/Notebook**:
    * Jika menggunakan **Jupyter Notebook/Google Colab**: Buka file `.ipynb` dan jalankan semua sel secara berurutan. Anda akan diminta untuk mengunggah file CSV jika menggunakan Colab.
    * Jika menggunakan **Skrip Python**: Jalankan dari terminal (pastikan bagian `files.upload()` di-edit atau diganti dengan path file lokal).
5.  **Lihat Hasil**: Hasil, plot, dan tabel perbandingan akan dicetak di *output*.
6.  **Gunakan Model**: Model yang disimpan (file `.h5` dan `.pkl`) siap digunakan untuk inferensi.

### Contoh Inferensi
Skrip menyediakan fungsi untuk menguji ulasan baru.

```python
# Contoh penggunaan (setelah model dilatih)
from nama_file_anda import predict_sentiment_svm, predict_sentiment_lstm, predict_sentiment_cnn

review_baru = "Game ini seru banget, grafisnya mantap!"

prediksi_svm = predict_sentiment_svm(review_baru)
prediksi_lstm = predict_sentiment_lstm(review_baru)
prediksi_cnn = predict_sentiment_cnn(review_baru)

print(f"Review: {review_baru}")
print(f"Prediksi SVM: {prediksi_svm.upper()}")
print(f"Prediksi LSTM: {prediksi_lstm.upper()}")
print(f"Prediksi CNN: {prediksi_cnn.upper()}")

# Output yang diharapkan:
# Review: Game ini seru banget, grafisnya mantap!
# Prediksi SVM: POSITIF
# Prediksi LSTM: POSITIF
# Prediksi CNN: POSITIF
```
MIT License © 2025 Fayzul Haq
