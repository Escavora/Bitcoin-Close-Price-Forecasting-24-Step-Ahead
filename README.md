# 🪙 Bitcoin Close Price Forecasting (24-Step Ahead)
## Multivariate Multi-Horizon Time Series Forecasting using Advanced Deep Learning

[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/scikitlearn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

Repository ini berisi proyek akhir untuk kelas **Membangun Proyek Deep Learning Tingkat Mahir** pada program **MBKM Coding Camp powered by DBS Foundation 2026**. Proyek ini membangun sistem peramalan harga Bitcoin (Close Price) berdimensi banyak (*multivariate*) untuk 24 jam ke depan (*24-step ahead multi-horizon*) menggunakan data historis jam-an (*hourly*) dari tahun 2017 hingga 2023.

---

## 📋 Daftar Isi
1. [Ringkasan Proyek](#-ringkasan-proyek)
2. [Dataset & Rekayasa Fitur](#-dataset--rekayasa-fitur)
3. [Arsitektur Model](#-arsitektur-model)
4. [Komponen Kustom (Custom Components)](#-komponen-kustom-custom-components)
5. [Proses Training Kustom (Custom Training Loop)](#-proses-training-kustom-custom-training-loop)
6. [Hasil Evaluasi & Analisis](#-hasil-evaluasi--analisis)
7. [Struktur Repositori](#-struktur-repositori)
8. [Panduan Instalasi & Penggunaan](#-panduan-instalasi--penggunaan)
9. [Identitas Penulis](#-identitas-penulis)

---

## 🔍 Ringkasan Proyek

Peramalan harga aset kripto seperti Bitcoin merupakan tantangan besar karena tingkat volatilitas yang tinggi, adanya *noise* yang intens, serta sifat non-stasioner pada data *time series*. Proyek ini bertujuan untuk menyelesaikan masalah tersebut dengan memprediksi harga penutupan (*Close Price*) Bitcoin untuk rentang waktu 24 jam ke depan secara simultan (*multi-horizon/multi-step ahead*).

Sebagai masukan, model menerima data historis sepanjang **72 jam ke belakang (3 hari)** yang mencakup indikator teknis dan volatilitas (*lookback window* = 72) untuk memproyeksikan **24 langkah ke depan (1 hari)** (*forecast horizon* = 24).

### 🛠️ Fitur Utama Proyek:
* **Multivariate Input**: Menggunakan 9 fitur gabungan dari harga historis, volume, indikator teknikal (RSI, MACD, ATR, KAMA), dan statistik bergulir (*rolling statistics*).
* **3 Model Deep Learning**: Membandingkan model **Baseline LSTM**, **Seq2Seq LSTM Functional** (dengan *Teacher Forcing*), dan **Seq2Seq LSTM Subclassing** (dengan *Cross-Attention*).
* **Custom Keras Layers & Loss Functions**: Implementasi kustom untuk *layer attention*, *dropout*, fungsi rugi berbobot waktu (*weighted horizon loss*), serta *callbacks* kustom.
* **Custom Training Loop (`tf.GradientTape`)**: Kontrol penuh atas pembaruan bobot (*weight updates*), *teacher forcing schedule*, evaluasi *validation step*, dan integrasi callback secara manual.

---

## 📊 Dataset & Rekayasa Fitur

Dataset yang digunakan berlokasi di `dataset/Bitcoin3.csv` yang berisi data transaksi jam-an (hourly) Bitcoin dari **21 September 2017 hingga 19 Oktober 2023** (total **53.150 baris data**).

![Data Historis Bitcoin](plot_historical_data.png)

### 📈 Rekayasa Fitur (9 Fitur Utama)
Untuk memberikan pemahaman tren dan volatilitas pasar kepada model, dilakukan *feature engineering* sehingga menghasilkan 9 fitur masukan berikut:
1. **`Close`** (Target Utama): Harga penutupan Bitcoin pada jam tersebut.
2. **`Volume_USDT`**: Volume transaksi dalam USD Tether.
3. **`RSI` (Relative Strength Index)**: Indikator momentum untuk mendeteksi kondisi *overbought* / *oversold*.
4. **`MACD_Hist`**: Selisih histogram MACD untuk menangkap perubahan arah tren pasar.
5. **`ATR` (Average True Range)**: Mengukur volatilitas pasar secara absolut.
6. **`KAMAO` (Kaufman's Adaptive Moving Average Oscillator)**: Rata-rata bergerak adaptif yang menyesuaikan diri dengan kebisingan pasar (*market noise*).
7. **`Close_RollMean_24`**: Rata-rata bergerak (*Rolling Mean*) harga Close selama 24 jam terakhir (tren jangka pendek).
8. **`Close_RollStd_24`**: Standar deviasi bergerak (*Rolling Standard Deviation*) harga Close selama 24 jam terakhir (volatilitas jangka pendek).
9. **`Close_RollMean_48`**: Rata-rata bergerak harga Close selama 48 jam terakhir (tren jangka menengah).

![Rolling Statistics](plot_rolling_statistics.png)

> [!IMPORTANT]
> **Pencegahan Data Leakage**: Normalisasi data menggunakan `MinMaxScaler(feature_range=(0, 1))`. Proses `fit` scaler **hanya dilakukan pada data Train**, kemudian objek scaler tersebut digunakan untuk men-`transform` data Validation dan Test agar tidak terjadi kebocoran informasi dari masa depan (*data leakage*).

---

## 🤖 Arsitektur Model

Proyek ini membangun dan membandingkan tiga arsitektur Deep Learning berbasis *Recurrent Neural Network* (RNN):

### 1. Baseline LSTM (Functional API)
Model ini memproses sequence 72 jam secara sekuensial dan memproyeksikan langsung 24 langkah ke depan (*one-shot*).
* **Layer LSTM Pertama**: 128 unit, menghasilkan sekuens output (`return_sequences=True`).
* **Custom Dropout**: Rate 0.2.
* **Layer LSTM Kedua**: 64 unit, menghasilkan sekuens output.
* **Custom Multi-Head Attention**: 4 heads, proyeksi dimensi `d_model=64`. Dilengkapi *Residual Connection* dan *Layer Normalization*.
* **Global Average Pooling**: Meringkas dimensi waktu sekuens menjadi representasi vektor statis.
* **Dense Layers**: Hidden `CustomDenseLayer` dengan 64 unit (aktivasi ReLU), diikuti output `CustomDenseLayer` dengan 24 unit (aktivasi Linear) untuk prediksi 24 langkah sekaligus.

### 2. Seq2Seq LSTM Functional (Encoder-Decoder)
Arsitektur encoder-decoder klasik yang dirancang untuk tugas pemetaan sekuens-ke-sekuens (*sequence-to-sequence*).
* **Encoder**: Memproses input sequence `(72, 9)` dengan LSTM 2-layer + *Self-Attention*, lalu meneruskan *hidden state* ($h$) dan *cell state* ($c$) terakhir sebagai kondisi awal (*initial state*) Decoder.
* **Decoder**: Memproses input target bergeser (*Teacher Forcing*) dengan dimensi `(24, 1)`. Output dari Decoder LSTM diperkaya dengan *Self-Attention* sebelum diproyeksikan ke output berdimensi 1 di setiap langkah waktu.

### 3. Seq2Seq LSTM Subclassing (dengan Cross-Attention)
Model tingkat mahir yang mengimplementasikan class turunan dari `tf.keras.Model` untuk integrasi mekanisme *Cross-Attention* dinamis.
* **Encoder**: Mengembalikan seluruh sekuens output (`enc_out`) beserta state akhir.
* **Decoder**: Menggunakan sekuens output dari decoder LSTM (`dec_out`) sebagai *Query*, sedangkan output dari encoder (`enc_out`) bertindak sebagai *Key* dan *Value*.
* **Cross-Attention**: Menghitung skor kecocokan antara representasi decoder di setiap langkah masa depan dengan seluruh 72 jam riwayat historis encoder:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_{model}}}\right)V$$
  Mekanisme ini memungkinkan decoder untuk secara selektif "mengingat" waktu-waktu penting di masa lalu saat memprediksi harga di langkah tertentu di masa depan.

---

## 🧩 Komponen Kustom (Custom Components)

Semua komponen utama dalam model ini dibangun secara kustom dengan mewarisi kelas dasar TensorFlow/Keras untuk melatih kemampuan rekayasa model tingkat lanjut:

### Custom Layers
* **`CustomDenseLayer`**: Mengimplementasikan operasi linear $y = \sigma(Wx + b)$ dengan inisialisasi bobot kustom serta penanganan konfigurasi layer untuk pemuatan model kembali (*serialization*).
* **`CustomMultiHeadAttention`**: Pembagian Query, Key, dan Value ke dalam beberapa *attention heads*, penghitungan *scaled dot-product attention*, penggabungan kembali (*concatenation*), dan proyeksi linear output secara manual tanpa memanfaatkan API bawaan Keras.
* **`CustomDropout`**: Mengatur penonaktifan unit secara acak selama training berdasarkan flag boolean `training` dan mempertahankan perilaku deterministik saat fase evaluasi.

### Custom Loss Functions
* **`CustomMAELoss`**: Menghitung Mean Absolute Error secara manual untuk evaluasi dasar.
* **`CustomWeightedHorizonLoss`**: Fungsi rugi inovatif yang memberikan penalti lebih besar pada kesalahan prediksi di langkah horizon yang lebih jauh. Hal ini didasarkan pada fakta bahwa memprediksi masa depan yang lebih jauh memiliki tingkat ketidakpastian yang lebih tinggi.
  * *Formula Bobot*: $w_i = 1.0 + i \times 0.05$ untuk $i \in [0, 23]$.
  * Bobot dinormalisasi agar rata-ratanya bernilai 1.0, menjaga skala loss tetap sebanding dengan MAE standar.

### Custom Callbacks
* **`CustomEarlyStopping`**: Menghentikan proses latihan jika metrik validasi (`val_loss`) tidak membaik melampaui `min_delta` selama beberapa epoch (`patience`), dan secara otomatis memulihkan bobot terbaik (*best weights*) yang telah dicapai selama pelatihan.
* **`CustomLRScheduler`**: Secara adaptif menurunkan *learning rate* sebesar faktor pengali (misal: `factor=0.5`) ketika performa model di data validasi mengalami stagnasi dalam jangka waktu tertentu.

---

## 🔁 Proses Training Kustom (Custom Training Loop)

Proyek ini tidak menggunakan metode `.fit()` bawaan Keras untuk melatih model Seq2Seq, melainkan membangun loop pelatihan manual menggunakan **`tf.GradientTape`** untuk fleksibilitas maksimal:

```python
# Ilustrasi fungsional dari Custom Train Step untuk Seq2Seq
@tf.function
def train_step_seq2seq(model, X_batch, y_batch, optimizer, loss_fn):
    enc_input = X_batch['encoder_input']
    
    # Menyiapkan input decoder untuk Teacher Forcing
    # Token awal menggunakan harga Close terakhir dari encoder input
    start_token = tf.expand_dims(enc_input[:, -1, 0], axis=-1)
    start_token = tf.expand_dims(start_token, axis=-1)           
    shifted_target = y_batch[:, :-1, :]                           
    dec_in = tf.concat([start_token, shifted_target], axis=1)

    with tf.GradientTape() as tape:
        y_pred = model({'encoder_input': enc_input,
                        'decoder_input': dec_in}, training=True)
        train_loss = loss_fn(y_batch, y_pred)

    gradients = tape.gradient(train_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return train_loss
```

### ⚡ Keunggulan Custom Loop ini:
1. **Akselerasi Grafik (`@tf.function`)**: Mengompilasi langkah training ke dalam graf statis TensorFlow untuk mempercepat waktu komputasi secara signifikan.
2. **Teacher Forcing Dinamis**: Pada tahap pelatihan, decoder menerima nilai aktual bergeser (*ground truth*) untuk mempercepat konvergensi. Pada tahap pengujian, dilakukan inferensi **Autoregressive** di mana prediksi langkah $t$ diumpankan kembali secara rekursif sebagai input untuk langkah $t+1$.
3. **Manual Callback Invocation**: Mengintegrasikan `CustomEarlyStopping` dan `CustomLRScheduler` secara manual pada setiap akhir epoch dengan melemparkan kamus log evaluasi.

---

## 📈 Hasil Evaluasi & Analisis

Pembagian dataset secara kronologis (tanpa pengacakan acak untuk menjaga struktur time series) adalah sebagai berikut:
* **Data Train (70%)**: September 2017 – Mei 2022
* **Data Validation (15%)**: Mei 2022 – Maret 2023
* **Data Test (15%)**: Maret 2023 – Oktober 2023

![Pembagian Data](plot_data_split.png)

### 🏆 Hasil Performa Model pada Data Test
Evaluasi diukur menggunakan **Mean Absolute Error (MAE)** sebelum proses *inverse scaling* (pada rentang 0-1) dan dikonversi kembali ke nilai riil dalam mata uang USD. Batas kelulusan (*Advanced Threshold*) proyek ini ditetapkan sebesar **MAE Scaled < 0.015**.

| Nama Model | MAE Scaled | MAE USD | Status Kelulusan (Threshold < 0.015) |
| :--- | :---: | :---: | :---: |
| **Baseline LSTM** | `0.008333` | \$545.47 | ✅ Lolos (Sangat Baik) |
| **Seq2Seq One-shot** | `0.002784` | \$182.24 | ✅ Lolos (Luar Biasa / Terbaik) |
| **Seq2Seq Autoregressive** | `0.012744` | — | ✅ Lolos (Baik) |

> [!NOTE]
> Performa **Seq2Seq One-shot** merupakan yang terbaik karena decoder menerima informasi *context vector* yang kaya dari cross-attention serta mendapat proyeksi langsung sepanjang sekuens output. Inferensi **Seq2Seq Autoregressive** memiliki MAE yang lebih besar karena adanya penumpukan kesalahan (*compounding error*) dari langkah-langkah sebelumnya, namun metode ini lebih representatif untuk kondisi *real-time deployment* di mana nilai aktual masa depan tidak tersedia.

### 🖼️ Visualisasi Hasil Prediksi

Berikut adalah visualisasi perbandingan prediksi harga Bitcoin oleh model terhadap harga aktual di data pengujian:

#### Prediksi Model Baseline LSTM vs Aktual
![Prediksi Baseline LSTM](plot_pred_baseline.png)

#### Prediksi Model Seq2Seq vs Aktual
![Prediksi Seq2Seq](plot_pred_seq2seq.png)

#### Riwayat Pelatihan Loop Kustom (Loss Curve)
![Training History](plot_custom_training_history.png)

---

## 📁 Struktur Repositori

```text
├── dataset/
│   └── Bitcoin3.csv                                # Dataset utama (harga historis jam-an BTC)
├── AliefAthallah_Submission_Akhir_DLTM.ipynb       # Jupyter Notebook implementasi lengkap
├── requirements.txt                                # Dependensi pustaka Python
├── model_baseline_LSTM.keras                       # Bobot tersimpan model Baseline
├── model_seq2seq_LSTM.keras                        # Bobot tersimpan model Seq2Seq Functional
├── best_model_seq2seq_LSTM.keras                   # Bobot model Seq2Seq terbaik
├── plot_*.png                                      # Gambar visualisasi analisis data dan evaluasi
├── tabel_*.csv                                     # Hasil pengujian model per step horizon
└── README.md                                       # Dokumentasi proyek (file ini)
```

---

## 🚀 Panduan Instalasi & Penggunaan

Ikuti langkah-langkah di bawah ini untuk menjalankan notebook dan mereproduksi hasil eksperimen secara lokal:

### 1. Kloning Repositori
```bash
git clone https://github.com/username-anda/bitcoin-forecasting-dltm.git
cd bitcoin-forecasting-dltm
```

### 2. Buat & Aktifkan Virtual Environment
* **Windows**:
  ```bash
  python -m venv dltm_env
  dltm_env\Scripts\activate
  ```
* **macOS / Linux**:
  ```bash
  python3 -m venv dltm_env
  source dltm_env/bin/activate
  ```

### 3. Instal Dependensi
Pastikan Anda menggunakan pip terbaru, lalu pasang pustaka yang terdaftar di `requirements.txt`:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Jalankan Jupyter Notebook
Jalankan server Jupyter dan buka file notebook proyek:
```bash
jupyter notebook AliefAthallah_Submission_Akhir_DLTM.ipynb
```
*Jalankan sel (*cells*) secara berurutan mulai dari persiapan lingkungan, pembacaan data, rekayasa fitur, pembuatan model, loop pelatihan kustom, hingga bagian visualisasi hasil.*

---

## 👤 Identitas Penulis

* **Nama Lengkap** : Mohd Musyaffa
* **ID Peserta** : CACC119D6Y0442
* **Program** : MBKM Coding Camp powered by DBS Foundation 2026
* **Kelas** : Membangun Proyek Deep Learning Tingkat Mahir (DLTM)
* **Tahun Akademik** : Semester Genap 2026
