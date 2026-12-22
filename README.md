# Sistem Prediksi Produksi & Pengurangan Sisa Makanan McDonald's

Aplikasi web lokal berbasis **Streamlit** untuk membantu gerai McDonald's memperkirakan kebutuhan produksi per shift sekaligus menekan sisa makanan. Aplikasi memakai model **RandomForestRegressor** (scikit-learn) yang dilatih dari dataset dummy penjualan shift, basis data **SQLite**, dan grafik interaktif **Plotly**.

Seluruh proses berjalan **100% lokal**: tidak ada API key, tidak ada panggilan ke layanan eksternal, dan seluruh data (akun, menu, catatan shift) merupakan data simulasi.

## Fitur Utama

- **Halaman masuk dengan form email dan kata sandi** untuk dua peran: Staf Dapur dan Manajer Gerai, dengan validasi ke tabel `users` di basis data.
- **Staf Dapur**: mencatat penjualan dan sisa makanan per shift (menu, hari, shift, cuaca, promo, jumlah dimasak, jumlah terjual) dengan hitung otomatis sisa porsi dan estimasi kerugian rupiah, riwayat catatan shift, serta koreksi dan hapus catatan.
- **Manajer Gerai**:
  - **Dasbor**: KPI total sisa porsi, estimasi kerugian, menu paling boros, grafik dimasak vs terjual, dan tabel catatan terbaru.
  - **Prediksi Produksi AI**: simulasi prediksi jumlah terjual, rekomendasi porsi masak (prediksi + cadangan aman 10%), tingkat risiko sisa makanan (Rendah/Sedang/Tinggi), dan saran tindakan.
  - **Kelola Menu**: tambah, ubah, dan hapus menu beserta biaya bahan dan harga jual, dengan validasi duplikat serta perlindungan menu yang sudah memiliki catatan shift.
  - **Evaluasi Model AI**: metrik MAE, R², dan RMSE, tabel contoh prediksi, dan grafik aktual vs prediksi.

## Struktur Folder

```text
mcd-prediksi-produksi/
├── app.py                    # Aplikasi web Streamlit
├── requirements.txt          # Daftar pustaka Python
├── data/
│   └── mcd_produksi_dummy.csv # 200 baris data dummy shift
├── db/
│   ├── database.py           # Skema dan koneksi SQLite
│   ├── seed_data.py          # Pengisian data awal (2 akun, 4 menu, 12 log)
│   └── mcdonalds.db          # Basis data SQLite (dibuat otomatis)
├── ml/
│   ├── train_model.py        # Pelatihan RandomForestRegressor + metrik
│   ├── predictor.py          # Fungsi prediksi, rekomendasi masak, risiko
│   ├── model.pkl             # Model hasil pelatihan
│   └── metrics.json          # Ringkasan evaluasi model
├── tests/
│   └── test_blackbox.py      # Pengujian black box database dan prediksi AI
├── .streamlit/
│   └── config.toml           # Tema Streamlit (latar terang, aksen merah)
└── README.md
```

## Instalasi Lokal

Prasyarat: Python 3.9 atau lebih baru (diuji dengan Python 3.9.6) dan koneksi internet hanya saat memasang pustaka pertama kali. Setelah terpasang, aplikasi berjalan sepenuhnya offline.

1. Buka Terminal dan masuk ke folder proyek:

   ```bash
   cd /Users/jovita/Documents/mcd-prediksi-produksi
   ```

2. Buat lingkungan virtual (lewati bila folder `.venv` sudah ada):

   ```bash
   python3 -m venv .venv
   ```

3. Pasang pustaka yang dibutuhkan:

   ```bash
   .venv/bin/pip install -r requirements.txt
   ```

   Bila ingin mengaktifkan lingkungan virtual terlebih dahulu, jalankan `source .venv/bin/activate`, lalu gunakan `pip install -r requirements.txt`.

4. Siapkan basis data dan data awal (opsional bila `db/mcdonalds.db` sudah ada). Perintah ini aman dijalankan berulang:

   ```bash
   .venv/bin/python db/seed_data.py
   ```

   Untuk membangun ulang basis data dari nol beserta data awal:

   ```bash
   .venv/bin/python db/seed_data.py --reset
   ```

5. Latih model prediksi (opsional bila `ml/model.pkl` dan `ml/metrics.json` sudah tersedia):

   ```bash
   .venv/bin/python ml/train_model.py
   ```

6. Jalankan aplikasi:

   ```bash
   .venv/bin/streamlit run app.py
   ```

7. Buka `http://localhost:8501` di browser. Untuk menghentikan aplikasi, kembali ke Terminal lalu tekan `Ctrl + C`.

## Cara Melatih Ulang Model

Model dilatih dari berkas `data/mcd_produksi_dummy.csv` (200 baris, 80% data latih dan 20% data uji, `random_state=42`) memakai pipeline `OneHotEncoder` + `RandomForestRegressor`.

1. (Opsional) Ubah atau ganti isi `data/mcd_produksi_dummy.csv`. Kolom yang dipakai model: `nama_menu`, `hari`, `shift`, `cuaca`, `ada_promo`, dan target `jumlah_terjual`.
2. Jalankan pelatihan dari folder akar proyek:

   ```bash
   .venv/bin/python ml/train_model.py
   ```

3. Skrip akan mencetak metrik MAE, R², dan RMSE ke terminal, lalu menimpa berkas:
   - `ml/model.pkl` — model terlatih,
   - `ml/metrics.json` — metrik dan 8 contoh prediksi untuk tab Evaluasi Model AI.

4. Muat ulang halaman Streamlit di browser (atau mulai ulang server) agar model dan metrik baru terbaca. Hasil pelatihan terakhir yang tersimpan: MAE 5,51 porsi, R² 0,85, RMSE 6,91 porsi (160 data latih, 40 data uji).

5. Uji cepat prediksi dari terminal bila diperlukan:

   ```bash
   .venv/bin/python ml/predictor.py
   ```

## Akun Demo

| Peran | Nama | Email | Kata Sandi |
|---|---|---|---|
| Staf Dapur | Budi Santoso | `staf@mcdonalds.demo` | `staf123` |
| Manajer Gerai | Siti Rahma | `manajer@mcdonalds.demo` | `manajer123` |

Di halaman masuk, isi **Email** dan **Kata Sandi** memakai salah satu akun demo di atas, lalu tekan tombol **Masuk**. Aplikasi memeriksa kecocokan kata sandi dengan hash tersimpan di tabel `users`; jika salah, muncul pesan kesalahan dan pengguna tidak diizinkan masuk. Info akun demo juga ditampilkan di bagian bawah halaman masuk hanya sebagai catatan referensi.

## Data Awal (Seed)

- 2 akun demo (Staf Dapur dan Manajer Gerai).
- 4 menu: Burger Daging, Ayam Krispi, Kentang Goreng, dan Nugget, lengkap dengan biaya per porsi dan harga jual.
- 12 catatan shift awal (4 menu × 3 shift: Pagi, Siang, Malam).

## Menjalankan Pengujian Black Box

Pengujian memeriksa koneksi basis data dan keutuhan data, aturan integritas SQLite, validasi login (kredensial benar diterima sesuai peran, kata sandi salah atau email tak terdaftar ditolak), keluaran prediksi AI (porsi tidak negatif, tingkat risiko selalu `Rendah`/`Sedang`/`Tinggi`, rekomendasi masak, saran aksi, dan validasi input), serta kelengkapan `ml/metrics.json`. Pengujian memakai modul standar `unittest` sehingga tidak memerlukan pustaka tambahan.

Jalankan dari folder akar proyek:

```bash
.venv/bin/python tests/test_blackbox.py
```

Atau melalui penemuan `unittest`:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Pengujian yang menulis data memakai basis data sementara di folder temp sehingga basis data utama `db/mcdonalds.db` tidak berubah. Hasil terakhir: **22 pengujian lulus (OK)**.

## Catatan

- Prediksi AI adalah alat bantu keputusan (human-in-the-loop), bukan aturan kaku. Staf dapur tetap dapat menyesuaikan jumlah produksi berdasarkan kondisi lapangan.
- Tingkat risiko sisa makanan dihitung dari rasio prediksi permintaan terhadap rata-rata prediksi menu tersebut pada seluruh kombinasi kondisi: rasio ≥ 0,95 berarti **Rendah**, ≥ 0,80 berarti **Sedang**, dan di bawah 0,80 berarti **Tinggi**.
- Rekomendasi masak = prediksi terjual + cadangan aman 10%, dibulatkan ke atas.
- Model hanya mengenali 4 menu standar hasil pelatihan. Menu baru yang ditambahkan lewat Kelola Menu tetap dapat dicatat di shift, tetapi belum dapat diprediksi sampai dataset dan model dilatih ulang.
