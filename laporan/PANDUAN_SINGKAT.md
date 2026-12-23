# Bagian 2 Laporan UAS — Sudah Lengkap

Dokumen **Bagian 2 — Dokumentasi Antarmuka Aplikasi** ini berisi **tepat 10 halaman** (satu halaman untuk satu screenshot) dan **semua screenshot sudah dimasukkan** ke dalam dokumen. Tidak ada lagi kotak placeholder kosong.

## Isi Folder `laporan/`

| Berkas | Kegunaan |
|---|---|
| `Bagian2_Laporan_UAS.docx` | Dokumen Word final, 10 halaman, sudah berisi screenshot asli dan nilai evaluasi model. Dapat diedit bila perlu. |
| `Bagian2_Laporan_UAS.pdf` | Dokumen final siap cetak/kumpul (A4, tepat 10 halaman). |
| `Bagian2_Laporan_UAS.html` | Sumber HTML untuk pratinjau/ekspor ulang ke PDF. |
| `template/Bagian2_Laporan_UAS_template.docx` | Versi kosong dengan kotak placeholder, bila ingin memasukkan screenshot sendiri. |
| `template/Bagian2_Laporan_UAS_template.html` | Versi HTML dari template kosong. |

## Daftar Halaman dan Gambar yang Sudah Dimasukkan

| Halaman | Judul | Berkas Gambar |
|---|---|---|
| 1 | Login Pengguna | `screenshots/01-halaman-login.png` |
| 2 | Validasi Login Gagal / Kredensial Salah | `screenshots/02-login-kredensial-salah.png` |
| 3 | Form Pencatatan Penjualan & Sisa Makanan — Staf Dapur | `screenshots/03-staf-form-pencatatan.png` |
| 4 | Riwayat Catatan Shift — Staf Dapur | `screenshots/04-staf-riwayat-catatan.png` |
| 5 | Prediksi Jumlah Produksi AI & Rekomendasi Aksi — Manajer Gerai | `screenshots/05-manajer-prediksi-ai.png` |
| 6 | Dasbor Ringkasan KPI Bisnis — Manajer Gerai | `screenshots/06-manajer-dasbor-kpi.png` |
| 7 | Grafik Perbandingan Jumlah Dimasak vs Terjual — Manajer Gerai | `screenshots/07-manajer-dasbor-grafik.png` |
| 8 | Evaluasi Model AI (MAE, R², & Aktual vs Prediksi) — Manajer Gerai | `screenshots/08-manajer-evaluasi-ai.png` |
| 9 | Kelola Data Menu & Biaya Bahan / CRUD — Manajer Gerai | `screenshots/09-manajer-kelola-menu.png` |
| 10 | Tampilan Tambahan / Aplikasi Online Live Streamlit | `screenshots/10-aplikasi-live-streamlit.png` |

## Nilai yang Sudah Diisi di Halaman 8

- **MAE = 5,51 porsi**
- **R² = 0,85**
- RMSE = 6,91 porsi

Nilai tersebut diambil dari hasil evaluasi model di `ml/metrics.json`.

## Catatan Halaman 10

Halaman 10 menampilkan komposisi aplikasi live Streamlit pada tampilan desktop dan ponsel dengan URL publik `mcd-prediksi-appuksi-zhruanckcny4dryeug8cre.streamlit.app`. File gambar yang dipakai adalah `screenshots/10-aplikasi-live-streamlit.png` (sudah diperbarui dengan tangkapan layar live Cloud dan data seed 12 catatan).
