# Daftar Screenshot Laporan UAS

Semua tangkapan layar diambil dari aplikasi yang berjalan di `http://localhost:8501` dengan lebar 1440 px dan skala 2x (gambar 2880 x 1800 px; khusus nomor 09 berukuran 2880 x 2000 px). Data yang tampil adalah data seed: 2 pengguna, 4 menu, dan 12 catatan shift.

| No | Berkas | Isi Tangkapan Layar | Saran Keterangan (Caption) |
|---|---|---|---|
| 1 | `01-halaman-login.png` | Halaman masuk dengan form Email, Kata Sandi bertipe password, tombol Masuk, panel identitas merah-kuning, dan catatan akun demo di bawah kartu. | Halaman login aplikasi dengan form email dan kata sandi serta informasi akun demo. |
| 2 | `02-login-kredensial-salah.png` | Halaman login setelah email benar dan kata sandi salah; muncul pesan kesalahan berbahasa Indonesia dan pengguna tetap di halaman login. | Validasi login: pesan kesalahan ketika kata sandi yang dimasukkan salah. |
| 3 | `03-staf-form-pencatatan.png` | Ruang Staf Dapur: form pencatatan penjualan dan sisa makanan shift (tanggal, waktu shift, menu, cuaca, promo, jumlah dimasak, jumlah terjual) beserta tiket Target Masak AI. | Form catat penjualan dan sisa makanan per shift pada halaman Staf Dapur. |
| 4 | `04-staf-riwayat-catatan.png` | Bagian riwayat catatan shift: filter menu dan shift, tabel 12 catatan berisi sisa porsi dan estimasi kerugian rupiah, serta bagian koreksi/hapus catatan. | Riwayat catatan shift beserta sisa porsi dan estimasi kerugian. |
| 5 | `05-manajer-prediksi-produksi-ai.png` | Menu Prediksi Produksi AI untuk Manajer Gerai: form parameter (menu Burger Daging, Sabtu, Siang, Cerah, promo) dan tiket hasil prediksi 99 porsi, prediksi terjual 90 porsi, cadangan aman 9 porsi, risiko Rendah, dan saran tindakan. | Hasil prediksi produksi AI beserta rekomendasi jumlah masak dan saran tindakan. |
| 6 | `06-manajer-dasbor-kpi.png` | Bagian atas Dasbor Produksi Gerai: tiga kartu KPI (total sisa 124 porsi, estimasi kerugian Rp 965.000, menu paling boros Kentang Goreng) dan judul grafik perbandingan. | Dasbor KPI sisa makanan dan estimasi kerugian gerai. |
| 7 | `07-manajer-dasbor-grafik.png` | Bagian grafik dasbor: grafik batang Jumlah dimasak vs terjual dan grafik Sisa makanan per menu, serta awal tabel Catatan shift terbaru. | Grafik perbandingan jumlah dimasak vs terjual dan sisa makanan per menu. |
| 8 | `08-manajer-kelola-menu-daftar-tambah.png` | Menu Kelola Menu: tabel daftar menu beserta biaya per porsi, harga jual, dan margin; bagian atas form tambah dan ubah menu. | Halaman Kelola Menu dengan daftar menu dan formulir tambah menu. |
| 9 | `09-manajer-kelola-menu-ubah-hapus.png` | Form CRUD menu: tambah menu baru, perbarui menu (terisi data Burger Daging), dan hapus menu dengan centang konfirmasi. | Formulir tambah, ubah, dan hapus menu pada halaman Kelola Menu. |
| 10 | `10-manajer-evaluasi-model-ai.png` | Menu Evaluasi Model AI: kartu metrik MAE 5,51 porsi, R² 0,85, RMSE 6,91 porsi, info model RandomForestRegressor, dan awal tabel contoh prediksi. | Evaluasi Model AI: nilai MAE 5,51, R² 0,85, dan RMSE 6,91 porsi. |

## Urutan Sesuai Permintaan
1. Halaman Login: nomor **1** (dan bukti validasi di nomor **2**).
2. Login Staf Dapur, form catat penjualan/sisa shift dan riwayat catatan: nomor **3** dan **4**.
3. Login Manajer Gerai, form Prediksi Produksi AI beserta hasilnya: nomor **5**.
4. Dasbor KPI dan grafik perbandingan masak vs terjual: nomor **6** dan **7**.
5. Halaman Kelola Menu (CRUD): nomor **8** dan **9**.
6. Halaman Evaluasi Model AI dengan angka MAE dan R² yang jelas: nomor **10**.
