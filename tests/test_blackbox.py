"""Pengujian black box untuk Sistem Prediksi Produksi & Pengurangan Sisa Makanan McDonald's.

Fokus pengujian (hanya memakai antarmuka publik, tanpa menguji detail internal):
1. Koneksi ke basis data SQLite, keberadaan tabel, data awal (seed), serta aturan integritas.
2. Validasi login: email dan kata sandi dicocokkan dengan hash di tabel ``users``; kredensial
   salah atau email tak terdaftar harus ditolak.
3. Keluaran prediksi AI: porsi tidak pernah negatif dan tingkat risiko selalu salah satu
   dari "Rendah", "Sedang", atau "Tinggi".
4. Kelengkapan berkas evaluasi model (``ml/metrics.json``) dan konsistensi metriknya.

Basis data utama tidak diubah oleh pengujian ini. Uji yang membutuhkan penulisan data
memakai basis data sementara di folder temp yang otomatis dihapus setelah selesai.

Cara menjalankan dari folder akar proyek:
    .venv/bin/python tests/test_blackbox.py
    .venv/bin/python -m unittest discover -s tests -v

Berkas ini memakai modul standar ``unittest`` sehingga dapat dijalankan tanpa pustaka
tambahan, tetapi tetap kompatibel bila dijalankan dengan pytest.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

# Saat dijalankan langsung (python tests/test_blackbox.py), akar proyek belum ada
# di sys.path. Tambahkan agar impor paket "db" dan "ml" tetap berhasil.
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from db.database import DB_PATH, get_connection, hash_password, verify_password
from db.seed_data import DEMO_MENUS, DEMO_USERS, seed_all
from app import autentikasi
from ml.predictor import (
    CUACA_VALID,
    HARI_VALID,
    NAMA_MENU_VALID,
    SHIFT_VALID,
    ModelGagalDimuatError,
    hitung_rekomendasi_masak,
    muat_model,
    prediksi_produksi,
    prediksi_terjual,
    rata_rata_permintaan_menu,
    tentukan_tingkat_risiko,
)

MODEL_PATH = BASE_DIR / "ml" / "model.pkl"
METRICS_PATH = BASE_DIR / "ml" / "metrics.json"
TINGKAT_RISIKO_VALID = ("Rendah", "Sedang", "Tinggi")


class UjiKoneksiBasisData(unittest.TestCase):
    """Black box: koneksi ke basis data aplikasi dan keutuhan data awal."""

    @classmethod
    def setUpClass(cls):
        # Pastikan basis data, tabel, dan data awal tersedia. seed_all bersifat
        # idempoten dan hanya mengisi data yang belum ada, sama seperti saat
        # aplikasi Streamlit pertama kali dijalankan.
        seed_all()

    def test_koneksi_dan_integritas_basis_data(self):
        self.assertTrue(DB_PATH.exists(), f"Berkas basis data tidak ditemukan: {DB_PATH}")
        koneksi = get_connection()
        try:
            foreign_key = koneksi.execute("PRAGMA foreign_keys").fetchone()[0]
            self.assertEqual(foreign_key, 1, "Foreign key SQLite harus aktif pada setiap koneksi.")
            integritas = koneksi.execute("PRAGMA integrity_check").fetchone()[0]
            self.assertEqual(integritas, "ok", "Pemeriksaan integritas SQLite harus mengembalikan 'ok'.")
        finally:
            koneksi.close()

    def test_tabel_utama_tersedia(self):
        koneksi = get_connection()
        try:
            daftar_tabel = {
                baris[0]
                for baris in koneksi.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            for tabel in ("users", "menus", "shift_logs"):
                self.assertIn(tabel, daftar_tabel, f"Tabel '{tabel}' harus tersedia di basis data.")
        finally:
            koneksi.close()

    def test_akun_demo_dan_menu_awal_tersedia(self):
        koneksi = get_connection()
        try:
            for akun in DEMO_USERS:
                baris = koneksi.execute(
                    "SELECT nama, role, password_hash FROM users WHERE email = ?",
                    (akun["email"],),
                ).fetchone()
                self.assertIsNotNone(baris, f"Akun demo {akun['email']} harus ada di tabel users.")
                self.assertEqual(baris["nama"], akun["nama"])
                self.assertEqual(baris["role"], akun["role"])
                self.assertTrue(
                    verify_password(akun["password"], baris["password_hash"]),
                    f"Kata sandi akun demo {akun['email']} harus dapat diverifikasi.",
                )
                self.assertFalse(
                    verify_password(akun["password"] + "salah", baris["password_hash"]),
                    "Kata sandi yang salah tidak boleh lolos verifikasi.",
                )

            for menu in DEMO_MENUS:
                baris = koneksi.execute(
                    "SELECT biaya_per_porsi, harga_jual FROM menus WHERE kode_menu = ? AND nama_menu = ?",
                    (menu["kode_menu"], menu["nama_menu"]),
                ).fetchone()
                self.assertIsNotNone(baris, f"Menu {menu['nama_menu']} harus ada di tabel menus.")
                self.assertEqual(baris["biaya_per_porsi"], menu["biaya_per_porsi"])
                self.assertEqual(baris["harga_jual"], menu["harga_jual"])
                self.assertGreater(baris["harga_jual"], baris["biaya_per_porsi"])

            jumlah_catatan = koneksi.execute("SELECT COUNT(*) FROM shift_logs").fetchone()[0]
            self.assertGreaterEqual(jumlah_catatan, 12, "Data awal minimal berisi 12 catatan shift.")
        finally:
            koneksi.close()

    def test_relasi_dan_nilai_catatan_shift_valid(self):
        koneksi = get_connection()
        try:
            pelanggaran_fk = koneksi.execute("PRAGMA foreign_key_check").fetchall()
            self.assertEqual(len(pelanggaran_fk), 0, "Tidak boleh ada pelanggaran foreign key.")

            catatan_rusak = koneksi.execute(
                """
                SELECT COUNT(*) FROM shift_logs
                WHERE jumlah_dimasak < 0 OR jumlah_terjual < 0 OR jumlah_sisa < 0
                   OR jumlah_terjual + jumlah_sisa > jumlah_dimasak
                """
            ).fetchone()[0]
            self.assertEqual(catatan_rusak, 0, "Setiap catatan harus memenuhi terjual + sisa <= dimasak.")

            catatan_yatim = koneksi.execute(
                """
                SELECT COUNT(*) FROM shift_logs AS s
                LEFT JOIN menus AS m ON m.id = s.menu_id
                LEFT JOIN users AS u ON u.id = s.dicatat_oleh
                WHERE m.id IS NULL OR u.id IS NULL
                """
            ).fetchone()[0]
            self.assertEqual(catatan_yatim, 0, "Setiap catatan harus terhubung ke menu dan pengguna yang sah.")
        finally:
            koneksi.close()


class UjiLogin(unittest.TestCase):
    """Black box: validasi email dan kata sandi pada halaman masuk."""

    def test_login_akun_demo_sesuai_peran(self):
        for akun in DEMO_USERS:
            with self.subTest(email=akun["email"]):
                pengguna = autentikasi(akun["email"], akun["password"])
                self.assertIsNotNone(pengguna, "Akun demo harus dapat masuk dengan kata sandi yang benar.")
                self.assertEqual(pengguna["email"], akun["email"])
                self.assertEqual(pengguna["nama"], akun["nama"])
                self.assertEqual(pengguna["role"], akun["role"])
                self.assertIn(pengguna["role"], ("staf", "manajer"))
                self.assertNotIn("password_hash", pengguna, "Hash kata sandi tidak boleh masuk sesi.")

    def test_login_menolak_kata_sandi_salah(self):
        self.assertIsNone(autentikasi("staf@mcdonalds.demo", "salah"))
        self.assertIsNone(autentikasi("manajer@mcdonalds.demo", "manajer1234"))
        self.assertIsNone(autentikasi("staf@mcdonalds.demo", ""))

    def test_login_menolak_email_tidak_terdaftar(self):
        self.assertIsNone(autentikasi("tidak.ada@mcdonalds.demo", "staf123"))
        self.assertIsNone(autentikasi("", "staf123"))

    def test_email_tidak_membedakan_huruf_besar_kecil(self):
        pengguna = autentikasi("STAF@MCDONALDS.DEMO", "staf123")
        self.assertIsNotNone(pengguna)
        self.assertEqual(pengguna["role"], "staf")
        self.assertEqual(pengguna["nama"], "Budi Santoso")


class UjiSkemaDanAturanBasisData(unittest.TestCase):
    """Black box: seed idempoten dan aturan integritas pada basis data sementara."""

    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.db_sementara = Path(self._folder.name) / "uji_blackbox.db"
        seed_all(db_path=self.db_sementara)

    def tearDown(self):
        self._folder.cleanup()

    def _koneksi(self) -> sqlite3.Connection:
        return get_connection(self.db_sementara)

    def test_seed_menghasilkan_data_awal_dan_idempoten(self):
        koneksi = self._koneksi()
        try:
            jumlah = {
                tabel: koneksi.execute(f"SELECT COUNT(*) FROM {tabel}").fetchone()[0]
                for tabel in ("users", "menus", "shift_logs")
            }
            self.assertEqual(jumlah, {"users": 2, "menus": 4, "shift_logs": 12})
        finally:
            koneksi.close()

        # Menjalankan seed sekali lagi tidak boleh menggandakan data
        hasil_ulang = seed_all(db_path=self.db_sementara)
        self.assertEqual(hasil_ulang["akun_baru"], 0)
        self.assertEqual(hasil_ulang["menu_baru"], 0)
        self.assertEqual(hasil_ulang["log_baru"], 0)
        self.assertEqual(hasil_ulang["total"], {"users": 2, "menus": 4, "shift_logs": 12})

    def test_foreign_key_menolak_menu_yang_tidak_ada(self):
        koneksi = self._koneksi()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                koneksi.execute(
                    """
                    INSERT INTO shift_logs (
                        menu_id, tanggal, hari, shift, cuaca, ada_promo,
                        jumlah_dimasak, jumlah_terjual, jumlah_sisa, dicatat_oleh
                    ) VALUES (?, '2026-01-01', 'Kamis', 'Pagi', 'Cerah', 0, 10, 8, 2, 1)
                    """,
                    (9999,),
                )
        finally:
            koneksi.rollback()
            koneksi.close()

    def test_check_menolak_terjual_plus_sisa_melebihi_dimasak(self):
        koneksi = self._koneksi()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                koneksi.execute(
                    """
                    INSERT INTO shift_logs (
                        menu_id, tanggal, hari, shift, cuaca, ada_promo,
                        jumlah_dimasak, jumlah_terjual, jumlah_sisa, dicatat_oleh
                    ) VALUES (1, '2026-01-01', 'Kamis', 'Pagi', 'Cerah', 0, 10, 8, 5, 1)
                    """
                )
        finally:
            koneksi.rollback()
            koneksi.close()

    def test_menu_yang_sudah_punya_catatan_tidak_dapat_dihapus(self):
        koneksi = self._koneksi()
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                koneksi.execute("DELETE FROM menus WHERE id = 1")
        finally:
            koneksi.rollback()
            koneksi.close()

    def test_hash_dan_verifikasi_kata_sandi(self):
        hash_1 = hash_password("rahasia123")
        self.assertNotIn("rahasia123", hash_1, "Kata sandi tidak boleh disimpan dalam bentuk teks biasa.")
        self.assertTrue(verify_password("rahasia123", hash_1))
        self.assertFalse(verify_password("salah", hash_1))
        self.assertNotEqual(hash_1, hash_password("rahasia123"), "Setiap hash harus memakai garam acak.")
        with self.assertRaises(ValueError):
            hash_password("")


class UjiPrediksiAI(unittest.TestCase):
    """Black box: keluaran prediksi AI harus masuk akal dan sesuai spesifikasi PRD."""

    @classmethod
    def setUpClass(cls):
        cls.model = muat_model()

    def test_model_pkl_dapat_dimuat(self):
        self.assertTrue(MODEL_PATH.exists(), f"Berkas model tidak ditemukan: {MODEL_PATH}")
        self.assertTrue(hasattr(self.model, "predict"), "Model harus memiliki metode predict().")

    def test_model_gagal_dimuat_memberi_pesan_bahasa_indonesia(self):
        with tempfile.TemporaryDirectory() as folder:
            berkas_rusak = Path(folder) / "model_rusak.pkl"
            berkas_rusak.write_bytes(b"bukan berkas model yang valid")
            with self.assertRaises(ModelGagalDimuatError) as konteks:
                muat_model(str(berkas_rusak))
            pesan = str(konteks.exception)
            self.assertIn("Model prediksi gagal dimuat", pesan)
            self.assertIn("scikit-learn", pesan)
            self.assertIn("train_model.py", pesan)

            with self.assertRaises(ModelGagalDimuatError) as konteks:
                muat_model(str(Path(folder) / "model_tidak_ada.pkl"))
            self.assertIn("Model prediksi tidak ditemukan", str(konteks.exception))

            # Pemanggil tingkat tinggi juga menerima error yang sama, bukan crash mentah.
            with self.assertRaises(ModelGagalDimuatError):
                prediksi_produksi(
                    "Burger Daging", "Sabtu", "Siang", "Cerah", 1, model_path=str(berkas_rusak)
                )

    def test_semua_kombinasi_menghasilkan_porsi_non_negatif_dan_risiko_valid(self):
        jumlah_kombinasi = 0
        tingkat_risiko_ditemukan = set()

        for nama_menu in NAMA_MENU_VALID:
            for hari in HARI_VALID:
                for shift in SHIFT_VALID:
                    for cuaca in CUACA_VALID:
                        for promo in (0, 1):
                            with self.subTest(
                                menu=nama_menu, hari=hari, shift=shift, cuaca=cuaca, promo=promo
                            ):
                                hasil = prediksi_produksi(nama_menu, hari, shift, cuaca, promo)

                                # Kunci keluaran wajib tersedia
                                for kunci in (
                                    "prediksi_terjual",
                                    "rekomendasi_masak",
                                    "cadangan_aman",
                                    "rata_rata_menu",
                                    "rasio_permintaan",
                                    "tingkat_risiko_sisa",
                                    "saran_aksi",
                                ):
                                    self.assertIn(kunci, hasil)

                                # Porsi tidak boleh negatif
                                for kunci_porsi in ("prediksi_terjual", "rekomendasi_masak", "cadangan_aman"):
                                    nilai = hasil[kunci_porsi]
                                    self.assertIsInstance(nilai, int, f"{kunci_porsi} harus bilangan bulat.")
                                    self.assertGreaterEqual(nilai, 0, f"{kunci_porsi} tidak boleh negatif.")

                                # Rekomendasi masak = prediksi + cadangan aman (dibulatkan ke atas)
                                self.assertGreaterEqual(hasil["rekomendasi_masak"], hasil["prediksi_terjual"])
                                self.assertEqual(
                                    hasil["cadangan_aman"],
                                    hasil["rekomendasi_masak"] - hasil["prediksi_terjual"],
                                )
                                self.assertEqual(
                                    hasil["rekomendasi_masak"],
                                    hitung_rekomendasi_masak(hasil["prediksi_terjual"]),
                                )

                                # Tingkat risiko harus salah satu nilai sah dan konsisten.
                                # Nilai rasio yang ditampilkan dibulatkan 3 desimal, jadi
                                # konsistensi ambang diuji dengan rasio penuh (belum dibulatkan).
                                tingkat = hasil["tingkat_risiko_sisa"]
                                self.assertIn(tingkat, TINGKAT_RISIKO_VALID)
                                rata_rata_asli = rata_rata_permintaan_menu(nama_menu)
                                rasio_asli = hasil["prediksi_terjual"] / rata_rata_asli
                                self.assertEqual(tingkat, tentukan_tingkat_risiko(rasio_asli))
                                self.assertAlmostEqual(hasil["rata_rata_menu"], rata_rata_asli, places=2)
                                self.assertAlmostEqual(hasil["rasio_permintaan"], rasio_asli, places=3)
                                self.assertGreater(hasil["rata_rata_menu"], 0)
                                self.assertGreaterEqual(hasil["rasio_permintaan"], 0)

                                # Saran aksi harus berupa teks yang menyebut rekomendasi masak
                                self.assertIsInstance(hasil["saran_aksi"], str)
                                self.assertTrue(hasil["saran_aksi"].strip())
                                self.assertIn(str(hasil["rekomendasi_masak"]), hasil["saran_aksi"])
                                self.assertEqual(hasil["ada_promo"], promo)

                                tingkat_risiko_ditemukan.add(tingkat)
                            jumlah_kombinasi += 1

        self.assertEqual(jumlah_kombinasi, 336, "Ada 4 menu x 7 hari x 3 shift x 2 cuaca x 2 promo.")
        self.assertEqual(
            tingkat_risiko_ditemukan,
            set(TINGKAT_RISIKO_VALID),
            "Ketiga tingkat risiko seharusnya muncul pada ragam kondisi yang diuji.",
        )

    def test_tingkat_risiko_sesuai_ambang_batas(self):
        self.assertEqual(tentukan_tingkat_risiko(1.20), "Rendah")
        self.assertEqual(tentukan_tingkat_risiko(0.95), "Rendah")
        self.assertEqual(tentukan_tingkat_risiko(0.949), "Sedang")
        self.assertEqual(tentukan_tingkat_risiko(0.80), "Sedang")
        self.assertEqual(tentukan_tingkat_risiko(0.799), "Tinggi")
        self.assertEqual(tentukan_tingkat_risiko(0.0), "Tinggi")

    def test_input_promo_boolean_setara_dengan_angka(self):
        dengan_boolean = prediksi_produksi("Ayam Krispi", "Minggu", "Siang", "Hujan", True)
        dengan_angka = prediksi_produksi("Ayam Krispi", "Minggu", "Siang", "Hujan", 1)
        self.assertEqual(dengan_boolean["prediksi_terjual"], dengan_angka["prediksi_terjual"])
        self.assertEqual(dengan_boolean["tingkat_risiko_sisa"], dengan_angka["tingkat_risiko_sisa"])
        self.assertEqual(dengan_boolean["ada_promo"], 1)
        tanpa_promo = prediksi_terjual("Ayam Krispi", "Minggu", "Siang", "Hujan", False)
        self.assertIsInstance(tanpa_promo, int)
        self.assertGreaterEqual(tanpa_promo, 0)

    def test_prediksi_terjual_langsung_selalu_tidak_negatif(self):
        for nama_menu in NAMA_MENU_VALID:
            for cuaca in CUACA_VALID:
                with self.subTest(menu=nama_menu, cuaca=cuaca):
                    nilai = prediksi_terjual(nama_menu, "Minggu", "Malam", cuaca, 0)
                    self.assertIsInstance(nilai, int)
                    self.assertGreaterEqual(nilai, 0)

    def test_input_tidak_valid_ditolak(self):
        kasus_tidak_valid = [
            ("Pizza", "Sabtu", "Siang", "Cerah", 0),
            ("Burger Daging", "Hari Libur", "Siang", "Cerah", 0),
            ("Burger Daging", "Sabtu", "Subuh", "Cerah", 0),
            ("Burger Daging", "Sabtu", "Siang", "Banjir", 0),
            ("Burger Daging", "Sabtu", "Siang", "Cerah", 2),
        ]
        for nama_menu, hari, shift, cuaca, promo in kasus_tidak_valid:
            with self.subTest(menu=nama_menu, hari=hari, shift=shift, cuaca=cuaca, promo=promo):
                with self.assertRaises(ValueError):
                    prediksi_produksi(nama_menu, hari, shift, cuaca, promo)

    def test_rekomendasi_masak_dibulatkan_ke_atas(self):
        self.assertEqual(hitung_rekomendasi_masak(0), 0)
        self.assertEqual(hitung_rekomendasi_masak(50), 55)
        self.assertEqual(hitung_rekomendasi_masak(41), 46)  # 41 x 1,10 = 45,1 -> 46
        with self.assertRaises(ValueError):
            hitung_rekomendasi_masak(-1)


class UjiEvaluasiModel(unittest.TestCase):
    """Black box: berkas metrik evaluasi model lengkap dan konsisten."""

    def test_metrics_json_lengkap_dan_valid(self):
        self.assertTrue(METRICS_PATH.exists(), f"Berkas metrik tidak ditemukan: {METRICS_PATH}")
        metrik = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

        for kunci in (
            "model",
            "target",
            "fitur",
            "jumlah_data_total",
            "jumlah_data_latih",
            "jumlah_data_uji",
            "mae",
            "r2",
            "rmse",
            "contoh_prediksi",
        ):
            self.assertIn(kunci, metrik)

        self.assertEqual(metrik["model"], "RandomForestRegressor")
        self.assertEqual(metrik["target"], "jumlah_terjual")
        self.assertEqual(metrik["fitur"], ["nama_menu", "hari", "shift", "cuaca", "ada_promo"])
        self.assertGreaterEqual(metrik["jumlah_data_total"], 200)
        self.assertEqual(
            metrik["jumlah_data_latih"] + metrik["jumlah_data_uji"], metrik["jumlah_data_total"]
        )
        self.assertGreaterEqual(metrik["mae"], 0)
        self.assertGreaterEqual(metrik["rmse"], metrik["mae"])
        self.assertGreater(metrik["r2"], 0, "Model harus lebih baik daripada sekadar menebak rata-rata.")
        self.assertLessEqual(metrik["r2"], 1)

    def test_contoh_prediksi_konsisten(self):
        metrik = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        contoh = metrik["contoh_prediksi"]
        self.assertTrue(contoh, "Tabel evaluasi harus berisi contoh prediksi.")
        for baris in contoh:
            with self.subTest(menu=baris.get("nama_menu"), hari=baris.get("hari"), shift=baris.get("shift")):
                self.assertGreaterEqual(baris["aktual"], 0)
                self.assertGreaterEqual(baris["prediksi"], 0)
                self.assertAlmostEqual(
                    baris["selisih"], abs(baris["aktual"] - baris["prediksi"]), places=2
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
