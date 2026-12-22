"""Modul prediksi produksi dan rekomendasi aksi untuk gerai McDonald's.

Modul ini memanggil model RandomForestRegressor yang sudah dilatih
(``ml/model.pkl``) untuk:
1. Memprediksi jumlah porsi yang kemungkinan terjual pada suatu shift.
2. Menghitung rekomendasi jumlah masak optimal (prediksi + cadangan aman 10%).
3. Menentukan tingkat risiko sisa makanan (Rendah/Sedang/Tinggi) beserta
   saran tindakan dalam Bahasa Indonesia.

Tingkat risiko dihitung dari rasio prediksi permintaan terhadap rata-rata
permintaan menu tersebut pada seluruh kombinasi kondisi (hari, shift, cuaca,
promo). Semakin rendah permintaan dibanding kebiasaan menu, semakin besar
risiko sisa makanan bila porsi dimasak dalam jumlah normal. Prediksi ini
adalah alat bantu keputusan (human-in-the-loop), bukan aturan kaku.

Contoh pemakaian:
    from ml.predictor import prediksi_produksi
    hasil = prediksi_produksi("Ayam Krispi", "Sabtu", "Siang", "Cerah", 1)

Atau jalankan demo dari terminal:
    python ml/predictor.py
"""

from __future__ import annotations

import warnings
from collections import UserList
from decimal import ROUND_CEILING, Decimal
from functools import lru_cache
from numbers import Integral
from pathlib import Path

import joblib
import pandas as pd

# Lokasi model relatif terhadap akar proyek
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "model.pkl"

# Nilai kategori yang sah sesuai dataset pelatihan
NAMA_MENU_VALID = ("Burger Daging", "Ayam Krispi", "Kentang Goreng", "Nugget")
HARI_VALID = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")
SHIFT_VALID = ("Pagi", "Siang", "Malam")
CUACA_VALID = ("Cerah", "Hujan")

# Cadangan aman produksi: 10% di atas prediksi penjualan
PERSEN_CADANGAN_AMAN = 0.10

# Ambang batas risiko sisa makanan berdasarkan rasio permintaan terhadap
# rata-rata kondisi menu: >= 0.95 Rendah, >= 0.80 Sedang, < 0.80 Tinggi.
BATAS_RISIKO_RENDAH = 0.95
BATAS_RISIKO_SEDANG = 0.80


class ModelGagalDimuatError(RuntimeError):
    """Dilempar bila berkas model prediksi tidak ditemukan, rusak, atau tidak kompatibel.

    Aplikasi menangkap exception ini untuk menampilkan pesan yang dapat
    ditindaklanjuti dalam Bahasa Indonesia tanpa menghentikan halaman.
    """


class _RemainderColsListKompatibel(UserList):
    """Alias kelas internal scikit-learn 1.6.1 untuk kompatibilitas model lama.

    ``ml/model.pkl`` dibuat dengan scikit-learn 1.6.1 dan menyimpan referensi
    ke ``sklearn.compose._column_transformer._RemainderColsList``. Kelas
    tersebut dihapus pada scikit-learn 1.7+, sehingga perlu disediakan kembali
    agar model dapat dimuat di Python 3.14+ (scikit-learn 1.7.2).
    """

    def __init__(
        self,
        columns=(),
        *,
        future_dtype=None,
        warning_was_emitted=False,
        warning_enabled=True,
    ):
        super().__init__(columns)
        self.future_dtype = future_dtype
        self.warning_was_emitted = warning_was_emitted
        self.warning_enabled = warning_enabled


def _siapkan_kompatibilitas_sklearn() -> None:
    """Menyediakan alias kelas lama agar model hasil pelatihan 1.6.1 tetap bisa dimuat."""
    try:
        from sklearn.compose import _column_transformer
    except ImportError:
        return
    if not hasattr(_column_transformer, "_RemainderColsList"):
        _column_transformer._RemainderColsList = _RemainderColsListKompatibel


@lru_cache(maxsize=1)
def muat_model(model_path: str | None = None):
    """Memuat model dari disk sekali saja (di-cache), lalu mengembalikannya.

    Bila model tidak ditemukan atau gagal dibaca (misalnya karena perbedaan
    versi scikit-learn), raise ``ModelGagalDimuatError`` dengan pesan Bahasa
    Indonesia yang jelas agar pemanggil dapat menampilkannya ke pengguna.
    """
    path = Path(model_path) if model_path is not None else MODEL_PATH
    if not path.exists():
        raise ModelGagalDimuatError(
            f"Model prediksi tidak ditemukan di {path}. Pastikan berkas ml/model.pkl "
            "tersedia di proyek, atau jalankan 'python ml/train_model.py' untuk melatih ulang model."
        )
    _siapkan_kompatibilitas_sklearn()
    try:
        with warnings.catch_warnings():
            # Model dilatih dengan 1.6.1; peringatan versi saat dimuat di 1.7.2 tidak mengganggu.
            warnings.filterwarnings("ignore", message="Trying to unpickle estimator")
            return joblib.load(path)
    except Exception as exc:
        raise ModelGagalDimuatError(
            f"Model prediksi gagal dimuat dari {path}. Berkas model kemungkinan rusak atau dibuat "
            "dengan versi scikit-learn yang tidak cocok (gunakan scikit-learn==1.6.1 atau 1.7.2 pada Python 3.14+). "
            f"Detail teknis: {type(exc).__name__}: {exc}. "
            "Jalankan ulang 'python ml/train_model.py' untuk melatih ulang model."
        ) from exc


def _validasi_input(
    nama_menu: str,
    hari: str,
    shift: str,
    cuaca: str,
    ada_promo: bool | int,
) -> int:
    """Memeriksa nilai masukan dan mengembalikan ada_promo dalam bentuk 0/1."""
    daftar_valid = [
        ("nama_menu", nama_menu, NAMA_MENU_VALID),
        ("hari", hari, HARI_VALID),
        ("shift", shift, SHIFT_VALID),
        ("cuaca", cuaca, CUACA_VALID),
    ]
    for nama_kolom, nilai, pilihan in daftar_valid:
        if nilai not in pilihan:
            raise ValueError(
                f"{nama_kolom} '{nilai}' tidak dikenali. Pilihan yang tersedia: "
                + ", ".join(pilihan)
            )

    # Terima boolean (centang Streamlit) maupun bilangan bulat 0/1
    if isinstance(ada_promo, Integral) and int(ada_promo) in (0, 1):
        return int(ada_promo)
    raise ValueError("ada_promo harus bernilai 0 (tidak ada promo) atau 1 (ada promo).")


def prediksi_terjual(
    nama_menu: str,
    hari: str,
    shift: str,
    cuaca: str,
    ada_promo: bool | int,
    model_path: str | None = None,
) -> int:
    """Memprediksi jumlah porsi yang akan terjual (dibulatkan ke bilangan bulat)."""
    promo = _validasi_input(nama_menu, hari, shift, cuaca, ada_promo)
    model = muat_model(model_path)

    # Susun satu baris data dengan nama kolom yang sama seperti saat pelatihan
    fitur = pd.DataFrame(
        [
            {
                "nama_menu": nama_menu,
                "hari": hari,
                "shift": shift,
                "cuaca": cuaca,
                "ada_promo": promo,
            }
        ]
    )
    try:
        prediksi = float(model.predict(fitur)[0])
    except Exception as exc:
        raise ModelGagalDimuatError(
            "Model prediksi tidak dapat menjalankan prediksi. Berkas model kemungkinan dibuat "
            "dengan versi scikit-learn yang tidak cocok (gunakan scikit-learn==1.6.1 atau 1.7.2 pada Python 3.14+). "
            f"Detail teknis: {type(exc).__name__}: {exc}. "
            "Jalankan ulang 'python ml/train_model.py' untuk melatih ulang model."
        ) from exc
    return max(0, int(round(prediksi)))


def hitung_rekomendasi_masak(
    prediksi_terjual: float, persen_cadangan: float = PERSEN_CADANGAN_AMAN
) -> int:
    """Menghitung rekomendasi jumlah masak: prediksi + cadangan aman (dibulatkan ke atas).

    Perhitungan memakai Decimal agar bebas galat pembulatan biner, misalnya
    50 + 10% menghasilkan tepat 55 (bukan 56 karena 55.00000000000001).
    """
    if prediksi_terjual < 0:
        raise ValueError("Prediksi penjualan tidak boleh bernilai negatif.")
    if persen_cadangan < 0:
        raise ValueError("Persentase cadangan aman tidak boleh bernilai negatif.")

    prediksi = Decimal(str(prediksi_terjual))
    cadangan = Decimal(str(persen_cadangan))
    target = (prediksi * (Decimal("1") + cadangan)).to_integral_value(
        rounding=ROUND_CEILING
    )
    return max(0, int(target))


@lru_cache(maxsize=None)
def rata_rata_permintaan_menu(nama_menu: str, model_path: str | None = None) -> float:
    """Menghitung rata-rata prediksi permintaan sebuah menu pada semua kondisi.

    Ada 7 hari x 3 shift x 2 cuaca x 2 status promo = 84 kombinasi kondisi.
    Nilai ini dipakai sebagai pembanding untuk menilai risiko sisa makanan.
    """
    daftar_kondisi = [
        {
            "nama_menu": nama_menu,
            "hari": hari,
            "shift": shift,
            "cuaca": cuaca,
            "ada_promo": promo,
        }
        for hari in HARI_VALID
        for shift in SHIFT_VALID
        for cuaca in CUACA_VALID
        for promo in (0, 1)
    ]
    fitur = pd.DataFrame(daftar_kondisi)
    try:
        prediksi_semua = muat_model(model_path).predict(fitur)
    except ModelGagalDimuatError:
        raise
    except Exception as exc:
        raise ModelGagalDimuatError(
            "Model prediksi tidak dapat menghitung rata-rata permintaan menu. Berkas model "
            "kemungkinan dibuat dengan versi scikit-learn yang tidak cocok (gunakan scikit-learn==1.6.1 atau 1.7.2 pada Python 3.14+). "
            f"Detail teknis: {type(exc).__name__}: {exc}. "
            "Jalankan ulang 'python ml/train_model.py' untuk melatih ulang model."
        ) from exc
    return float(prediksi_semua.mean())


def tentukan_tingkat_risiko(rasio_permintaan: float) -> str:
    """Menentukan tingkat risiko sisa makanan dari rasio permintaan terhadap rata-rata menu."""
    if rasio_permintaan >= BATAS_RISIKO_RENDAH:
        return "Rendah"
    if rasio_permintaan >= BATAS_RISIKO_SEDANG:
        return "Sedang"
    return "Tinggi"


def buat_saran_aksi(
    tingkat_risiko: str,
    prediksi_terjual: int,
    rekomendasi_masak: int,
    rasio_permintaan: float,
) -> str:
    """Menyusun saran tindakan praktis dalam Bahasa Indonesia sesuai tingkat risiko."""
    penurunan_persen = max(0, int(round((1 - rasio_permintaan) * 100)))

    if tingkat_risiko == "Rendah":
        return (
            f"Permintaan diperkirakan normal atau tinggi ({prediksi_terjual} porsi). "
            f"Masak sesuai rekomendasi {rekomendasi_masak} porsi, siapkan bahan tambahan, "
            "dan jaga rotasi stok agar menu tetap segar."
        )
    if tingkat_risiko == "Sedang":
        return (
            f"Permintaan diperkirakan turun sekitar {penurunan_persen}% dibanding rata-rata menu. "
            f"Masak {rekomendasi_masak} porsi secara bertahap dan siapkan paket promo hemat "
            "atau diskon cepat menjelang akhir shift."
        )
    return (
        f"Permintaan diperkirakan turun sekitar {penurunan_persen}% dibanding rata-rata menu. "
        f"Kurangi produksi bertahap, masak maksimal {rekomendasi_masak} porsi, dan siapkan "
        "paket promo jam sepi atau diskon cepat sejak awal shift."
    )


def prediksi_produksi(
    nama_menu: str,
    hari: str,
    shift: str,
    cuaca: str,
    ada_promo: bool | int,
    model_path: str | None = None,
) -> dict:
    """Fungsi utama: prediksi penjualan, rekomendasi masak, risiko, dan saran aksi.

    Mengembalikan kamus dengan kunci utama:
    - ``prediksi_terjual``     : estimasi porsi terjual (int)
    - ``rekomendasi_masak``    : target masak optimal + cadangan aman 10% (int)
    - ``tingkat_risiko_sisa``  : "Rendah" / "Sedang" / "Tinggi"
    - ``saran_aksi``           : saran tindakan praktis (Bahasa Indonesia)
    """
    promo = _validasi_input(nama_menu, hari, shift, cuaca, ada_promo)
    prediksi = prediksi_terjual(nama_menu, hari, shift, cuaca, promo, model_path)
    rekomendasi = hitung_rekomendasi_masak(prediksi)

    rata_rata = rata_rata_permintaan_menu(nama_menu, model_path)
    rasio = prediksi / rata_rata if rata_rata > 0 else 0.0
    tingkat_risiko = tentukan_tingkat_risiko(rasio)
    saran = buat_saran_aksi(tingkat_risiko, prediksi, rekomendasi, rasio)

    return {
        "nama_menu": nama_menu,
        "hari": hari,
        "shift": shift,
        "cuaca": cuaca,
        "ada_promo": promo,
        "prediksi_terjual": prediksi,
        "rekomendasi_masak": rekomendasi,
        "cadangan_aman": rekomendasi - prediksi,
        "rata_rata_menu": round(rata_rata, 2),
        "rasio_permintaan": round(rasio, 3),
        "tingkat_risiko_sisa": tingkat_risiko,
        "saran_aksi": saran,
    }


def _demo_terminal() -> None:
    """Menampilkan beberapa contoh simulasi prediksi di terminal."""
    contoh_kondisi = [
        ("Burger Daging", "Sabtu", "Siang", "Cerah", 1),
        ("Ayam Krispi", "Selasa", "Pagi", "Cerah", 0),
        ("Kentang Goreng", "Rabu", "Malam", "Hujan", 0),
        ("Nugget", "Jumat", "Siang", "Hujan", 1),
        ("Kentang Goreng", "Minggu", "Siang", "Cerah", 1),
    ]
    print("=" * 78)
    print("DEMO PREDIKSI PRODUKSI & RISIKO SISA MAKANAN")
    print("=" * 78)
    for menu, hari, shift, cuaca, promo in contoh_kondisi:
        hasil = prediksi_produksi(menu, hari, shift, cuaca, promo)
        print(
            f"{menu} | {hari} {shift} | {cuaca} | promo={promo}\n"
            f"  Prediksi terjual : {hasil['prediksi_terjual']} porsi\n"
            f"  Rekomendasi masak: {hasil['rekomendasi_masak']} porsi "
            f"(cadangan aman {hasil['cadangan_aman']} porsi)\n"
            f"  Tingkat risiko   : {hasil['tingkat_risiko_sisa']} "
            f"(rasio permintaan {hasil['rasio_permintaan']:.2f} x rata-rata menu)\n"
            f"  Saran aksi       : {hasil['saran_aksi']}"
        )
        print("-" * 78)


if __name__ == "__main__":
    _demo_terminal()
