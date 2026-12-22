"""Melatih model prediksi penjualan per shift dengan RandomForestRegressor.

Alur kerja:
1. Membaca dataset dummy ``data/mcd_produksi_dummy.csv`` (200 baris).
2. Membagi data menjadi 80% latih dan 20% uji secara acak (random_state=42).
3. Melatih pipeline OneHotEncoder + RandomForestRegressor.
4. Menghitung metrik MAE dan R² pada data uji.
5. Menyimpan model ke ``ml/model.pkl`` dan ringkasan evaluasi ke ``ml/metrics.json``.

Jalankan dari terminal:
    python ml/train_model.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Lokasi berkas dihitung relatif terhadap akar proyek agar tidak bergantung
# pada direktori kerja saat skrip dijalankan.
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "mcd_produksi_dummy.csv"
MODEL_PATH = BASE_DIR / "ml" / "model.pkl"
METRICS_PATH = BASE_DIR / "ml" / "metrics.json"

# Daftar kolom sesuai rancangan fitur pada PRD
FITUR_KATEGORI = ["nama_menu", "hari", "shift", "cuaca"]
FITUR_NUMERIK = ["ada_promo"]
KOLOM_FITUR = FITUR_KATEGORI + FITUR_NUMERIK
KOLOM_TARGET = "jumlah_terjual"
KOLOM_WAJIB = KOLOM_FITUR + [KOLOM_TARGET]

# Proporsi data uji 20% (data latih 80%) dan seed agar hasil dapat diulang
PROPORSI_UJI = 0.20
RANDOM_STATE = 42
JUMLAH_CONTOH_EVALUASI = 8

# Hyperparameter RandomForestRegressor
PARAMETER_MODEL = {
    "n_estimators": 300,
    "min_samples_leaf": 2,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def muat_dataset(data_path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Membaca CSV dan memastikan seluruh kolom wajib tersedia."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {path}. Pastikan file CSV dummy sudah dibuat."
        )

    data = pd.read_csv(path)
    kolom_hilang = [kolom for kolom in KOLOM_WAJIB if kolom not in data.columns]
    if kolom_hilang:
        raise ValueError(
            "Kolom wajib tidak ditemukan pada dataset: " + ", ".join(kolom_hilang)
        )
    if data[KOLOM_WAJIB].isna().any().any():
        raise ValueError("Dataset mengandung nilai kosong (NaN) pada kolom wajib.")

    # Pastikan tipe data sesuai: fitur kategori berupa teks, ada_promo & target bilangan bulat
    for kolom in FITUR_KATEGORI:
        data[kolom] = data[kolom].astype(str).str.strip()
    data["ada_promo"] = data["ada_promo"].astype(int)
    data[KOLOM_TARGET] = data[KOLOM_TARGET].astype(int)
    return data


def buat_pipeline() -> Pipeline:
    """Membuat pipeline preprocessing kategori + model RandomForestRegressor."""
    preprocessor = ColumnTransformer(
        transformers=[
            # OneHotEncoder mengubah nama menu, hari, shift, dan cuaca menjadi kolom 0/1.
            # handle_unknown="ignore" membuat prediksi tetap berjalan untuk kategori baru.
            ("kategori", OneHotEncoder(handle_unknown="ignore"), FITUR_KATEGORI),
            # ada_promo (0/1) langsung dipakai sebagai fitur numerik
            ("numerik", "passthrough", FITUR_NUMERIK),
        ]
    )
    regressor = RandomForestRegressor(**PARAMETER_MODEL)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def latih_dan_evaluasi(
    data_path: str | Path = DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict:
    """Melatih model, mengevaluasi pada data uji, lalu menyimpan model dan metrik."""
    data = muat_dataset(data_path)
    X = data[KOLOM_FITUR]
    y = data[KOLOM_TARGET]

    # Pembagian 80% latih / 20% uji; random_state menjaga hasil tetap konsisten
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=PROPORSI_UJI, random_state=RANDOM_STATE
    )

    model = buat_pipeline()
    model.fit(X_latih, y_latih)

    # Prediksi pada data uji yang belum pernah dilihat model
    prediksi_uji = model.predict(X_uji)
    mae = float(mean_absolute_error(y_uji, prediksi_uji))
    r2 = float(r2_score(y_uji, prediksi_uji))
    rmse = float(root_mean_squared_error(y_uji, prediksi_uji))

    # Ambil 8 contoh baris data uji untuk ditampilkan di halaman Evaluasi Model AI
    contoh_prediksi = []
    for posisi in range(min(JUMLAH_CONTOH_EVALUASI, len(X_uji))):
        baris = X_uji.iloc[posisi]
        aktual = int(y_uji.iloc[posisi])
        prediksi = float(prediksi_uji[posisi])
        contoh_prediksi.append(
            {
                "nama_menu": str(baris["nama_menu"]),
                "hari": str(baris["hari"]),
                "shift": str(baris["shift"]),
                "cuaca": str(baris["cuaca"]),
                "ada_promo": int(baris["ada_promo"]),
                "aktual": aktual,
                "prediksi": round(prediksi, 2),
                "selisih": round(abs(aktual - prediksi), 2),
            }
        )

    metrics = {
        "model": "RandomForestRegressor",
        "target": KOLOM_TARGET,
        "fitur": KOLOM_FITUR,
        "parameter_model": PARAMETER_MODEL,
        "jumlah_data_total": int(len(data)),
        "jumlah_data_latih": int(len(X_latih)),
        "jumlah_data_uji": int(len(X_uji)),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "contoh_prediksi": contoh_prediksi,
        "dibuat_pada": datetime.now().isoformat(timespec="seconds"),
    }

    # Simpan model dan metrik; buat direktori tujuan bila belum ada
    model_path = Path(model_path)
    metrics_path = Path(metrics_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> int:
    """Menjalankan pelatihan dan mencetak ringkasan metrik ke terminal."""
    try:
        metrics = latih_dan_evaluasi()
    except Exception as exc:
        print(f"[GAGAL] Pelatihan model gagal: {exc}")
        return 1

    print("=" * 64)
    print("PELATIHAN MODEL PREDIKSI PRODUKSI McDONALDS - SELESAI")
    print("=" * 64)
    print(f"Dataset            : {DATA_PATH}")
    print(
        f"Jumlah data        : {metrics['jumlah_data_total']} baris "
        f"(latih {metrics['jumlah_data_latih']} / uji {metrics['jumlah_data_uji']})"
    )
    print(f"Model              : {metrics['model']}")
    print("-" * 64)
    print(f"MAE  (rata-rata selisih absolut) : {metrics['mae']:.4f} porsi")
    print(f"R2   (koefisien determinasi)     : {metrics['r2']:.4f}")
    print(f"RMSE (akar rata-rata kuadrat)    : {metrics['rmse']:.4f} porsi")
    print("-" * 64)
    print(f"8 contoh penjualan aktual vs prediksi (data uji):")
    print(
        f"{'No':<3} {'Menu':<16} {'Hari':<7} {'Shift':<6} {'Cuaca':<6} "
        f"{'Promo':<5} {'Aktual':>6} {'Prediksi':>9} {'Selisih':>8}"
    )
    for nomor, contoh in enumerate(metrics["contoh_prediksi"], start=1):
        print(
            f"{nomor:<3} {contoh['nama_menu']:<16} {contoh['hari']:<7} "
            f"{contoh['shift']:<6} {contoh['cuaca']:<6} {contoh['ada_promo']:<5} "
            f"{contoh['aktual']:>6} {contoh['prediksi']:>9.2f} {contoh['selisih']:>8.2f}"
        )
    print("-" * 64)
    print(f"Model disimpan di  : {MODEL_PATH}")
    print(f"Metrik disimpan di : {METRICS_PATH}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
