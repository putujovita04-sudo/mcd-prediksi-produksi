"""Skema, koneksi, dan utilitas keamanan basis data SQLite.

Basis data disimpan di ``db/mcdonalds.db`` dan berisi tiga tabel utama:
``users``, ``menus``, serta ``shift_logs``.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from pathlib import Path

# Lokasi berkas basis data, dihitung relatif terhadap berkas ini
# agar tetap benar meskipun skrip dijalankan dari direktori yang berbeda.
DB_PATH = Path(__file__).resolve().parent / "mcdonalds.db"

# Daftar nilai sah untuk kolom yang dibatasi (CHECK constraint).
ROLE_VALID = ("staf", "manajer")
SHIFT_VALID = ("Pagi", "Siang", "Malam")
CUACA_VALID = ("Cerah", "Hujan")
HARI_VALID = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")

# Parameter hashing password memakai PBKDF2-HMAC-SHA256 dari pustaka standar
# (tidak memerlukan pustaka eksternal maupun koneksi internet).
ALGORITMA_HASH = "sha256"
ITERASI_HASH = 200_000
PANJANG_SALT = 16

# Pernyataan SQL untuk membuat seluruh tabel dan indeks.
# Aman dijalankan berulang kali karena memakai IF NOT EXISTS.
SCHEMA_SQL = """
-- Tabel pengguna: staf dapur dan manajer gerai
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    nama          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL CHECK (role IN ('staf', 'manajer'))
);

-- Tabel menu beserta biaya bahan baku per porsi dan harga jual (dalam rupiah)
CREATE TABLE IF NOT EXISTS menus (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kode_menu      TEXT NOT NULL UNIQUE,
    nama_menu      TEXT NOT NULL UNIQUE,
    biaya_per_porsi INTEGER NOT NULL CHECK (biaya_per_porsi >= 0),
    harga_jual     INTEGER NOT NULL CHECK (harga_jual >= 0),
    updated_at     TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- Tabel catatan penjualan dan sisa makanan per menu per shift
CREATE TABLE IF NOT EXISTS shift_logs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    menu_id        INTEGER NOT NULL,
    tanggal        TEXT NOT NULL,                     -- format YYYY-MM-DD
    hari           TEXT NOT NULL CHECK (hari IN
                       ('Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu')),
    shift          TEXT NOT NULL CHECK (shift IN ('Pagi', 'Siang', 'Malam')),
    cuaca          TEXT NOT NULL CHECK (cuaca IN ('Cerah', 'Hujan')),
    ada_promo      INTEGER NOT NULL DEFAULT 0 CHECK (ada_promo IN (0, 1)),
    jumlah_dimasak INTEGER NOT NULL CHECK (jumlah_dimasak >= 0),
    jumlah_terjual INTEGER NOT NULL CHECK (jumlah_terjual >= 0),
    jumlah_sisa    INTEGER NOT NULL CHECK (jumlah_sisa >= 0),
    dicatat_oleh   INTEGER NOT NULL,
    created_at     TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (menu_id) REFERENCES menus (id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    FOREIGN KEY (dicatat_oleh) REFERENCES users (id)
        ON UPDATE CASCADE ON DELETE RESTRICT,
    -- Terjual ditambah sisa tidak boleh melebihi jumlah yang dimasak
    CHECK (jumlah_terjual + jumlah_sisa <= jumlah_dimasak)
);

-- Indeks untuk mempercepat dasbor, filter, dan pelatihan model
CREATE INDEX IF NOT EXISTS idx_shift_logs_tanggal ON shift_logs (tanggal);
CREATE INDEX IF NOT EXISTS idx_shift_logs_menu ON shift_logs (menu_id);
CREATE INDEX IF NOT EXISTS idx_shift_logs_hari_shift ON shift_logs (hari, shift);
"""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Membuka koneksi SQLite dengan foreign key aktif dan baris berbentuk dict.

    Parameter ``db_path`` bersifat opsional; secara bawaan memakai ``DB_PATH``.
    Pemanggil bertanggung jawab menutup koneksi (``conn.close()``).
    """
    path = Path(db_path) if db_path is not None else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path | None = None) -> Path:
    """Membuat seluruh tabel dan indeks bila belum ada, lalu mengembalikan lokasi DB."""
    path = Path(db_path) if db_path is not None else DB_PATH
    conn = get_connection(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return path


def hash_password(password: str) -> str:
    """Mengubah password menjadi hash bergaram dengan format yang aman disimpan.

    Format tersimpan: ``pbkdf2_sha256$<iterasi>$<salt_hex>$<hash_hex>``.
    """
    if not isinstance(password, str) or not password:
        raise ValueError("Password tidak boleh kosong.")
    salt = secrets.token_bytes(PANJANG_SALT)
    digest = hashlib.pbkdf2_hmac(
        ALGORITMA_HASH, password.encode("utf-8"), salt, ITERASI_HASH
    )
    return f"pbkdf2_{ALGORITMA_HASH}${ITERASI_HASH}${salt.hex()}${digest.hex()}"


def verify_password(password: str, hash_tersimpan: str) -> bool:
    """Memeriksa kecocokan password dengan hash tersimpan (perbandingan waktu-konstan)."""
    try:
        skema, iterasi, salt_hex, hash_hex = hash_tersimpan.split("$")
        if skema != f"pbkdf2_{ALGORITMA_HASH}":
            return False
        digest = hashlib.pbkdf2_hmac(
            ALGORITMA_HASH,
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterasi),
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (AttributeError, ValueError):
        # Format hash tidak dikenal atau password bukan string
        return False
