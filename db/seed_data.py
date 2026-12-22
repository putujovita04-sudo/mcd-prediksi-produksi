"""Mengisi data awal (seed) ke basis data SQLite aplikasi McDonald's.

Isi data awal:
- 2 akun demo: Staf Dapur dan Manajer Gerai
- 4 menu: Burger Daging, Ayam Krispi, Kentang Goreng, Nugget
  (masing-masing dengan biaya per porsi dan harga jual)
- 12 catatan shift awal: 4 menu x 3 shift (Pagi, Siang, Malam)

Skrip ini aman dijalankan berulang kali (idempoten): data yang sudah ada
tidak akan terduplikasi. Gunakan opsi ``--reset`` untuk membangun ulang
basis data dari nol.

Contoh pemakaian:
    python db/seed_data.py
    python db/seed_data.py --reset
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

# Saat dijalankan langsung (python db/seed_data.py), direktori akar proyek
# belum ada di sys.path. Tambahkan agar impor paket "db" tetap berhasil.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.database import DB_PATH, get_connection, hash_password, init_db

# ---------------------------------------------------------------------------
# Data demo akun pengguna
# ---------------------------------------------------------------------------
DEMO_USERS = [
    {
        "nama": "Budi Santoso",
        "email": "staf@mcdonalds.demo",
        "password": "staf123",
        "role": "staf",
    },
    {
        "nama": "Siti Rahma",
        "email": "manajer@mcdonalds.demo",
        "password": "manajer123",
        "role": "manajer",
    },
]

# ---------------------------------------------------------------------------
# Data menu (nilai dalam rupiah)
# ---------------------------------------------------------------------------
DEMO_MENUS = [
    {
        "kode_menu": "BRG-01",
        "nama_menu": "Burger Daging",
        "biaya_per_porsi": 12_000,
        "harga_jual": 28_000,
    },
    {
        "kode_menu": "AYM-01",
        "nama_menu": "Ayam Krispi",
        "biaya_per_porsi": 10_000,
        "harga_jual": 25_000,
    },
    {
        "kode_menu": "KTG-01",
        "nama_menu": "Kentang Goreng",
        "biaya_per_porsi": 4_500,
        "harga_jual": 15_000,
    },
    {
        "kode_menu": "NGG-01",
        "nama_menu": "Nugget",
        "biaya_per_porsi": 8_000,
        "harga_jual": 20_000,
    },
]

# ---------------------------------------------------------------------------
# Data 12 catatan shift awal (untuk satu hari operasional terakhir)
# Jumlah sisa dihitung otomatis: jumlah_dimasak - jumlah_terjual.
# ---------------------------------------------------------------------------
DEMO_SHIFT_LOGS = [
    # Shift Pagi: cuaca cerah, tanpa promo
    {"nama_menu": "Burger Daging", "shift": "Pagi", "cuaca": "Cerah", "ada_promo": 0,
     "jumlah_dimasak": 40, "jumlah_terjual": 34},
    {"nama_menu": "Ayam Krispi", "shift": "Pagi", "cuaca": "Cerah", "ada_promo": 0,
     "jumlah_dimasak": 45, "jumlah_terjual": 41},
    {"nama_menu": "Kentang Goreng", "shift": "Pagi", "cuaca": "Cerah", "ada_promo": 0,
     "jumlah_dimasak": 50, "jumlah_terjual": 38},
    {"nama_menu": "Nugget", "shift": "Pagi", "cuaca": "Cerah", "ada_promo": 0,
     "jumlah_dimasak": 35, "jumlah_terjual": 30},

    # Shift Siang: cuaca cerah, ada promo
    {"nama_menu": "Burger Daging", "shift": "Siang", "cuaca": "Cerah", "ada_promo": 1,
     "jumlah_dimasak": 70, "jumlah_terjual": 68},
    {"nama_menu": "Ayam Krispi", "shift": "Siang", "cuaca": "Cerah", "ada_promo": 1,
     "jumlah_dimasak": 80, "jumlah_terjual": 76},
    {"nama_menu": "Kentang Goreng", "shift": "Siang", "cuaca": "Cerah", "ada_promo": 1,
     "jumlah_dimasak": 90, "jumlah_terjual": 81},
    {"nama_menu": "Nugget", "shift": "Siang", "cuaca": "Cerah", "ada_promo": 1,
     "jumlah_dimasak": 60, "jumlah_terjual": 55},

    # Shift Malam: cuaca hujan, tanpa promo (sisa makanan tinggi)
    {"nama_menu": "Burger Daging", "shift": "Malam", "cuaca": "Hujan", "ada_promo": 0,
     "jumlah_dimasak": 55, "jumlah_terjual": 38},
    {"nama_menu": "Ayam Krispi", "shift": "Malam", "cuaca": "Hujan", "ada_promo": 0,
     "jumlah_dimasak": 60, "jumlah_terjual": 44},
    {"nama_menu": "Kentang Goreng", "shift": "Malam", "cuaca": "Hujan", "ada_promo": 0,
     "jumlah_dimasak": 70, "jumlah_terjual": 41},
    {"nama_menu": "Nugget", "shift": "Malam", "cuaca": "Hujan", "ada_promo": 0,
     "jumlah_dimasak": 45, "jumlah_terjual": 30},
]

# Nama hari dalam Bahasa Indonesia sesuai urutan tanggal.weekday()
# (0 = Senin ... 6 = Minggu).
NAMA_HARI = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")

# Perkiraan jam pencatatan akhir tiap shift (untuk kolom created_at)
JAM_PENCATATAN = {"Pagi": "10:00:00", "Siang": "16:00:00", "Malam": "23:00:00"}


def seed_users(conn) -> int:
    """Menambahkan akun demo yang belum ada. Mengembalikan jumlah akun baru."""
    jumlah_baru = 0
    for user in DEMO_USERS:
        baris = conn.execute(
            "SELECT id FROM users WHERE email = ?", (user["email"],)
        ).fetchone()
        if baris is not None:
            continue  # Akun sudah ada, jangan dibuat ulang
        conn.execute(
            "INSERT INTO users (nama, email, password_hash, role) VALUES (?, ?, ?, ?)",
            (
                user["nama"],
                user["email"],
                hash_password(user["password"]),
                user["role"],
            ),
        )
        jumlah_baru += 1
    return jumlah_baru


def seed_menus(conn) -> int:
    """Menambahkan menu demo yang belum ada. Mengembalikan jumlah menu baru."""
    jumlah_baru = 0
    for menu in DEMO_MENUS:
        baris = conn.execute(
            "SELECT id FROM menus WHERE kode_menu = ? OR nama_menu = ?",
            (menu["kode_menu"], menu["nama_menu"]),
        ).fetchone()
        if baris is not None:
            continue  # Menu sudah ada
        conn.execute(
            """
            INSERT INTO menus (kode_menu, nama_menu, biaya_per_porsi, harga_jual)
            VALUES (?, ?, ?, ?)
            """,
            (
                menu["kode_menu"],
                menu["nama_menu"],
                menu["biaya_per_porsi"],
                menu["harga_jual"],
            ),
        )
        jumlah_baru += 1
    return jumlah_baru


def seed_shift_logs(conn, tanggal_log: date | None = None) -> int:
    """Menambahkan 12 catatan shift awal bila tabel shift_logs masih kosong.

    Mengembalikan jumlah catatan yang ditambahkan. Jika sudah ada catatan,
    fungsi ini tidak melakukan apa pun agar data tidak terduplikasi.
    """
    jumlah_ada = conn.execute("SELECT COUNT(*) FROM shift_logs").fetchone()[0]
    if jumlah_ada > 0:
        return 0

    # Ambil ID menu dan ID staf dapur yang sudah tersimpan
    menu_id = {
        baris["nama_menu"]: baris["id"]
        for baris in conn.execute("SELECT id, nama_menu FROM menus")
    }
    staf = conn.execute(
        "SELECT id FROM users WHERE role = 'staf' ORDER BY id LIMIT 1"
    ).fetchone()
    if staf is None:
        raise RuntimeError("Akun staf belum tersedia; jalankan seed_users terlebih dahulu.")

    # Tanggal bawaan: kemarin, agar data terasa mutakhir saat aplikasi didemokan
    tanggal = tanggal_log or (date.today() - timedelta(days=1))
    tanggal_teks = tanggal.isoformat()
    hari = NAMA_HARI[tanggal.weekday()]

    jumlah_baru = 0
    for log in DEMO_SHIFT_LOGS:
        nama_menu = log["nama_menu"]
        if nama_menu not in menu_id:
            raise RuntimeError(f"Menu '{nama_menu}' tidak ditemukan di tabel menus.")
        sisa = log["jumlah_dimasak"] - log["jumlah_terjual"]
        if sisa < 0:
            raise ValueError(
                f"Jumlah terjual {nama_menu} ({log['shift']}) melebihi jumlah dimasak."
            )
        conn.execute(
            """
            INSERT INTO shift_logs (
                menu_id, tanggal, hari, shift, cuaca, ada_promo,
                jumlah_dimasak, jumlah_terjual, jumlah_sisa,
                dicatat_oleh, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                menu_id[nama_menu],
                tanggal_teks,
                hari,
                log["shift"],
                log["cuaca"],
                log["ada_promo"],
                log["jumlah_dimasak"],
                log["jumlah_terjual"],
                sisa,
                staf["id"],
                f"{tanggal_teks} {JAM_PENCATATAN[log['shift']]}",
            ),
        )
        jumlah_baru += 1
    return jumlah_baru


def seed_all(reset: bool = False, db_path: str | Path | None = None) -> dict:
    """Menjalankan seluruh proses seed dan mengembalikan ringkasan hasilnya.

    Jika ``reset`` bernilai True, berkas basis data lama dihapus terlebih
    dahulu sehingga skema dan data dibuat ulang dari awal.
    """
    path = Path(db_path) if db_path is not None else DB_PATH
    if reset and path.exists():
        path.unlink()  # Hapus berkas DB lama sebelum membangun ulang

    init_db(path)  # Pastikan tabel & indeks sudah terbentuk
    conn = get_connection(path)
    try:
        with conn:  # Transaksi: commit otomatis bila sukses, rollback bila error
            akun_baru = seed_users(conn)
            menu_baru = seed_menus(conn)
            log_baru = seed_shift_logs(conn)
        total = {
            "users": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "menus": conn.execute("SELECT COUNT(*) FROM menus").fetchone()[0],
            "shift_logs": conn.execute("SELECT COUNT(*) FROM shift_logs").fetchone()[0],
        }
    finally:
        conn.close()

    return {
        "db_path": path,
        "akun_baru": akun_baru,
        "menu_baru": menu_baru,
        "log_baru": log_baru,
        "total": total,
    }


def main() -> int:
    """Titik masuk ketika skrip dijalankan dari terminal."""
    parser = argparse.ArgumentParser(
        description="Mengisi data awal (akun demo, menu, catatan shift) ke SQLite."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Hapus basis data lama lalu buat ulang dari nol.",
    )
    args = parser.parse_args()

    try:
        hasil = seed_all(reset=args.reset)
    except Exception as exc:  # Tampilkan pesan error yang jelas dalam Bahasa Indonesia
        print(f"[GAGAL] Proses seed data gagal: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("SEED DATA APLIKASI McDONALDS - SELESAI")
    print("=" * 60)
    print(f"Lokasi basis data  : {hasil['db_path']}")
    print(f"Data baru ditambahkan -> akun: {hasil['akun_baru']}, "
          f"menu: {hasil['menu_baru']}, catatan shift: {hasil['log_baru']}")
    print(f"Total isi basis data  -> users: {hasil['total']['users']}, "
          f"menus: {hasil['total']['menus']}, "
          f"shift_logs: {hasil['total']['shift_logs']}")
    print("-" * 60)
    print("Akun demo (email / password / peran):")
    for user in DEMO_USERS:
        print(f"  - {user['email']} / {user['password']} / {user['role']}")
    if hasil["log_baru"] == 0:
        print("Catatan shift awal sudah ada sebelumnya, tidak ditambahkan ulang.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
