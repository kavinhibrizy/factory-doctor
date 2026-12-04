# Factory Doctor: strategi lanjutan

Ditulis 4 Des 2026, sekitar 18:50 WIB.

| Batas waktu | WIB |
|---|---|
| Kuota upload (5 per hari) reset | 5 Des, 01:30 |
| **Upload ditutup** | **5 Des, 11:30** |

## 1. Posisi sekarang

| File | Skor publik |
|---|---|
| `improvements/submissions/submission_v6_s1.5.csv` (branch `improvements-v5`) | **0.9851** (terbaik) |
| branch `improvements-v5`, v5 | 0.9848 |
| `submission(3).csv` | 0.9846 |
| `submission(2).csv` | 0.9839 |

Peringkat terakhir yang diketahui: 46. Ranking final memakai 70% data private, berdasarkan upload dengan skor publik terbaik, jadi upload yang lebih rendah tidak menggantikan 0.9851.

**Target realistis:** perbaikan kecil. 0.99 kemungkinan besar tidak tercapai dengan langkah di bawah.

## 2. Temuan terbaru: *matched detector* untuk ketukan bearing

Diuji dengan LightGBM saja, 5 fold, `random_state=2026`:

| Fitur | Macro-F1 | Error | *Bearing fault* `motor_base` terlewat | Alarm bearing palsu |
|---|---|---|---|---|
| Fitur v2 | 0.97092 | 627 | 95 | 38 |
| + energi ringing (sudah ada di `notebook(3)`) | 0.97140 | 616 | 87 | 36 |
| **+ energi ringing + matched detector** | **0.97214** | **600** | **77** | **36** |

- Kenaikan matched detector terhadap baris kedua: +0.0007 (CI 95%: +0.0001 sampai +0.0014).
- **Belum diuji** pada ensemble penuh maupun split lain. Split 2026 sudah sering dipakai, jadi angkanya agak optimistis.
- Pada `bearing_housing`, detector tidak menemukan apa pun di kasus yang terlewat. Dugaan: labelnya salah.

### Spesifikasi detector (belum ada di repo)

Dihitung per mesin, tanpa label.

1. Haluskan kecepatan poros `f` (`refine_shaft_hz`), lalu ambil sinyal residual tanpa harmonik dan hum (`decomposition_features`). Keduanya ada di `notebook(3).ipynb`.
2. Band-pass Butterworth orde 4 (`sosfiltfilt`) pada **450–950 Hz** dan **550–850 Hz**. Envelope = `abs(hilbert(x))**2`.
3. Redam lonjakan tunggal (*process knock*): `e = min(env / median(env), cap)` dengan `cap` = **6** dan **25**, lalu standardisasi.
4. Tiga jenis kerusakan:

   | Jenis | Frekuensi ketukan | Frekuensi modulasi |
   |---|---|---|
   | outer | `bpfo_order * f` | tidak ada |
   | inner | `bpfi_order * f` | `f` |
   | ball | `2 * bsf_order * f` | `ftf_order * f` |

5. Coba 25 nilai *slip* dari 0.988 sampai 1.012 kali frekuensi ketukan.
6. Lipat `e` ke 64 bin fase. Korelasikan secara sirkular (semua 64 fase) dengan kernel `exp(-waktu/tau)` yang dikurangi rata-ratanya, `tau` = **2 ms** dan **5 ms**. Normalisasi dengan `sqrt(sum(kernel**2) * rata-rata jumlah sampel per bin)`. Hasilnya `z`.
7. Untuk jenis bermodulasi, ulangi dengan `e * exp(2j*pi*fm*t)` menjadi `zm`. Skor = maksimum `sqrt(max(z,0)**2 + 2*abs(zm)**2)`.
8. Fitur per kombinasi band × cap: untuk tiap jenis, skor `z` maksimum, skor bermodulasi, dan *slip* pada `z` maksimum; ditambah skor tertinggi dari ketiganya. Total 40 fitur.

Band 450–950 lebih kuat daripada 550–850 (AUC kasus terlewat vs sehat di `motor_base`: 0.77 vs 0.70).

## 3. Langkah berikutnya

1. **Buat `notebook(4)`** dari `notebook(3)`: tambahkan 40 fitur di atas ke `all_features`.
2. **Uji di split baru** (misalnya `random_state=777`): jalankan ensemble penuh **dengan dan tanpa** matched detector pada split yang sama.
3. **Putuskan:**
   - Naik: lanjut ke langkah 4.
   - Tidak naik: berhenti, tetap pakai 0.9851.
4. **Latih ulang di 100% data** (3 pengulangan), terapkan offset `1.5 × [0.65, -0.65, -0.55, 0.15, -0.45]` (urutan: bearing_fault, healthy, imbalance, looseness, misalignment), tulis `submission(4).csv`.
5. **Cek format** (10.000 baris, kolom `id,label`, semua id test), lalu upload.

**Perkiraan waktu di M1:** sekitar 1 jam (fitur detector ±20 menit untuk train dan test, notebook ±21 menit, uji pembanding di split baru ±10–20 menit).

**Soal GPU:** pembuatan fitur, LightGBM, dan XGBoost berjalan di CPU. GPU hanya mempercepat MLP, jadi tidak banyak memangkas waktu.

## 4. Opsi lain, kalau masih ada waktu

| Opsi | Catatan |
|---|---|
| Upload `submission_v6_s2.0.csv` | Murni coba-coba di leaderboard: CV-nya lebih buruk (0.9698 vs 0.9719). Ada risiko di private. |
| Setel detector (`tau`, rentang slip, band, cap) | Potensi kecil. Mudah *overfit* ke satu split, jadi konfirmasi di split baru. |
| Simulator sinyal kerusakan + CNN *pre-trained* | Belum diuji, butuh berjam-jam. **Tanya panitia dulu** apakah boleh melatih dengan sinyal simulasi. |

## 5. Sudah dicoba, tidak perlu diulang

- CNN pada sinyal mentah/spektrum, termasuk 80 epoch (±0.956 sendiri, tidak menaikkan ensemble).
- Net tabular gaya TabM, CatBoost, ExtraTrees, regresi logistik, stacking.
- Tuning LightGBM, seleksi fitur, multi-seed.
- Membuang label mencurigakan, *pseudo-labelling*, augmentasi sintetis sederhana.
- Analisis sinyal sehat: tidak ditemukan petunjuk baru untuk memisahkan imbalance ringan.

Detail eksperimen branch ada di `improvements/IMPROVEMENTS.md`.

## 6. Aturan main

- Jangan melabeli test secara manual, dan jangan menebak label test lewat perubahan skor leaderboard.
- Referensi *healthy* di-fit hanya pada data training tiap fold. Tidak ada *early stopping* di validation fold.
- Pengali offset **1.5 dipilih dari leaderboard publik**, bukan dari CV. Sebutkan apa adanya kalau panitia bertanya soal metode.
- Simpan semua kode yang menghasilkan file yang di-upload.

## 7. Jebakan teknis

- Data ada di `factory_doctor_round1/` (tidak masuk git).
- Di Mac, LightGBM/XGBoost + PyTorch bisa *deadlock*. Sudah diatasi dengan `torch.set_num_threads(1)`, jangan dihapus.
- Sambungkan charger dan cegah sleep (`caffeinate -dims`) untuk run panjang.
