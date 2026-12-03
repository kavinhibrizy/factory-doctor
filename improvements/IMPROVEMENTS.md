# Factory Doctor: improvement log (3 Des 2026)

Lanjutan dari pipeline v2 di `notebook(2).ipynb` (skor publik **0.9839**).
Hasil akhir hari ini: **0.9848** di leaderboard publik dengan `submissions/submission_v5_full_thresh.csv` (sekitar peringkat 16).

Semua angka CV di bawah memakai split yang sama dengan v2 (`StratifiedKFold(5, shuffle=True, random_state=2026)`), jadi bisa dibandingkan langsung dengan OOF v2 (0.97121).

---

## 1. Ringkasan

| Versi | Isi | CV macro-F1 (OOF) | Publik |
|---|---|---|---|
| v2 (teman) | LGB + XGB + MLP, 1 seed, model dilatih di 80% data per fold | 0.97121 | 0.9839 |
| v3 | v2 multi-seed (3×) + offset ambang per kelas | 0.97196 (nested) | belum di-upload |
| **v5** | **Ensemble dilatih ulang di 100% data + offset ambang per kelas** | 0.97196 (nested) | **0.9848** |
| v6 s1.5 / s2.0 | Offset v5 dikali 1.5 / 2.0 (lebih berani menebak fault) | 0.97194 / 0.96976 | belum di-upload |

**Kenapa CV (0.971) jauh di bawah skor publik (0.984)?** Sekitar 1% label train salah, sedangkan label test bersih. Kira-kira 200 dari 620 error OOF sebenarnya label yang salah, bukan kesalahan model.

---

## 2. Yang berhasil

### 2a. Offset ambang per kelas untuk macro-F1 (`thresh.py`, `make_sub.py`)
- Prediksi = `argmax(log p + w)`, dengan `w` satu offset per kelas yang dicari untuk memaksimalkan macro-F1.
- Diuji jujur dengan **nested CV**: offset dicari di 4 fold OOF, lalu dinilai di fold ke-5.
- Hasil: **+0.00096** pada ensemble, positif di kelima fold.
- Offset final: `bearing_fault +0.65, healthy −0.65, imbalance −0.55, looseness +0.15, misalignment −0.45`. Artinya model jadi lebih berani menebak fault dan lebih hemat menebak `healthy`.
- Petunjuk pendukung: v2 menebak `healthy` untuk **31,4%** mesin test, padahal porsi healthy di train **29,1%**.

### 2b. Melatih ulang di 100% data train (`full_train.py`, `learning_curve.py`)
- Model di tiap fold v2 hanya melihat 16.000 baris (80%).
- Learning curve LightGBM: 8k baris → 0.96953, 12k → 0.97020, 16k → 0.97102. Kurvanya masih naik, jadi 20k kemungkinan memberi sekitar +0.0005.
- `full_train.py` melatih LGB + XGB + MLP (3 seed) di 20.000 baris. Reference "excess over healthy" juga di-fit di semua baris healthy.

**v5 = 2a + 2b.** Bedanya 25 baris dari `submission(2).csv`, semuanya healthy menjadi fault. Hasilnya +0.0009 di publik.

---

## 3. Yang dicoba tapi TIDAK membantu (jangan diulang)

| Ide | Script | Hasil |
|---|---|---|
| Seleksi fitur top-K (100/200/300/450 dari 642) | `run_select.py` | 0.9705–0.9709, tidak naik. Top-100 menyimpan 90% gain dan 3× lebih cepat. |
| Tuning LightGBM (16 konfigurasi) | `run_tune.py`, `results/tune.log` | Semua 0.9701–0.9711. Selisih antar-seed baseline sudah ±0.0003, jadi tidak ada yang lebih baik secara nyata. |
| Ensemble multi-seed 3× | `ens_v2.py` | 0.97101 vs 0.97121. Prediksi test cuma beda 8 baris. |
| Noise-robust: buang/turunkan bobot label mencurigakan (inner-fold) | `cv_noise.py` | 0.9700–0.9709 (baseline 0.97102). Sekitar 320 baris per fold ditandai, lebih banyak dari 1% noise, jadi kasus sulit yang benar ikut terbuang. |
| Pseudo-labelling test (dan val) dengan ambang 0.90/0.95/0.99 | `cv_pseudo.py` | Fold 0: ±0.0000, fold 1: +0.0004. Dihentikan karena netral. |
| CNN multi-branch (spektrum order, envelope order, spektrum Hz, sinyal mentah) | `prep_cnn.py`, `cnn.py` | Fold 0: 0.9605 (LGB 0.9702). Blend malah turun. |
| Hybrid CNN + 642 fitur tabular | `hybrid.py` | Fold 0: 0.9665. Blend dengan LGB cuma 127 → 126 error. |
| Prior matching (geser porsi kelas test = porsi train) | `make_sub_prior.py` | Mengubah 230 baris, OOF dengan offset yang sama turun ke 0.9652. Terlalu berisiko. |
| Detektor ketukan pita sempit (8 pita × 4 harmonik × slip) | `det_comb.py`, `audit_brg_d.py` | AUC 0.67 vs fitur v2 0.675, tidak lebih baik. |

---

## 4. Temuan dari audit error (OOF LGB, 625 error)

| Error | Jumlah | Temuan | Script |
|---|---|---|---|
| imbalance → healthy | 188 | Healthy 1X bervariasi acak dengan sebaran **0.195 log** yang tidak bisa ditebak dari 310 fitur non-1X maupun metadata. Kestabilan dan fase 1X juga tidak membantu (AUC sekitar 0.53 di zona sulit). Imbalance ringan memang tumpang tindih dengan mesin sehat. | `audit_1x*.py`, `audit_phase.py` |
| bearing_fault → healthy | 132 | 91 dari `motor_base` (miss rate 8,2%) dan 41 dari `bearing_housing` (1,6%). Rata-rata envelope spectrum yang disejajarkan ke frekuensi cacat **identik dengan mesin sehat**, jadi tidak ada ketukan periodik. Yang dari `bearing_housing` tidak terpisahkan sama sekali (AUC sekitar 0.45), kemungkinan label salah. | `audit_brg_*.py` |
| healthy → imbalance | 87 | Sisi lain dari tumpang tindih 1X. | |
| misalignment → healthy | 50 | **32%** terjadi saat 2X/1X jatuh di hum 50/100 Hz (porsi normal 15%). Hum 50 Hz bisa ditebak dari hum 100 Hz (korelasi 0.78) tapi sisa error 0.83 log, terlalu kasar. | `audit_misloose.py` |
| looseness (semua) | sekitar 50 | Tersebar merata, tidak ada pola. | `audit_misloose.py` |

Fakta lain tentang data:
- Fase 2X−2·1X, 3X−3·1X, dan 4X−4·1X **acak di semua kelas** (resultant length sekitar 0.03). Generator memberi fase acak per komponen.
- `bearing_fault` rata-rata **+3.9°C lebih panas**, tapi suhu mesin sehat terlalu acak (±6.5°C) dan tidak bisa ditebak dari metadata. Untuk bearing yang terlewat, AUC-nya cuma 0.58.
- Tidak ada kebocoran: ID, digit ID, urutan baris, dan mesin berulang di train/test semuanya bersih.
- Fitur terpenting (gain LGB, lihat `results/feature_importance.csv`): `n_int_snr4`, `b_n_harm_snr_gt3`, `excess_x1a`, `e350_env_peak_snr`, `o1.0_rel`, `o2.0_rel`, `excess_x1_from2`.

---

## 5. Yang masih bisa dicari dan digali

Diurutkan dari yang paling menjanjikan:

1. **Ladder offset ambang (siap upload).** `submissions/submission_v6_s1.5.csv`, lalu `s2.0` hanya kalau s1.5 naik. Leaderboard publik membuktikan arah healthy→fault itu benar. s2.5 dan s3.0 tidak disarankan karena CV turun tajam.
2. **Offset per kelompok, bukan global.** Error terkonsentrasi di `motor_base` (bearing) dan di zona hum (misalignment). Offset terpisah per `sensor_mount` atau per jenis mesin mungkin lebih tepat. Wajib diuji dengan nested CV seperti `thresh.py`, karena parameternya lebih banyak dan risiko overfit lebih besar.
3. **Kalibrasi untuk label test yang bersih.** Model dilatih di label bising, jadi probabilitasnya "terlalu lunak" di zona tumpang tindih. Bisa dicoba: kalibrasi (temperature scaling per kelas), atau melatih dengan label yang dikoreksi oleh ensemble OOF yang sangat yakin (p > 0.99 kelas lain), lalu dinilai di publik.
4. **Augmentasi sintetis** (ide teman, belum dicoba): tambahkan 1X ekstra atau ketukan lemah ke sinyal healthy dari training fold untuk membuat contoh batas. Risikonya, contoh palsu tidak mirip fault asli.
5. **Pemisahan hum vs 2X** saat `|2X − 50|` atau `|2X − 100|` < 1 Hz, misalnya dengan fit least-squares yang memodelkan hum dan 2X sebagai dua sinus terpisah memakai rpm hasil refine. Potensinya sekitar 10 error.
6. **Lebih banyak data untuk model akhir:** tambahkan model lain yang juga dilatih di 100% data (misalnya CatBoost) ke ensemble v5.
7. **Pilihan final yang aman:** ranking akhir memakai 70% private. Pilih versi yang didukung CV dan publik sekaligus, jangan yang hanya menang di publik.

---

## 6. Cara menjalankan

Taruh data lomba (`*.npy`, `*_machines.csv`, `sample_submission.csv`) di `factory_doctor_round1/`, lalu jalankan dari folder `improvements/`:

```bash
pip install numpy scipy pandas scikit-learn lightgbm xgboost torch pyarrow
python build_features.py        # 634 fitur v2 -> cache/ (~2.5 menit)
python cv_lgb.py                # baseline LGB, OOF ~0.9710
python ens_v2.py 3              # ensemble v2 multi-seed (OOF untuk tuning offset), ~60 menit
python full_train.py 3          # ensemble di 100% data, ~12 menit
python make_sub.py              # offset ambang (perlu OOF dari ens_v2)
python make_sub_full.py         # -> submission_v5_full_thresh.csv
python make_ladder.py           # -> submission_v6_s*.csv
```

- `fd_lib.py` berisi kode fitur dan model v2 yang diambil **tanpa diubah** dari `notebook(2).ipynb` (cell 5, 7, 10, 12).
- `fold_cache.py` + `tune.py` adalah harness cepat untuk eksperimen LightGBM.
- `results/cv_pseudo.log` hanya berisi 2 fold karena dihentikan.
