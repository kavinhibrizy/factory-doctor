# Factory Doctor: improvement log (3 Des 2026)

Lanjutan dari pipeline v2 di `notebook(2).ipynb` (skor publik **0.9839**).
Skor terbaik saat ini: **0.9851** di leaderboard publik dengan `submissions/submission_v6_s1.5.csv` (peringkat 26).
Sebelumnya v5 (`submissions/submission_v5_full_thresh.csv`) mendapat 0.9848.

**Model terbaru = v6 s1.5** = ensemble v5 (LGB + XGB + MLP, 3 seed, dilatih di 100% data, `full_train.py`) + offset ambang v5 dikali 1.5 (`make_ladder.py`).

Semua angka CV di bawah memakai split yang sama dengan v2 (`StratifiedKFold(5, shuffle=True, random_state=2026)`), jadi bisa dibandingkan langsung dengan OOF v2 (0.97121).

---

## 1. Ringkasan

| Versi | Isi | CV macro-F1 (OOF) | Publik |
|---|---|---|---|
| v2 (teman) | LGB + XGB + MLP, 1 seed, model dilatih di 80% data per fold | 0.97121 | 0.9839 |
| v3 | v2 multi-seed (3×) + offset ambang per kelas | 0.97196 (nested) | belum di-upload |
| **v5** | **Ensemble dilatih ulang di 100% data + offset ambang per kelas** | 0.97196 (nested) | **0.9848** |
| **v6 s1.5** | **Offset v5 dikali 1.5 (lebih berani menebak fault), 20 baris beda dari v5** | 0.97194 (OOF, offset in-sample) | **0.9851** |
| v6 s2.0 | Offset v5 dikali 2.0, 62 baris beda dari v5 | 0.96976 | belum di-upload (kandidat berikutnya) |
| `v6_improved` (`notebooks/factory_doctor_v6_improved.ipynb`) | v5 + hum vs 2X separation (`ls2_hum_sep`, `hum*_excess`), `temp_excess`, `env450_p99_50`, `path_smooth=5.0`, `HGB top-160`, full-train 3× + global offset | 0.97211 (nested) | 0.9848 (turun / tidak naik dari terbaik sebelumnya) |

Catatan: leaderboard publik naik setiap kali prediksi digeser dari healthy ke fault (0.9839 → 0.9848 → 0.9851), padahal CV dengan label bising tidak melihat kenaikan itu. Dugaan kuat: label test yang bersih punya lebih banyak fault "samar" daripada yang dipelajari model dari label train.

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
| Offset terpisah per `sensor_mount` (`bearing_housing` vs `motor_base`) | — | 0.97200 (nested) vs global 0.97211; terlalu banyak parameter (10 vs 5) sehingga tidak mengalahkan offset global. |
| `v6_improved`: pemisahan hum 50/100 Hz vs 2X, `temp_excess`, `env450_p99_50`, `HGB top-160`, `path_smooth=5.0` | `factory_doctor_v6_improved.ipynb` | Nested CV naik tipis `0.97196 → 0.97211` (`600` error), namun di publik turun menjadi **0.9848** (hanya beda 15 baris dari `v5`). |

### 3b. Eksperimen model dan blend (OOF, dibandingkan dengan v5 nested = 0.97196)

Semua angka "nested" memakai offset ambang yang dicari di 4 fold dan dinilai di fold ke-5 (sama dengan `thresh.py`).

| Ide | Script / log | Hasil |
|---|---|---|
| LightGBM class weight seimbang | `exp_models.py`, `eval_blend.py` | Sendiri 0.97084, blend +0.0002 (P=0.88), tidak signifikan |
| LightGBM terpisah per `sensor_mount` | `exp_models.py` | 0.97090 |
| LightGBM dalam (127 leaves) | `exp_models.py` | 0.97050 |
| ExtraTrees / Logistic Regression | `exp_models.py`, `results/exp_models.log` | 0.96850 / 0.96420, merusak blend |
| CatBoost (GPU) | `exp_models.py`, `results/exp_catboost.log` | 0.96885; LGB+CatBoost 0.97061–0.97076; v5+CatBoost turun |
| Stacking logistic regression (3 dan 8 model) | `exp_stack_group.py` | 0.97159 / 0.97123 |
| Offset ambang per `sensor_mount` | `exp_stack_group.py` | 0.97155 < offset global 0.97178 |
| Setel bobot LGB/XGB/MLP (8 kombinasi), rata-rata geometrik | `exp_blend2.py`, `results/blend2.log` | 0.97078–0.97203; terbaik +0.00007 = noise |
| Augmentasi sintetis fisika: sinyal healthy + 1X diperbesar (imbalance), + 2X/3X (misalignment) | `exp_synth.py`, `results/synth_*.log` | AUC healthy vs imbalance naik 0.99136 → 0.99238, tapi F1 turun (0.96952 / 0.96830). Blend nested terbaik 0.97172 |
| "Excess over healthy" nonlinear untuk 30 indikator (LGB regressor di baris healthy, residual cross-fit) | `exp_gexcess.py`, `results/gx30.log` | Sendiri 0.97073. Blend w=0.3 nested 0.97223 (+0.00027), tapi tidak stabil: w=0.25 +0.00016, w=0.4 −0.00009, hanya 3/5 fold naik. Tidak dipakai |

Kesimpulan: ganti/tambah model atau fitur turunan tidak menaikkan CV secara nyata. Semua kenaikan nyata sejauh ini datang dari **data lebih banyak** dan **pergeseran keputusan healthy → fault**.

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

1. **Ladder offset ambang.** s1.5 sudah naik (0.9851). Berikutnya `submissions/submission_v6_s2.0.csv`; kalau naik lagi baru coba s2.5. Kalau turun, s1.5 jadi pilihan final.
2. **Koreksi label train (sedang berjalan).** `full_train_relabel.py 3 0.7 rl07`: baris train berlabel healthy yang menurut ensemble OOF yakin fault (p(healthy) < 0.3, 83 baris: 21 bearing, 55 imbalance, 7 misalignment) diganti labelnya, lalu ensemble dilatih ulang di 100% data. Ini versi terarah dari pergeseran healthy → fault. CV dengan label bising tidak bisa menilainya, jadi hanya bisa dinilai di publik.
3. ~~Offset per kelompok~~ sudah dicoba per `sensor_mount`, kalah dari global (lihat 3b).
4. ~~Augmentasi sintetis~~ sudah dicoba (lihat 3b). Yang belum: memakai model sintetis hanya untuk keputusan healthy vs imbalance di baris yang dua kelas teratasnya healthy/imbalance.
5. ~~**Pemisahan hum vs 2X**~~ sudah diuji di `v6_improved` (`ls2_hum_sep`, `hum50_excess`, `hum100_excess`) — CV hanya +0.00015 dan skor publik jadi **0.9848** (tidak membantu di publik).
6. **Representasi sinyal baru untuk kasus samar.** Peringkat atas publik sekitar 0.992, jadi masih ada sinyal yang belum kita tangkap, terutama imbalance ringan dan bearing ringan di `motor_base` yang terbaca healthy. Fitur buatan tangan tambahan sudah mentok; yang belum dicoba serius adalah model deep di spektrum order resolusi tinggi dengan training lebih lama.
7. **Pilihan final yang aman:** ranking akhir memakai 70% private, **berdasarkan upload dengan skor publik terbaik**. Pilih versi yang didukung CV dan publik sekaligus, jangan yang hanya menang di publik.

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
python make_ladder.py           # -> submission_v6_s*.csv  (s1.5 = model terbaik, publik 0.9851)

# eksperimen (butuh fold_cache.py dan ens_v2.py dulu)
python fold_cache.py                         # matriks fitur per fold -> cache/G_fold*.parquet
python exp_models.py lgb_balanced catboost   # model lain -> cache/oof_x_*.npy
python eval_blend.py lgb_balanced            # uji blend + bootstrap
python exp_blend2.py                         # bobot blend dengan offset nested
python exp_synth.py imb 0.5                  # augmentasi sintetis
python exp_gexcess.py 30                     # excess nonlinear
python full_train_relabel.py 3 0.7 rl07      # model akhir dengan label healthy mencurigakan dikoreksi
```

- `fd_lib.py` berisi kode fitur dan model v2 yang diambil **tanpa diubah** dari `notebook(2).ipynb` (cell 5, 7, 10, 12).
- `fold_cache.py` + `tune.py` adalah harness cepat untuk eksperimen LightGBM.
- `results/cv_pseudo.log` hanya berisi 2 fold karena dihentikan.
