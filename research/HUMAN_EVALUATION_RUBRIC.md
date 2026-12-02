# Protokol & Rubrik Validasi Ulang Manusia v3.0 (*3-Task Human Re-Validation Protocol*)

> **Status Dokumen:** Disinkronkan **v3.0 (2 Desember 2026)** — Menggabungkan protokol evaluasi *Task A & B* dengan mandat **Uji Kevalidasian Ulang & Audit Sub-Genre** dari Dosen Pembimbing.  
> **Prinsip Etika Mutlak:** **0% data manusia boleh diisi atau disimulasikan oleh AI.** Seluruh skor rater wajib berasal dari penilaian independen manusia.

---

## 1. Struktur Tim Penilai & Pencegahan Bias (*Anti-Author Bias*)
* **Penilai Independen (2–3 Rater Kampus, Non-Co-Author):** Mahasiswa tingkat akhir / asisten lab (Informatika / Jurnalistik / Ilmu Komunikasi / Sastra Indonesia) yang bekerja **terpisah (independen)** tanpa berdiskusi satu sama lain selama penilaian.
* **Peran Dosen Pembimbing (*Protocol Validator & Adjudicator*):**
  1. Memvalidasi rubrik & 10 sampel kalibrasi awal (*calibration check*) sebelum rater mulai menilai.
  2. Bertindak sebagai **Adjudicator (*tie-breaker*)** pada item yang terjadi ketidaksepakatan (*disagreement*) antar-rater untuk membentuk **Gold Standard Label**.

---

## 2. Tiga Tugas Validasi Manusia (*3-Task Suite*)

### Task A — Validasi Label 4-Kelas Klaim Atomik (*Gold Test Set* & *Train Audit*)
* **Tujuan:** (1) Membangun **Human-Validated Gold Test Set** (`300–400` klaim dari *Held-Out Test Split* `NusantaraClaim-16K`) agar evaluasi 4 backbone lokal bebas *circular validation*; (2) Mengaudit sampel acak **Train Set** (`~100` klaim) guna mengukur tingkat kebisingan (*label noise rate*) dari pelabelan semi-otomatis.
* **Bahan Rater:** 1 klaim atomik + paragraf bukti korpus asli (tanpa mengetahui model sumber atau label AI).
* **4 Label Wajib (Skema 2 — Konsisten 1-ke-1 dengan Model Lokal):**
  1. **`SUPPORTED` (`0`):** Seluruh unsur fakta dalam klaim (entitas, angka, lokasi, hubungan sebab-akibat) didukung eksplisit atau terimplikasi langsung oleh paragraf bukti.
  2. **`UNSUPPORTED` (`1`):** Klaim memuat tambahan detail/opini/atribut yang **tidak disebutkan** dalam bukti (tidak bertentangan secara langsung, tetapi tidak ada dasarnya di bukti).
  3. **`CONTRADICTED` (`2`):** Klaim **bertentangan langsung** dengan bukti (salah angka/tahun, tertukar nama pulau/lokasi/tokoh, membalik fakta).
  4. **`CULTURAL_OVERGEN` (`3`):** Klaim melakukan **generalisasi budaya/wilayah berlebihan** khas Nusantara (misalnya mengklaim kuliner/tradisi satu daerah atau suku sebagai tradisi seragam seluruh Indonesia/provinsi lain yang tidak disebut bukti).

---

### Task B — Penilaian Artikel *Blind* A vs B (*End-to-End Editorial Quality*)
* **Tujuan:** Mengukur dampak nyata perbaikan bedah **`S3-Surgical-API` / `S3-Surgical-Local`** melawan **`S3-Prose`** secara *blind* (urutan A/B diacak; kunci pemetaan disimpan terpisah secara *offline* di `human_eval_key.json` dan **tidak diunggah ke repo publik**).
* **Sampel:** `24` pasang artikel terstratifikasi + konteks bukti sumber asli.
* **Rubrik Penilaian (Skala Likert 1–5 + Keputusan Redaksional):**
  1. **Kesetiaan Fakta (*Factual Grounding*, 1–5):** `5` = 100% klaim terlacak ke konteks tanpa halusinasi; `3` = 1–2 detail kecil tak berdasar; `1` = halusinasi berat/melenceng.
  2. **Kelancaran Bahasa Indonesia (*Fluency & Style*, 1–5):** `5` = alur mengalir natural khas editorial profesional tanpa pengulangan/kebocoran bahasa asing; `1` = rusak/tidak layak baca.
  3. **Kualitas & Ketepatan Sitasi (*Citation Quality*, 1–5):** `5` = seluruh penanda `[SUMBER i]` & daftar pustaka akurat, unik, tanpa URL fiktif; `1` = sitasi kosong atau tautan palsu.
  4. **Keputusan Redaksional (*Publishability*):** Pilih satu: **`APPROVE`**, **`REVISE`**, atau **`REJECT`**.

---

### Task C (BARU v3.0) — Validasi Kemurnian Sub-Genre (*Genre × Sub-Topic Purity*)
* **Tujuan:** Menjawab langsung masukan Dospem untuk mengecek apakah artikel dalam satu genre (misal *Wisata* atau *Kuliner*) benar-benar dominan mengangkat tema utamanya dibandingkan sub-tema lain (*Sejarah*, *Budaya*), sekaligus mengkalibrasi hasil otomatis `genre_purity_audit.py`.
* **Sampel:** `40–60` artikel/paragraf terstratifikasi (10–15 per genre utama: *Wisata & Destinasi*, *Kuliner Nusantara*, *Sejarah & Misteri Lokal*, *Budaya & Fakta Unik*).
* **Penilaian Rater (Tanpa Melihat Label Genre Asal / *Blind Genre Check*):**
  1. **Tema Dominan (`primary_theme`):** Pilih 1 tema paling dominan dari 4 kategori (`Wisata`, `Kuliner`, `Sejarah`, `Budaya`).
  2. **Sub-Tema Sekunder (`secondary_themes`):** Centang 0 atau lebih tema pendukung yang ikut hadir secara substantif dalam teks (multi-label).
  3. **Skor Kesesuaian Tema (`theme_purity_1to5`):** `5` = hampir seluruh isi fokus pada 1 tema utama; `3` = campuran berimbang lintas 2 tema; `1` = tema utama kalah dominan oleh sub-tema lain.

---

## 3. Target Reliabilitas & Pengolahan Statistik
Data hasil anotasi diolah melalui `src/evaluation/statistical_analysis.py --human-irr --v3`:
1. **Inter-Rater Reliability (IRR):**
   * **Cohen's Kappa ($\kappa$)** (2 rater) / **Fleiss' Kappa** ($\ge 3$ rater) untuk klasifikasi kategorikal Task A (4-kelas), keputusan *Publishability* Task B, dan `primary_theme` Task C.
   * **Weighted Kappa / Krippendorff's $\alpha$** untuk skor Likert 1–5 (Task B & Task C) dan **Jaccard / Krippendorff's $\alpha$** untuk *multi-label* `secondary_themes`.
   * **Ambang Penerimaan Ilmiah:** $\kappa \ge 0{,}61$ (*Substantial*, target riset **$\kappa \ge 0{,}70$**).
2. **Validasi Model & Sistem:**
   * Menghitung *Macro-F1*, *Per-Class Recall*, dan uji **McNemar** dari 4 backbone lokal + *Zero-Shot LLM* terhadap **Human Gold Standard Task A**.
   * Menghitung *Wilcoxon signed-rank test* pada skor Likert Task B (*blind preference*).
   * Menghitung korelasi/kesepakatan *automated `genre_purity_audit.py`* vs **Human Gold Task C**.
