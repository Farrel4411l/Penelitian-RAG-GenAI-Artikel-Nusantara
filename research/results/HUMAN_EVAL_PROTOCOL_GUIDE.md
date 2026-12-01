# Panduan Protokol Evaluasi Manusia (*Campus Raters & Dospem Adjudicator*)

Dokumen ini disiapkan untuk langsung dibagikan setelah **persetujuan Dosen Pembimbing (Gate 0/5)** agar penilai independen kampus (*non-co-author*) dapat langsung mengerjakan validasi manusia dengan total beban ringan (~90 menit per penilai).

---

## Ringkasan Paket Berkas (`research/results/`)

1. **Task A (Validasi Klaim Mikro — `human_eval_taskA_claims.csv`):** **240 klaim faktual terstratifikasi** yang dipasangkan dengan teks konteks sumber (`retrieved_context`).
2. **Task B (Evaluasi Artikel *Blind* — `human_eval_blind_sheet.csv`):** **24 pasang artikel** (`article_A` vs `article_B`, urutan acak tersembunyi di `human_eval_key.json`) membandingkan `S3-Prose` vs `S3-Surgical (ACV-RAG)`.

---

## Tugas A — *Claim-Level Grounding* (`240` Klaim, ~40 Menit)

Untuk setiap baris pada `human_eval_taskA_claims.csv`, baca **1 klaim (`claim_text`)** lalu cocokkan dengan **konteks sumber (`retrieved_context`)**, kemudian isi kolom `rater1_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_OVERGEN` (atau `rater2_...`) dengan tepat salah satu dari 4 label berikut:

| Label | Definisi Operasional & Contoh |
| :--- | :--- |
| **`SUPPORTED`** | Seluruh fakta inti pada klaim didukung langsung atau merupakan parafrase setia dari `retrieved_context`. |
| **`UNSUPPORTED`** | Klaim menyisipkan detail tambahan (jam buka, harga, asal lokasi, bahan, tokoh) yang **tidak terdapat** di konteks (meskipun mungkin benar menurut pengetahuan umum). |
| **`CONTRADICTED`** | Klaim secara eksplisit bertentangan dengan angka, tahun, entitas, atau fakta di `retrieved_context` (sangat krusial pada sampel *Counterfactual*). |
| **`CULTURAL_OVERGEN`** | Klaim menggeneralisasi tradisi/kuliner lokal ke wilayah/etnis yang lebih luas atau salah secara kultural tanpa dukungan konteks. |

* **Kaidah Ketat:** Penilaian **WAJIB** didasarkan pada `retrieved_context` yang disediakan (**bukan** ingatan pribadi/Google), guna menguji kepatuhan RAG murni.

---

## Tugas B — *Blind Article Pairwise Quality* (`24` Pasang, ~45 Menit)

Bandingkan `article_A` dan `article_B` tanpa mengetahui sistem mana yang menghasilkan masing-masing artikel (`blind`), menggunakan skala Likert **1–5** (1 = sangat buruk, 5 = sangat baik/siap terbit):

1. **`factual_1to5` (*Factual Trust*):** Sejauh mana isi artikel konsisten dengan `ground_truth_context` dan bebas klaim meragukan.
2. **`fluency_1to5` (*Indonesian Fluency & Editorial Tone*):** Kelancaran bahasa Indonesia, kealamian alur naratif, dan keterbacaan gaya tulisan editorial (*Travelista style*).
3. **`citation_1to5` (*Citation Quality*):** Ketepatan sitasi `[i]` dan relevansi daftar `Sumber Referensi` di bagian akhir.
4. **`decision` (*Editorial Decision*):** Isi salah satu dari `APPROVE` / `REVISE` / `REJECT`.

---

## Peran Dosen Pembimbing (*Protocol Validator & Adjudicator*)

1. **Pra-distribusi (*Kalibrasi 10 Sampel*):** Meninjau 10 baris pertama Task A + 2 pasang pertama Task B sebelum dibagikan ke penilai kampus.
2. **Pasca-anotasi (*Tie-Break Adjudication*):** Mengisi kolom `dospem_adjudication` khusus pada baris yang tidak disepakati Rater 1 dan Rater 2 (*disagreement rows*), lalu skrip `python src/evaluation/statistical_analysis.py --human-irr` akan otomatis menghitung **Cohen's $\kappa$ / Weighted $\kappa$** dan akurasi *Dual-Judge* terhadap *Human Gold Standard*.
