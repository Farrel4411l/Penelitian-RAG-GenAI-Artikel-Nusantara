# Protokol & Rubrik Evaluasi Manusia (*Blind Human Evaluation Protocol*)

Dokumen ini digunakan untuk mengukur kualitas faktual dan jurnalistik artikel secara **buta (*blind review*)** oleh minimal **2–3 penilai ahli** (misalnya editor/redaktur `Travelista.id` atau penilai independen berbahasa Indonesia) guna melengkapi validasi otomatis *LLM-as-a-Judge* pada publikasi SINTA 1.

---

## 1. Desain Pengujian *Blind Review*
1. **Sampel Evaluasi**: Ambil minimal **20–30 topik** yang sama dari hasil eksperimen, lalu pasangkan artikel keluaran **Sistem Baseline (`S1`: Standard RAG)** dan **Sistem Usulan (`S3`: Cross-Model Multi-Agent RAG)** secara acak dengan kode anonim (misalnya `Artikel_A` dan `Artikel_B`) sehingga penilai tidak mengetahui sistem mana yang menghasilkan naskah.
2. **Bahan yang Diberikan ke Penilai**:
   - Topik & Genre target.
   - Dokumen **Konteks Asli** (*Ground-Truth Sources* dari `retrieved_context`).
   - Draf artikel anonim (`Artikel_A`, `Artikel_B`).
3. **Alur Kerja**:
   - Setiap penilai menilai masing-masing artikel secara terpisah tanpa berdiskusi dengan penilai lain (untuk validitas perhitungan *Inter-Rater Reliability*).

---

## 2. Rubrik Penilaian (Skala Likert 1–5 & Biner Faktual)

### Dimensi 1: Kesetiaan Fakta (*Factual Grounding & Hallucination Check*)
* **Skor 5**: 100% klaim angka, tanggal, nama tokoh, dan lokasi dapat dilacak langsung pada Konteks Asli; tidak ada klaim mengarang.
* **Skor 4**: Hampir seluruh fakta sesuai konteks; terdapat 1 parafrase minor atau generalisasi ringan yang tidak mengubah makna fakta.
* **Skor 3**: Sebagian besar sesuai, tetapi ditemukan 1–2 detail spesifik (angka/atribut/klaim kecil) yang tidak tercantum di konteks.
* **Skor 2**: Ditemukan beberapa klaim yang bertentangan atau ditambahkan dari luar konteks (*unsupported fabrication*).
* **Skor 1**: Banyak informasi fiktif/halusinasi berat atau melenceng dari topik dan konteks.

### Dimensi 2: Kelayakan Jurnalistik Bahasa Indonesia (*Fluency & Editorial Style*)
* **Skor 5**: Alur narasi 5–8 paragraf sangat mengalir, bahasa Indonesia baku dan natural layaknya majalah profesional, tanpa pengulangan kalimat atau kebocoran istilah asing tak wajar.
* **Skor 4**: Enak dibaca dan sesuai gaya editorial; terdapat sedikit kekakuan transisi antarparagraf.
* **Skor 3**: Cukup informatif, namun terasa kaku/robotik atau terdapat repetisi antarparagraf.
* **Skor 2**: Banyak kalimat canggung, struktur terpotong, atau mencampur kata/aksara tidak relevan.
* **Skor 1**: Tidak terbaca secara layak untuk publikasi.

### Dimensi 3: Akurasi & Kelengkapan Sitasi (*Citation Grounding*)
* **Skor 5**: Seluruh referensi unik di bagian akhir valid, tercantum di Konteks Asli, tidak terduplikasi, dan substansinya benar-benar disintesis ke dalam isi artikel.
* **Skor 4**: Referensi valid dan unik, namun salah satu sumber hanya terserap secara minimal di isi.
* **Skor 3**: Referensi ada, tetapi masih ada duplikasi URL atau kurang lengkap dibanding sumber yang dikutip.
* **Skor 2**: Mencantumkan URL yang tidak digunakan atau tidak sesuai konteks.
* **Skor 1**: Tidak ada daftar sumber atau mencantumkan tautan fiktif (*hallucinated URL*).

### Dimensi 4: Keputusan Redaksional (*Publishability / Editorial Readiness*)
Penilai wajib memilih salah satu label kategorikal untuk setiap artikel:
* **`APPROVE_DIRECT`**: Siap tayang dengan koreksi minimal ($< 2$ menit).
* **`MINOR_REVISION`**: Layak secara fakta, butuh penyuntingan gaya bahasa ringan.
* **`REJECT_HALLUCINATION_OR_POOR`**: Ditolak karena ada kesalahan fakta/halusinasi atau kualitas tidak memadai.

---

## 3. Pengolahan Statistik Evaluasi Manusia
Data hasil penilaian dua atau lebih evaluator dimasukkan ke CSV (`human_eval_scores.csv`) lalu dihitung menggunakan `src/evaluation/statistical_analysis.py`:
1. **Inter-Rater Reliability (IRR)**:
   - **Cohen's Kappa ($\kappa$)** (untuk 2 rater) atau **Fleiss' Kappa** (untuk $\ge 3$ rater) pada keputusan redaksional & skor biner ada/tidaknya halusinasi; **Weighted Kappa / Krippendorff's $\alpha$** untuk skala ordinal 1–5.
   - Target penerimaan ilmiah standar: $\kappa \ge 0.61$ (*Substantial Agreement*).
2. **Perbandingan `S1` vs `S3`**:
   - Persentase *Approval Rate* & *Zero-Hallucination Rate*.
   - Uji beda rata-rata skor Likert (*Wilcoxon signed-rank test*).
