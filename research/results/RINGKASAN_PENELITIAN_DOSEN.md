# Ringkasan Eksekutif & Pembaruan Arah Penelitian (`v3.0`)
**Topik:** *Trainable ACV-RAG*: Dataset Latih `NusantaraClaim-16K`, *Fine-Tuning* Verifier Lokal Bahasa Indonesia, Audit Kemurnian Sub-Genre, dan Perbaikan Artikel Berbasis Klaim Atomik  
**Ditujukan Kepada:** Bapak/Ibu Dosen Pembimbing  
**Branch Riset:** `research` (*terisolasi 100% dari sistem produksi magang pada `main`*)  
**Status Saat Ini:** **Seluruh eksperimen perubahan arah v3.0 telah selesai dieksekusi (`0%` data manusia difabrikasi; siap masuk tahap validasi rater manusia 3-Task).**

---

## Ringkasan Perubahan Arah Penelitian (Menindaklanjuti Masukan Dosen)

Menindaklanjuti arahan Bapak/Ibu Dosen bahwa memposisikan `NusantaraFact-250` semata sebagai *benchmark baru* berisiko diragukan tingkat adopsinya di komunitas, arah dan kontribusi utama penelitian ini telah **digeser secara fundamental** menjadi **penelitian dataset latih dan pelatihan model nyata (*Trainable ACV-RAG*)**:

| Aspek | Posisi Sebelumnya (`v2.0`) | Posisi Baru Sekarang (`v3.0` — Selesai Dieksekusi) |
| :--- | :--- | :--- |
| **Kontribusi Utama** | Benchmark `NusantaraFact-250` + verifikasi ACV-RAG via LLM API | **Dataset Latih 4-Kelas `NusantaraClaim-16K`** (`16.000` pasangan klaim–bukti) + **4 Model Verifier Lokal Terlatih** + **Integrasi ke `Trainable ACV-RAG` (`$0` Checker API)** |
| **Peran `NusantaraFact-250`** | Produk benchmark akhir | **Korpus sumber terbekukan & protokol evaluasi terstratifikasi** untuk menghasilkan dan menguji dataset latih secara *topic-disjoint* |
| **Pembuktian Dampak** | Hanya *prompting* antar LLM API eksternal | *Fine-tuning* nyata 4 backbone encoder lokal pada **GPU RTX 4070**, evaluasi *held-out test*, uji eksternal **`IndoNLI`**, serta substitusi LLM API Checker dengan model lokal (`0,9444` Faithfulness) |
| **Uji Kevalidasian Ulang** | Fokus di Task A & B berbasis API | **Validasi 3 Lapis:** (1) Audit Kemurnian Sub-Genre otomatis + Task C manusia; (2) Kalibrasi & verifikasi ulang statistik serta referensi ilmiah; (3) Paket 3-Task Human Eval siap rater kampus |

---

## 1. Audit Kemurnian Sub-Genre (*Genre × Sub-Topic Purity*, `$0` API)

Menjawab pertanyaan kritis Dosen mengenai apakah artikel di setiap genre benar-benar mengangkat tema utamanya dibandingkan sub-tema campuran (*misalnya nuansa sejarah atau budaya di dalam artikel wisata/kuliner*), dilakukan audit berbasis *Leave-One-Topic-Out* (`paraphrase-multilingual-MiniLM-L12-v2`) terhadap seluruh **`228` artikel substantif / `1.211` paragraf** (*`2` artikel refusal dilewati*):

| Genre Asal | Jumlah Artikel / Paragraf | Kecocokan Tema Primer | Kemurnian Paragraf | Artikel Tercampur Sub-Tema | Komposisi Sub-Tema Terbesar Lainnya |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Wisata** | `58` / `308` | `94,83%` | `83,48%` | `51,72%` | *Sejarah `11,04%`*, *Budaya `3,90%`*, *Kuliner `1,95%`* |
| **Kuliner** | `56` / `301` | **`100,00%`** | `88,08%` | `39,29%` | *Budaya `7,31%`*, *Sejarah `3,99%`*, *Wisata `0,66%`* |
| **Sejarah** | `57` / `303` | `98,25%` | **`90,33%`** | `26,32%` | *Wisata `6,93%`*, *Budaya `1,98%`*, *Kuliner `0,33%`* |
| **Budaya** | `57` / `299` | `89,47%` | `79,69%` | **`56,14%`** | *Sejarah `16,39%`*, *Wisata `3,01%`*, *Kuliner `1,00%`* |
| **Total / Rata-rata** | **`228` / `1.211`** | **`95,61%`** | **`85,37%`** | **`43,42%`** | *Entropi ternormalisasi rata-rata: `0,2105`* |

* **Justifikasi Ilmiah untuk Dosen:** Meskipun tema utama **`95,61%`** tepat, **`43,42%` artikel memiliki tumpang-tindih sub-tema sekunder** (*terutama Budaya dan Wisata yang banyak memuat fakta Sejarah*). Temuan ini memberi landasan empiris kuat mengapa pengecekan halusinasi tidak cukup dilakukan pada level dokumen/artikel utuh, melainkan wajib diturunkan ke level **klaim atomik**. Sampel validasi manusia untuk audit ini telah disiapkan pada **`Task C` (`48` sampel)**.

---

## 2. Konstruksi Dataset Latih `NusantaraClaim-16K` (`4-Kelas`, *Topic-Disjoint*)

Dari seluruh keluaran klaim atomik pada korpus sumber terbekukan (`frozen_corpus_250.jsonl`, `5.403` chunks Wikipedia ID), diperoleh **`40.302` klaim unik bersih** (`20` konflik label dibuang), kemudian dilakukan deduplikasi semantik (`cosine < 0,88`) sehingga tersisa `27.282` klaim unik, ditambah generasi *hard negatives* (perbaikan penuh `914/914` baris kosong Batch melalui `gpt-6-luna` Sync mode `reasoning_effort=none`, estimasi `~$0,30`).

| Split Dataset | Jumlah Baris | Jumlah Topik Unik | `SUPPORTED` | `UNSUPPORTED` | `CONTRADICTED` | `CULTURAL_OVERGEN` | Kebocoran Topik Antar-Split |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | **`12.000`** | `166` | `6.000` | `4.159` | `1.207` | `634` | `0` |
| **`val`** | **`2.000`** | `28` | `1.000` | `674` | `219` | `107` | `0` |
| **`test` (*Held-Out*)** | **`2.000`** | `36` | `1.000` | `546` | `303` | `151` | **`0`** (`topic_leakage = 0`) |
| **Total** | **`16.000`** | **`230` (*in-domain*)** | **`8.000`** | **`5.379`** | **`1.729`** | **`892`** | **100% *Topic-Disjoint*** |

*(Sumber asal di `train`: `10.472` klaim alami dari generasi LLM + `560` hard-negative kontradiksi + `560` hard-negative generalisasi budaya Nusantara + `408` hard-negative tak berdasar.)*

---

## 3. Hasil Pelatihan 4 Model Verifier Lokal (RTX 4070) & Uji Eksternal `IndoNLI`

Keempat arsitektur *encoder* dilatih secara lokal (`bf16` + *Temperature Scaling* untuk kalibrasi probabilitas) dan diuji secara ketat pada **`test` *held-out* (`N=2.000`)**, **dataset eksternal resmi CSUI `IndoNLI` (`test_lay 2.201` & `test_expert 2.984`)**, dan **Suite Injeksi Halusinasi 5-Kelas (`N=200` + *Footer URL Guard*)**:

| Model Verifier | `4-Class Acc` | `4-Class Macro-F1` (`95% CI`) | `Binary Macro-F1` | `3-Class NLI F1` | `ECE` (*Calib.*) | Latensi (`ms/klaim`) | `IndoNLI` Lay / Expert F1 | Stress `N=200` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline Zero-Shot* `mDeBERTa-v3-xnli` | — | — | `0,7217` | `0,5826` | — | `15,09 ms` | **`0,8094` / `0,7752`** | — |
| `indobert-base-p1` (~124M) | `0,7880` | `0,7732` `[0,753–0,792]` | `0,8310` | `0,7694` | `0,0402` | **`3,42 ms`** | `0,3576` / `0,3767` | `0,8788` |
| `xlm-roberta-base` (~278M) | `0,7965` | `0,7794` `[0,759–0,798]` | `0,8360` | `0,7797` | `0,0471` | `3,75 ms` | `0,3414` / `0,3510` | `0,8400` |
| `indobert-large-p1` (~335M) | `0,8005` | `0,7809` `[0,761–0,800]` | `0,8348` | `0,7793` | `0,0455` | `9,64 ms` | `0,3296` / `0,3865` | `0,8673` |
| **`mdeberta-v3-base` (~278M)** | **`0,8230`** | **`0,8070`** `[0,789–0,825]` | **`0,8635`** | **`0,8036`** | `0,0474` | `14,81 ms` | `0,4617` / `0,4417` | **`0,8934`** |

* **Signifikansi McNemar vs *Zero-Shot*:** Seluruh 4 model terlatih unggul sangat signifikan ($p = 0,0$); **`mdeberta-v3-base`** memperbaiki **`398`** prediksi keliru *zero-shot* (vs `115`), meraih F1 **`0,9408`** pada kelas khas **`CULTURAL_OVERGEN`**, serta mencetak **`F1 = 0,8934`** pada uji injeksi `N=200` (`100%` *cultural_overgeneralization* & *citation_tamper*, `88%` *unsupported*, `64%` *contradicted*).
* **Kejujuran Ilmiah Uji Eksternal `IndoNLI`:** Model yang dilatih murni pada klaim RAG multi-paragraf (`NusantaraClaim-16K`) melonjak **`+22,10 pp`** pada tugas *RAG verification* (`0,8036` vs `0,5826`), namun mengalami penurunan saat diuji di kalimat tunggal `IndoNLI` (`0,4617` vs `0,8094`). Temuan ini selaras secara ilmiah dengan paper **MiniCheck (EMNLP 2024)** tentang perbedaan distribusi antara NLI kalimat pendek dan verifikasi klaim RAG jangka panjang.

---

## 4. Integrasi ke `Trainable ACV-RAG` (`S3-Surgical-Local`, `$0` API Checker)

Model lokal terbaik (**`mdeberta-v3-base`**) dipasang menggantikan *Checker API LLM* (`gpt-oss-120b`) pada arsitektur `ACV-RAG`, lalu diuji menyeluruh (*end-to-end*) pada seluruh **`36` topik *held-out test*** dengan triangulasi dua hakim independen (`gpt-6-luna` Sync + `mDeBERTa-v3-xnli` Non-LLM Judge):

| Arm Sistem (`N=36` Topik *Held-Out*) | Faithfulness (`gpt-6-luna`) | Local NLI Judge (`mDeBERTa`) | Answer Relevance | CAR (CF) | Token Verifikasi (`Decomp+Checker`) | `p` vs `S3-Surgical-Local` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Dense MiniLM | `0,7662` (`0,7370` non-ref) | `0,4167` | `0,7381` | `100%` | `0` | $p = 0,000024$ ($\Delta +17,82\text{ pp}$) |
| `B2` Hybrid+Rerank | `0,7640` | `0,3222` | `0,8644` | `75%` | `0` | $p < 10^{-6}$ ($\Delta +18,04\text{ pp}$) |
| `S3-Prose` Full Rewrite | `0,7845` | `0,3833` | **`0,8692`** | `75%` | `4.090,3` *(Prose API)* | $p = 7,5 \times 10^{-7}$ ($\Delta +15,98\text{ pp}$) |
| `S3-Surgical` (API `gpt-oss-120b`) | `0,8567` | `0,4944` | `0,8131` | `25%` | `9.974,4` *(Decomp+Checker API)* | $p = 0,000284$ ($\Delta +8,77\text{ pp}$) |
| **`S3-Surgical-Local` (`mDeBERTa $0`)** | **`0,9444`** (`v1 0,8984`) | **`0,6065`** | `0,7775` | `50%` | **`6.826,1` (`$0` Checker API, `-31,6%`)** | **PROPOSED LOCAL** |

* **Trade-Off yang Dilaporkan Secara Jujur:** Karena verifier lokal hasil *fine-tuning* bersikap lebih ketat dalam menyaring klaim tanpa bukti, `S3-Surgical-Local` mencetak *faithfulness* tertinggi secara mutlak pada KEDUA hakim (`0,9444` & `0,6065`) dan menghapus **100% panggilan API Checker (`-31,6%` token verifikasi)**, dengan konsekuensi lebih banyak paragraf yang dibedah ulang (*preservasi paragraf `0,3259`* vs `0,9380` API, *regression rate `0,2073`*).

### Pondasi Empiris Pendukung (`Fase 1–4`, `>1.600` Run & Audit Produksi `N=60`)
1. **Audit Sistem Produksi ($N=60$) & Kegagalan Rewriting Holistik:** Di produksi awal, **`50,0%`** artikel butuh $\ge 2$ revisi (rata-rata `27.442` token, puncak `100.356` token) dan **`10,0%` (`6/60`)** gagal *fact-check* namun tetap lolos gate skor `92–95` (*Gate Bypass*). Di ablasi, menulis ulang esai utuh memicu **`32,5%` regresi (`B3 Self-RAG`)** dan **`31,1%` regresi (`S3-Prose`)**, sedangkan `ACV` berbasis API dengan *Diff Guard* menekan regresi hingga **`0,93%`** (`93,87%` paragraf terkunci) dan *Footer URL Guard* (`$0`) menaikkan deteksi *citation tamper* dari **`50%` $\rightarrow$ `100%` (`18/18`)**.
2. **Retrieval Hybrid RRF + CrossEncoder (`N=40`, `$0`):** `Precision@10` melonjak **`0,5025` $\rightarrow$ `0,9100` (`+40,75 pp`)**, `NDCG@10` **`0,5960` $\rightarrow$ `0,9286`**, menekan *false refusal in-domain* dari **`24,78%` (`57/230`)** ke **`0,43%–0,87%`**.
3. **Skala Penuh & Triangulasi 3-Judge:** Tier 1 (`N=250 \times 4 = 1.000` run, Friedman $\chi^2=88,18, p < 10^{-16}$), 7-Arm (`N=80 \times 7 = 560` run, $\chi^2=226,91, p < 10^{-16}$, `ACV` `0,8782` vs `Self-RAG B3` `0,8122`), Matriks Cross-Model `3×3` (`N=360` run — membuktikan *self-preference leniency bias* saat Writer & Checker memakai model sama), tervalidasi lintas `gpt-6-luna`, *frontier* `gpt-6.2-sol` (`r = 0,7188`), dan NLI `mDeBERTa` (`r = 0,5568`).

| Audit Kemurnian Sub-Genre ($N=228$) | Perbandingan 4 Backbone & `IndoNLI` | End-to-End `S3-Surgical-Local` ($N=36$) |
| :---: | :---: | :---: |
| ![Sub-Genre Purity](figures/fig9_genre_subtopic_purity_heatmap.png) | ![4 Backbone & IndoNLI](figures/fig10_4backbone_and_indonli_comparison.png) | ![Trainable ACV Local](figures/fig11_trainable_acv_comparison.png) |

*(Tersedia total **11 grafik publikasi 300 DPI** (`fig1`–`fig11`) pada folder `research/results/figures/` dan eksplorer visual offline di `research/ui/index.html`.)*

---

## 5. Kevalidan Referensi Ilmiah & Tiga Keputusan yang Dimohonkan dari Dosen

* **Audit Kevalidan Referensi:** Telah diverifikasi **10 referensi utama *peer-reviewed* top-tier** (*`IndoNLI` EMNLP 2021, `FActScore` EMNLP 2023, `RAGAS` EACL 2024, `Self-RAG` ICLR 2024, `RAGTruth` ACL 2024, `MiniCheck` EMNLP 2024, `VeriScore` Findings of EMNLP 2024, `SAFE` NeurIPS 2024, `Self-Preference Bias` NeurIPS 2024, `MARCH` ACL 2026*), sementara 3 preprint/workshop (`MAST`, `Wataoka et al.`, `CRAG`) dibatasi sebagai pendukung sekunder.
* **Status Evaluasi Manusia (`0%` Fabrikasi):** Paket 3 tugas siap edar di `research/results/`:
  1. **`Task A` (`human_eval_taskA_gold_test.csv`, `420` klaim):** Validasi label 4-kelas pada *held-out test* (`320`) + audit *label noise* data `train` (`100`).
  2. **`Task B` (`human_eval_blind_sheet.csv`, `24` pasang):** Penilaian artikel *blind* (*grounding*, kelancaran bahasa, sitasi, keputusan redaksional).
  3. **`Task C` (`human_eval_taskC_subgenre.csv`, `48` sampel):** Validasi manusia untuk mengkalibrasi audit kemurnian sub-genre.

### Hal yang Dimohonkan Persetujuannya kepada Bapak/Ibu Dosen:
1. **Validasi Paket 3-Task Human Eval:** Mohon peninjauan sampel rubrik ([`HUMAN_EVALUATION_RUBRIC.md`](../HUMAN_EVALUATION_RUBRIC.md)) dan arahan distribusi ke **2–3 penilai independen** (*non-co-author*) serta kesediaan Bapak/Ibu Dosen sebagai *Adjudicator*, agar uji kesepakatan **Cohen's $\kappa$ / Fleiss' $\kappa$** (`statistical_analysis.py --human-irr --v3`) dapat segera dihitung.
2. **Arahan Fokus Judul & Target Publikasi Jurnal/Konferensi:** Dengan kerangka final **Dataset `NusantaraClaim-16K` + Komparasi 4 Backbone Lokal + `Trainable ACV-RAG` + Audit Sub-Genre**, mohon arahan target publikasi yang paling sesuai (*SINTA 1 / Scopus Q1 seperti IEEE Access, Information Processing & Management, atau ACL/EMNLP Findings*).
