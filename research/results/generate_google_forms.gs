/**
 * Generator Google Forms Asli untuk Human Evaluation Paper 1 (ACV-RAG & NusantaraFact-250)
 * Membaca data langsung dari Google Sheet terhubung agar ukuran skrip sangat ringan (<12 KB)
 * dan tidak terkena batas editor Apps Script.
 *
 * Cara pakai singkat:
 *   1. Buka Google Sheet "Human Evaluation Kit — ACV-RAG"
 *   2. Klik menu Ekstensi (Extensions) -> Apps Script
 *   3. Hapus isi Code.gs bawaan, tempel seluruh skrip ini, lalu Ctrl+S (Simpan)
 *   4. Jalankan satu per satu (atau jalankan buatSemuaForm) lewat menu dropdown fungsi + tombol Run
 *   5. Semua link Form (Published URL + Edit URL + Link Response Sheet) otomatis dicatat
 *      ke tab "Links_Google_Forms" di Google Sheet Anda!
 */

const SPREADSHEET_ID = "1DbgpWXGDYIOtVdVO8Fnziar7mkIUWNIwC9433bxcJXw";

function _getSpreadsheet() {
  if (SPREADSHEET_ID && SPREADSHEET_ID.length > 10) {
    return SpreadsheetApp.openById(SPREADSHEET_ID);
  }
  return SpreadsheetApp.getActiveSpreadsheet();
}

function _logFormLink(label, publishedUrl, editUrl, respSheetUrl) {
  const ss = _getSpreadsheet();
  let logSheet = ss.getSheetByName("Links_Google_Forms");
  if (!logSheet) {
    logSheet = ss.insertSheet("Links_Google_Forms");
    logSheet.appendRow(["Nama Form", "Link Isi Rater (Bagikan Ini)", "Link Edit (Admin)", "Link Spreadsheet Jawaban", "Dibuat Pada"]);
    logSheet.getRange("1:1").setFontWeight("bold").setBackground("#16A085").setFontColor("#FFFFFF");
  }
  logSheet.appendRow([label, publishedUrl, editUrl, respSheetUrl, new Date().toISOString()]);
}

function _createLinkedResponseSheet(form, title) {
  const respSS = SpreadsheetApp.create(title + " — Jawaban");
  form.setDestination(FormApp.DestinationType.SPREADSHEET, respSS.getId());
  return respSS.getUrl();
}

/**
 * Membangun 1 Google Form untuk potongan klaim Task A (disarankan 60 klaim per Form
 * agar ringan dibuka di browser rater dan aman di bawah batas eksekusi 6 menit Apps Script).
 */
function _buildTaskABatch(bagianKe, startIdx1Based, endIdx1Based) {
  const ss = _getSpreadsheet();
  const sheet = ss.getSheetByName("Task_A_240_Klaim");
  if (!sheet) throw new Error("Tab Task_A_240_Klaim tidak ditemukan.");

  const data = sheet.getDataRange().getValues(); // baris 0 = header
  const rows = data.slice(1);
  const subset = rows.slice(startIdx1Based - 1, endIdx1Based);

  const title = `Evaluasi ACV-RAG — Task A Bagian ${bagianKe} (Klaim ${startIdx1Based}–${Math.min(endIdx1Based, rows.length)})`;
  const form = FormApp.create(title);
  form.setDescription(
    "PETUNJUK KETAT:\n" +
    "1. Baca Konteks Sumber yang tertera pada masing-masing soal (JANGAN memakai ingatan pribadi/Google).\n" +
    "2. Tentukan apakah KLAIM yang diuji:\n" +
    "   • SUPPORTED: Seluruh fakta inti didukung langsung / parafrase setia konteks.\n" +
    "   • UNSUPPORTED: Ada detail tambahan (jam, harga, lokasi, tokoh, bahan) yang TIDAK ada di konteks.\n" +
    "   • CONTRADICTED: Bertentangan langsung dengan angka/tahun/entitas di konteks.\n" +
    "   • CULTURAL_OVERGEN: Menggeneralisasi budaya/kuliner ke daerah/etnis lain tanpa dukungan konteks.\n" +
    "Panduan lengkap: https://docs.google.com/document/d/10jZC3or-RVQfEstOdIplQKMX6GMtolVZ-GTNaMkLqCg/edit"
  );
  form.setProgressBar(true);

  form.addTextItem()
    .setTitle("Nama / Inisial Penilai (contoh: Rater-1 / Andi)")
    .setRequired(true);

  const choices = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"];
  const PAGE_SIZE = 15;

  subset.forEach((r, i) => {
    if (i > 0 && i % PAGE_SIZE === 0) {
      form.addPageBreakItem().setTitle(`Halaman ${Math.floor(i / PAGE_SIZE) + 1} (Klaim ${startIdx1Based + i}–${Math.min(endIdx1Based, startIdx1Based + i + PAGE_SIZE - 1)})`);
    }
    const itemId = r[0];   // A_001
    const topicId = r[1];  // H_W01
    const genre = r[2];
    const strata = r[3];
    const claim = String(r[4] || "").trim();
    const ctx = String(r[5] || "").slice(0, 3500);

    const q = form.addMultipleChoiceItem();
    q.setTitle(`[${itemId} | ${topicId} | ${genre}] Klaim: "${claim}"`);
    q.setHelpText("KONTEKS SUMBER (Dasar Penilaian):\n\n" + ctx);
    q.setChoiceValues(choices);
    q.setRequired(true);
  });

  const respUrl = _createLinkedResponseSheet(form, title);
  _logFormLink(title, form.getPublishedUrl(), form.getEditUrl(), respUrl);
  Logger.log(title + " => " + form.getPublishedUrl());
}

function buatFormTaskA_Bagian1() { _buildTaskABatch(1, 1, 60); }
function buatFormTaskA_Bagian2() { _buildTaskABatch(2, 61, 120); }
function buatFormTaskA_Bagian3() { _buildTaskABatch(3, 121, 180); }
function buatFormTaskA_Bagian4() { _buildTaskABatch(4, 181, 240); }

/**
 * Membangun Google Form Task B (24 Pasang Artikel Blind A vs B).
 * Tiap pasangan diletakkan pada 1 halaman terpisah agar sangat nyaman dibaca & dinilai.
 */
function _buildTaskBBatch(bagianLabel, startIdx1Based, endIdx1Based) {
  const ss = _getSpreadsheet();
  const sheet = ss.getSheetByName("Task_B_24_Pasang");
  if (!sheet) throw new Error("Tab Task_B_24_Pasang tidak ditemukan.");

  const data = sheet.getDataRange().getValues();
  const rows = data.slice(1);
  const subset = rows.slice(startIdx1Based - 1, endIdx1Based);

  const title = `Evaluasi ACV-RAG — Task B ${bagianLabel} (Pasangan Blind ${startIdx1Based}–${Math.min(endIdx1Based, rows.length)})`;
  const form = FormApp.create(title);
  form.setDescription(
    "PETUNJUK PENILAIAN BLIND (A vs B):\n" +
    "Bandingkan Artikel A dan Artikel B terhadap Konteks Kebenaran yang disediakan (skala 1=Sangat Buruk s.d. 5=Sangat Baik/Siap Terbit):\n" +
    "• Factual Trust (1-5): Konsistensi fakta terhadap konteks sumber.\n" +
    "• Indonesian Fluency (1-5): Kelancaran bahasa Indonesia & gaya editorial wisata.\n" +
    "• Citation Quality (1-5): Ketepatan sitasi [i] & Daftar Referensi.\n" +
    "• Editorial Decision: APPROVE / REVISE / REJECT."
  );
  form.setProgressBar(true);

  form.addTextItem()
    .setTitle("Nama / Inisial Penilai (contoh: Rater-1 / Andi)")
    .setRequired(true);

  subset.forEach((r, i) => {
    const pairNo = startIdx1Based + i;
    const topicId = r[0];
    const genre = r[1];
    const topic = r[2];
    const ctx = String(r[3] || "").slice(0, 9000);
    const artA = String(r[4] || "").slice(0, 5000);
    const artB = String(r[5] || "").slice(0, 5000);

    form.addPageBreakItem().setTitle(`Pasangan ${pairNo}/24 — ${topic} (${topicId} | ${genre})`);

    form.addSectionHeaderItem()
      .setTitle(`[Pasangan ${pairNo}] 1. Konteks Sumber Kebenaran (${topic})`)
      .setHelpText(ctx);

    form.addSectionHeaderItem()
      .setTitle(`[Pasangan ${pairNo}] 2. ARTIKEL A (Blind)`)
      .setHelpText(artA);

    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel A] Factual Trust (1-5)`).setBounds(1, 5).setLabels("Banyak halusinasi", "100% setia konteks").setRequired(true);
    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel A] Indonesian Fluency & Tone (1-5)`).setBounds(1, 5).setLabels("Kaku/terputus", "Alami siap terbit").setRequired(true);
    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel A] Citation Quality (1-5)`).setBounds(1, 5).setLabels("Sitasi kacau", "Sitasi presisi").setRequired(true);
    form.addMultipleChoiceItem().setTitle(`[Pasangan ${pairNo} - Artikel A] Editorial Decision`).setChoiceValues(["APPROVE", "REVISE", "REJECT"]).setRequired(true);

    form.addSectionHeaderItem()
      .setTitle(`[Pasangan ${pairNo}] 3. ARTIKEL B (Blind)`)
      .setHelpText(artB);

    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel B] Factual Trust (1-5)`).setBounds(1, 5).setLabels("Banyak halusinasi", "100% setia konteks").setRequired(true);
    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel B] Indonesian Fluency & Tone (1-5)`).setBounds(1, 5).setLabels("Kaku/terputus", "Alami siap terbit").setRequired(true);
    form.addScaleItem().setTitle(`[Pasangan ${pairNo} - Artikel B] Citation Quality (1-5)`).setBounds(1, 5).setLabels("Sitasi kacau", "Sitasi presisi").setRequired(true);
    form.addMultipleChoiceItem().setTitle(`[Pasangan ${pairNo} - Artikel B] Editorial Decision`).setChoiceValues(["APPROVE", "REVISE", "REJECT"]).setRequired(true);
  });

  const respUrl = _createLinkedResponseSheet(form, title);
  _logFormLink(title, form.getPublishedUrl(), form.getEditUrl(), respUrl);
  Logger.log(title + " => " + form.getPublishedUrl());
}

function buatFormTaskB_Semua24() { _buildTaskBBatch("Lengkap", 1, 24); }
function buatFormTaskB_Bagian1() { _buildTaskBBatch("Bagian 1", 1, 12); }
function buatFormTaskB_Bagian2() { _buildTaskBBatch("Bagian 2", 13, 24); }

/**
 * Opsional: Jalankan fungsi ini untuk membuat langsung seluruh 5 Form (4 Form Task A + 1 Form Task B).
 * Jika terkena timeout 6 menit di akun tertentu, jalankan fungsi per-bagian di atas satu per satu.
 */
function buatSemuaForm() {
  buatFormTaskA_Bagian1();
  buatFormTaskA_Bagian2();
  buatFormTaskA_Bagian3();
  buatFormTaskA_Bagian4();
  buatFormTaskB_Semua24();
}
