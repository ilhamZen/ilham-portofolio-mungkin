<div align="center">

# NobleCompanion — Offline Dual-Brain AI Engine for Minecraft

> **"Jika pertanyaannya adalah: *'Apakah AI bisa jalan di server tanpa sinyal dan tanpa API berbayar?'*—jawabannya bisa. Saya sudah mengujinya, dan berhasil."**

`Java 25 (Wajib)` • `Paper / Purpur 26.3` • `Embedded ONNX Runtime` • `Custom BPE Tokenizer` • `100% Offline`

<br>

<img src="screenshots/pip_allay.png" alt="Pip AI Companion" width="420"/>

<br>

> ⚠️ **STATUS PROYEK: EXPERIMENTAL & ABANDONED (DITINGGALKAN)**  
> *Proyek ini dibuat murni sebagai eksperimen R&D untuk menguji seberapa jauh model AI lokal dapat berjalan mandiri di dalam arsip plugin Minecraft tanpa internet. Pengembangan sudah dihentikan sepenuhnya dan tidak akan menerima pembaruan fitur atau perbaikan bug lagi.*

</div>

---

## Ringkasan Proyek

Mayoritas plugin AI untuk Minecraft hanyalah perantara (*wrapper*) ringan yang mengirim permintaan ke API berbayar seperti OpenAI atau Gemini. **NobleCompanion** mengambil pendekatan berbeda dengan membundel seluruh jaringan saraf, *tokenizer*, dan *native runtime* langsung di dalam satu arsip `.jar` (`~281 MB`).

Hasilnya adalah **Pip**—entitas pendamping melayang yang mampu membaca konteks lingkungan pemain secara proaktif, mengambil keputusan taktis secara otonom, dan merespons dalam bahasa alami tanpa membebani performa server.

---

## Bukti Uji Coba & Performa Server (*In-Game Showcase*)

| Deteksi Konteks Pemain (*Proactive AI*) | Stabilitas Server (`20.00 TPS` / `3.67 ms MSPT`) |
| :---: | :---: |
| <img src="screenshots/pip_chat.png" alt="Proactive Chat Detection" width="420"/> | <img src="screenshots/pip_ghast_tps.png" alt="Server Benchmark TPS" width="420"/> |
| *Pip mendeteksi pemain berjalan sendirian dan menyapa otomatis tanpa perlu dipancing command.* | *Inferensi berjalan asynchronous (`PipBrainScheduler`) sehingga main server thread tetap terkunci di 20.00 TPS.* |

<div align="center">
  <img src="screenshots/pip_wheat_field.png" alt="Companion Gameplay Integration" width="680"/>
  <br>
  <sub><i>Pengujian lapangan pada mode survival dengan integrasi indikator stamina, kesehatan, dan sistem RPG.</i></sub>
</div>

---

## Arsitektur Sistem (*Dual-Brain Local AI*)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    MINECRAFT SERVER (PAPER / PURPUR 26.3)               │
│                                                                         │
│   [ PlayerContextUpdater ] ──► Y-Level, Cuaca, Bahaya, HP & Stamina     │
│              │                                                          │
│              ▼ (Asynchronous via PipBrainScheduler)                     │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │  OTAK 1: Decision Brain (12.500 Parameter MLP)                  │   │
│   │  Memilih 1 dari 22 aksi otonom (Heal, Retreat, Warn, Support)   │   │
│   └──────────────────────────────┬──────────────────────────────────┘   │
│                                  │ (Trigger Aksi & Konteks)             │
│                                  ▼                                      │
│   ┌─────────────────────────────────────────────────────────────────┐   │
│   │  OTAK 2: Dialogue Talker & Emotion Engine (ONNX Runtime)        │   │
│   │  • Custom BPE Tokenizer (16.000 Vocab)                          │   │
│   │  • 10 Internal Drives & 8 Mood Registers                        │   │
│   │  • 592 Kondisi Kontekstual + 6 Aturan Desain Non-Intrusif       │   │
│   └──────────────────────────────┬──────────────────────────────────┘   │
│                                  │                                      │
│                                  ▼                                      │
│                       [ Output Dialog & Aksi Pip ]                      │
└─────────────────────────────────────────────────────────────────────────┘
```

<div align="center">
  <img src="screenshots/pip_architecture.png" alt="Arsitektur AI Pip (100% Offline)" width="780"/>
  <br>
  <sub><i>Diagram alur arsitektur Dual-Brain AI beserta catatan jujur hasil pengujian lokal.</i></sub>
</div>


### 1. Decision Brain (`12.500` Parameter MLP)
Jaringan saraf ringan (`16 -> 132 -> 68 -> 22`) yang mengevaluasi kondisi pemain dan lingkungan untuk memilih **22 aksi otonom** (`HEAL_URGENT`, `WARN_DROWNING`, `COMBAT_SUPPORT`, `TACTICAL_RETREAT`, `FETCH_ITEM`, dll.).
* **Evaluasi (`n = 72.000` skenario uji):** Akurasi hingga **86,09%** (`88,73%` kesesuaian *teacher model*), **89,22%** kecocokan aksi di lingkungan baru, serta **98,5% – 100%** presisi pada peringatan darurat (`WARN_DROWNING` & `HEAL_URGENT`).

### 2. Dialogue Talker & Design-First Persona
* **Custom Byte-Level BPE Tokenizer (`16.000` Vocab):** Dilatih khusus pada kosakata dunia Minecraft dan ekspresi percakapan kasual untuk efisiensi tokenisasi.
* **Emotion & Drive Engine:** Menggunakan **10 dorongan internal** (*attachment, protectiveness, vigilance, irritation, curiosity*, dll.) yang memetakan respons ke dalam **8 register suasana hati** (*warm, cold, afraid, tired, bright, hollow, sad, proud*).
* **Riset Desain *"Cute, Not Cringe"*:** Terikat pada **6 aturan perilaku** (mengomentari pilihan pemain secara spesifik berdasarkan fakta dunia seperti koordinat/durasi menambang, menyisipkan kehangatan di balik sikap ketus, dan melarang narasi berlebihan/emoji) di atas **592 kondisi kontekstual**.

---

## Known Bugs & Keterbatasan (*Honest Issue Log*)

Karena berstatus eksperimen yang dihentikan (*abandoned*), plugin ini masih memiliki sejumlah bug dan perilaku yang belum sempurna:

* **Sering Diam di Tempat (*Idle State*):** Entitas Pip terkadang hanya diam saja secara fisik; meskipun terlihat diam, sistem sensornya tetap aktif memantau kondisi di sekitar pemain dari jarak berapa pun.
* **Spam & Berisik Saat Panik (*Danger Cooldown Bug*):** Pip mampu mendeteksi ancaman bahaya di sekitar pemain dengan akurat, namun ketika memasuki status panik/darurat, mekanisme *cooldown* sering terlewati sehingga ia membanjiri *chat* (*spam*) dan terdengar berisik.
* **Variasi Kalimat Terbatas (*Repetitive Output*):** Akibat ukuran model yang dipangkas demi mengejar kecepatan tinggi dan penggunaan *synthetic dataset*, struktur kalimat yang dihasilkan masih sering terasa mirip satu sama lain.
* **Glitch pada *Custom Tokenizer*:** Pada kondisi kombinasi input tertentu, proses *decoding* BPE tokenizer terkadang meleset dan memunculkan karakter atau simbol yang tidak jelas di dalam *chat*.

---

## Hardware Benchmark & Alasan Proyek Ditinggalkan

| Metrik Pengujian | Hasil Benchmark | Keterangan |
| :--- | :--- | :--- |
| **Versi Server Uji Terakhir** | **Paper / Purpur 26.3** | Berjalan di lingkungan Minecraft 26.3 |
| **Kebutuhan Runtime** | **Java 25 (Wajib)** | Disesuaikan dengan standar JDK 25 pada Paper/Purpur 26.3 |
| **Perangkat Uji** | NVIDIA Quadro T1000 (4 GB VRAM) | Berjalan bersamaan dengan Server + Client Minecraft |
| **Kecepatan Inferensi** | **~60 tokens/sec** | Respons dialog terasa instan (*real-time*) |
| **Stabilitas Server** | **20.00 TPS (`~3.13 ms MSPT`)** | Jauh di bawah batas lag server (`50.00 ms MSPT`) |
| **Koneksi Internet** | **0 KB/s (100% Offline)** | Seluruh bobot model & ONNX native dibundel di `.jar` |

### Kenapa Proyek Ini Ditinggalkan?
1. **Batas *Latency vs. Intelligence Trade-off*:** Target utama eksperimen ini adalah **cepat dan ringan** (`~60 t/s` di VRAM 4 GB). Namun, model berukuran kecil yang mengejar kecepatan tinggi memiliki kapasitas penalaran terbatas sehingga dialognya masih terasa kaku.
2. **Kompleksitas *Data Curation* & *Debugging*:** Menyempurnakan *tokenizer* kustom, menyeimbangkan *cooldown* emosi, dan mengkurasi ribuan variasi dialog membutuhkan waktu yang tidak sebanding dengan tujuan awal proyek ini yang hanya untuk eksperimen teknis.
3. **Tujuan Eksperimen Sudah Tercapai:** Pertanyaan utama mengenai apakah AI lokal dapat berjalan *offline* di dalam plugin server pada perangkat terbatas sudah terjawab dan terbukti berhasil.

---

## Persyaratan & Cara Menjalankan

* **Runtime:** **Java 25** (wajib — tidak kompatibel dengan Java versi di bawahnya).
* **Server Software:** **Paper 26.3** atau **Purpur 26.3** (versi terakhir yang diuji).

1. Unduh file rilis final **`NobleCompanion.jar` (~281 MB)** pada halaman **[Releases](../../releases)** di repositori ini.
2. Salin file `.jar` tersebut ke dalam folder `plugins/` pada server **Paper / Purpur 26.3** yang berjalan dengan **Java 25**.
3. Jalankan server dan gunakan perintah `/pip` di dalam permainan untuk memanggil pendamping.
