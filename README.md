<div align="center">

# NobleCompanion — Offline Dual-Brain AI Engine for Minecraft

> **"Jika pertanyaannya adalah: *'Apakah AI bisa jalan di server tanpa sinyal dan tanpa API berbayar?'*—jawabannya bisa. Saya sudah mengujinya, dan berhasil."**

`Java 25 (Wajib)` • `Paper / Purpur 26.3` • `Embedded ONNX Runtime` • `AES-256-GCM Encrypted Models` • `100% Offline`

<br>

<img src="screenshots/pip_allay.png" alt="Pip AI Companion" width="420"/>

<br>

> ⚠️ **STATUS PROYEK: EXPERIMENTAL & ABANDONED (DITINGGALKAN)**  
> *Proyek ini dibuat murni sebagai eksperimen R&D untuk menguji seberapa jauh model AI lokal dapat berjalan mandiri di dalam arsip plugin Minecraft tanpa internet. Pengembangan sudah dihentikan sepenuhnya dan tidak akan menerima pembaruan fitur atau perbaikan bug lagi.*

</div>

---

## Ringkasan Proyek

Mayoritas plugin AI untuk Minecraft hanyalah perantara (*wrapper*) ringan yang mengirim permintaan ke API berbayar seperti OpenAI atau Gemini. **NobleCompanion** mengambil pendekatan berbeda dengan merancang dan membundel dua jaringan saraf ultra-ringan terenkripsi (`AES-256-GCM`) langsung di dalam satu arsip `.jar` (`~281 MB` termasuk *multi-platform ONNX native runtime*).

Hasilnya adalah **Pip**—entitas pendamping melayang yang mampu membaca telemetri dunia secara proaktif (`1 tick/detik`), mengambil keputusan taktis otonom, dan merespons dalam bahasa alami di bawah milidetik tanpa koneksi internet maupun API pihak ketiga.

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

<div align="center">
  <img src="screenshots/pip_architecture.png" alt="Arsitektur AI Pip (100% Offline)" width="780"/>
  <br>
  <sub><i>Sketsa alur arsitektur sistem beserta catatan jujur hasil pengujian lokal.</i></sub>
</div>

### 1. World Model / Behavioural Policy (`12.390` Parameter MLP — INT8 ONNX)
Bukan model teks biasa, melainkan kebijakan kontrol (*behavioural policy*) yang dilatih lewat simulasi server tingkat-*tick* (`pip_world_sim.py`):
* **Input & Output:** Menerima **66–70 fitur** (30+ telemetri dunia nyata seperti HP, oksigen menyelam, stamina, tingkat wabah/*plague*, cahaya, Y-level, ancaman mob, hingga *relationship drift*, ditambah memori histori aksi) untuk memilih **18 aksi otonom** (*Heal, Cure Plague, Combat Support, Tactical Retreat, Warn Drowning*, dll.).
* **Keamanan & *Safety Floor*:** Dilengkapi *legality mask* di dalam graf ONNX (aksi ilegal ditekan ke `-1e9` sebelum *softmax*) serta aturan deterministik untuk kondisi darurat nyawa (HP < 20%, oksigen < 15%, jatuh dengan HP < 45%).
* **Steering Flight Controller (`PipFlightController`):** Menggerakkan entitas dengan kontrol kecepatan & batas belok melengkung (*arc turns*) berdasarkan **9 intensi gerak** (`FOLLOW`, `ORBIT`, `WANDER`, `HOLD`, `ALERT`, `PROTECT`, `RETREAT`, `PLAY`, `DEJECTED`).

### 2. Structured Speech Policy & Emotion Engine (`59.011` Parameter — FP32 ONNX)
* **32 Independent Output Heads:** Menerima **10 dorongan internal** (*attachment, protectiveness, vigilance, irritation, attention hunger, confidence, curiosity, fatigue, patience, sanity*) untuk memprediksi komposisi kalimat secara dinamis: `1 head` pemilihan kerangka kalimat (*144 grammar-safe frames*), `17 head` pengisian kata (*slot banks*), serta `16 head` pembuka & penutup kalimat (*openers/tails*) di atas **8 register suasana hati** (*warm, cold, afraid, tired, bright, hollow, sad, proud*).
* **Riset Desain *"Cute, Not Cringe"*:** Terikat pada **6 aturan perilaku** (mengomentari pilihan pemain secara spesifik berdasarkan fakta koordinat/durasi menambang, menyisipkan kehangatan di balik sikap ketus, dan melarang narasi berlebihan/emoji) di atas **592 kondisi kontekstual**.
* **Generatif & Teruji:** Evaluasi pada 400 kombinasi *drive* yang belum pernah dilihat menghasilkan **93,25% (`373/400`) variasi kalimat unik** dan **0 kalimat identik** lintas 6 suasana hati.
* **Enkripsi In-Memory (`AES-256-GCM`):** Kedua bobot model dibundel dan dienkripsi menggunakan `AES-256-GCM` + `PBKDF2-HMAC-SHA256` (200.000 iterasi) dan didekripsi langsung di RAM saat runtime.

---

## Known Bugs & Keterbatasan (*Honest Issue Log*)

Karena berstatus eksperimen yang dihentikan (*abandoned*), plugin ini masih memiliki sejumlah bug dan perilaku yang belum sempurna:

* **Sering Diam di Tempat (*Idle State*):** Entitas Pip terkadang hanya diam saja secara fisik; meskipun terlihat diam, sistem sensornya (`WorldSensor`) tetap aktif memantau kondisi di sekitar pemain dari jarak berapa pun.
* **Spam & Berisik Saat Panik (*Danger Cooldown Bug*):** Pip mampu mendeteksi ancaman bahaya di sekitar pemain dengan akurat, namun ketika memasuki status panik/darurat, mekanisme *cooldown* sering terlewati sehingga ia membanjiri *chat* (*spam*) dan terdengar berisik.
* **Variasi Kalimat Terbatas (*Repetitive Output*):** Akibat batasan kerangka *corpus* sintetis dan ukuran model yang sangat kecil demi mengejar kecepatan di bawah 1 milidetik, struktur kalimat yang muncul masih sering terasa mirip satu sama lain.
* **Glitch pada *Decoding* / *Tokenizer*:** Pada kondisi kombinasi input tertentu, proses *decoding* terkadang meleset dan memunculkan karakter atau simbol yang tidak jelas di dalam *chat*.

---

## Hardware Benchmark & Alasan Proyek Ditinggalkan

| Metrik Pengujian | Target Awal | Hasil Aktual | Keterangan |
| :--- | :--- | :--- | :--- |
| **Versi Server Uji Terakhir** | Paper / Purpur | **Paper / Purpur 26.3** | Berjalan di lingkungan Minecraft 26.3 |
| **Kebutuhan Runtime** | Java 25 | **Java 25 (Wajib)** | Disesuaikan dengan standar JDK 25 |
| **Total Parameter AI** | < 600K | **71.401 Parameter** | 12.390 (World Policy) + 59.011 (Speech Policy) |
| **Ukuran Model Terenkripsi** | Muat di `.jar` | **~50 KB + 272 KB** | Total `.jar` ~281 MB karena bundel *ONNX native* lintas OS |
| **Latensi & Kecepatan** | < 5 ms / Real-time | **< 1 ms (~60 t/s)** | Diuji pada GPU **NVIDIA Quadro T1000 (4 GB VRAM)** |
| **Stabilitas Server** | 20.00 TPS | **20.00 TPS (`~3.13 ms MSPT`)** | Tergantung spesifikasi server masing-masing |
| **Koneksi Internet** | 0 KB/s | **100% Offline** | Tanpa internet & tanpa API berbayar |

### Kenapa Proyek Ini Ditinggalkan?
1. **Batas *Quality vs. Speed Trade-off*:** Target utama eksperimen ini adalah **cepat, ringan, dan bebas lag** di perangkat terbatas (VRAM 4 GB). Namun, model *structured speech policy* berukuran 59K parameter tidak mampu menghasilkan variasi percakapan sekaya model bahasa besar (*LLM*).
2. **Kompleksitas *Debugging* & Kurasi:** Menyeimbangkan *cooldown* kepanikan, menyempurnakan kontrol gerak melayang, dan memperluas ribuan kerangka kalimat membutuhkan waktu yang tidak sebanding dengan tujuan awal proyek ini yang hanya untuk eksperimen R&D.
3. **Tujuan Eksperimen Sudah Tercapai:** Pertanyaan utama mengenai apakah jaringan saraf terenkripsi dapat berjalan 100% *offline* di dalam plugin server dengan latensi di bawah milidetik sudah terjawab dan terbukti berhasil.

---

## Persyaratan & Cara Menjalankan

* **Runtime:** **Java 25** (wajib — tidak kompatibel dengan Java versi di bawahnya).
* **Server Software:** **Paper 26.3** atau **Purpur 26.3** (versi terakhir yang diuji).

1. Unduh file rilis final **`NobleCompanion.jar` (~281 MB)** pada halaman **[Releases](../../releases)** di repositori ini.
2. Salin file `.jar` tersebut ke dalam folder `plugins/` pada server **Paper / Purpur 26.3** yang berjalan dengan **Java 25**.
3. Jalankan server dan gunakan perintah `/pip` di dalam permainan untuk memanggil pendamping (atau `/pip why` untuk melihat status jaringan saraf dan alasan keputusan terakhirnya).
