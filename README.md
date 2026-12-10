<div align="center">

# NobleCompanion — Offline Dual-Brain AI for Minecraft

*"Jika pertanyaannya adalah: 'Apakah AI bisa jalan di server tanpa sinyal dan tanpa API berbayar?'—jawabannya bisa. Saya sudah mengujinya, dan berhasil."*

![Java](https://shields.io)
![PaperMC](https://shields.io)
![ONNX](https://shields.io)
![Status](https://shields.io)

<img src="screenshots/pip_allay.png" alt="Pip AI Companion" width="380"/>

</div>

---

## Ringkasan Proyek
**NobleCompanion** adalah plugin server Minecraft (Paper/Spigot) yang menghadirkan **Pip**, entitas pendamping otonom berbasis kecerdasan buatan yang berjalan **100% lokal (*offline*)** di dalam satu arsip `.jar` (`~281 MB`) tanpa koneksi internet maupun API pihak ketiga.

---

## Bukti Uji Coba & Performa Server (*In-Game Showcase*)

| Deteksi Konteks Pemain (*Proactive AI*) | Stabilitas Server (`20.00 TPS` / `3.67 ms MSPT`) |
| :---: | :---: |
| <img src="screenshots/pip_chat.png" alt="Proactive Chat" width="400"/> | <img src="screenshots/pip_ghast_tps.png" alt="Server Benchmark" width="400"/> |
| *Pip mendeteksi pemain berjalan sendirian dan merespons otomatis di chat.* | *Inferensi berjalan asynchronous tanpa membebani main server thread.* |

<div align="center">
  <img src="screenshots/pip_wheat_field.png" alt="Companion Gameplay" width="650"/>
  <br>
  <sub><i>Integrasi penuh dengan sistem RPG & NobleVitality (Stamina & Kesehatan).</i></sub>
</div>

### Arsitektur NLP & Sistem Kepribadian (*Design-First AI*)
* **Custom BPE Tokenizer (`16.000` Vocab):** Dilatih khusus pada korpus interaksi *in-game* dan percakapan kasual untuk efisiensi tokenisasi pada model ringan.
* **592 Kondisi Kontekstual (*Mixable States*):** Menggabungkan fakta lingkungan secara berlapis (kedalaman Y-level, cuaca, status lapar, dan ancaman mob) untuk menghasilkan respons yang relevan tanpa terasa repetitif.
* **10 Internal Drives & 8 Mood Registers:** Mengatur dinamika emosi *Pip* (*warm, cold, afraid, tired, bright, hollow, sad, proud*) menggunakan struktur komposisi *opener–frame–tail* yang terikat pada 6 aturan desain perilaku non-intrusif.

---

## Arsitektur Teknis
1. **Decision Brain (`12.500` Parameter MLP):** Mengevaluasi kondisi pemain, bahaya sekitar, dan status *NobleVitality* untuk memilih 1 dari 22 aksi otonom (akurasi evaluasi hingga `86,1%` dan `89,2%` kecocokan aksi).
2. **Dialogue Talker (ONNX Runtime):** Model bahasa ringan yang dilatih dengan dataset sintetis terkurasi untuk menghasilkan dialog singkat sesuai persona.
3. **Hardware Benchmark:** Diuji pada GPU **NVIDIA Quadro T1000 (4 GB VRAM)** dengan kecepatan inferensi hingga **~60 tokens/sec**.

---

## Unduh Plugin (`.jar` Rilis Final)
File rilis siap pakai (`NobleCompanion.jar` ~281 MB) tersedia pada halaman **[Releases](../../releases)** di repositori ini.
