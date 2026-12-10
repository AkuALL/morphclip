# Handoff Eksperimen: WISER-Inspired Dual-Path CLIP Retrieval

**Judul proyek:** WISER-Inspired: Training-Free Dual-Path CLIP for Composed Image Retrieval  
**Referensi utama:** WISER — CVPR 2026  
**Estimasi pengerjaan:** 6–8 jam  
**Target:** Mini-project Computer Vision untuk portfolio dan publikasi LinkedIn  
**Platform yang disarankan:** Google Colab atau lingkungan lokal dengan GPU  
**Status metode:** Adaptasi sederhana, bukan reproduksi penuh WISER

---

## 1. Latar Belakang

Composed Image Retrieval (CIR) merupakan tugas pencarian gambar yang menerima dua masukan sekaligus:

1. **Reference image:** gambar yang dijadikan acuan.
2. **Modification text:** instruksi perubahan terhadap gambar acuan.

Sistem kemudian mencari gambar target yang paling sesuai dengan kombinasi kedua masukan tersebut.

Sebagai contoh:

- Reference image: kemeja putih bergaris.
- Modification text: "Change the shirt color to black."
- Target: kemeja hitam dengan karakteristik visual yang masih serupa dengan gambar referensi.

Berbeda dengan image retrieval biasa yang hanya mencari gambar serupa, composed image retrieval harus memahami dua hal sekaligus: karakteristik yang perlu dipertahankan dan atribut yang perlu diubah.

Paper WISER mengusulkan pendekatan training-free untuk menyelesaikan permasalahan tersebut melalui tiga komponen utama:

1. **Wider Search:** menghasilkan edited caption dan edited image untuk melakukan retrieval melalui dua jalur.
2. **Adaptive Fusion:** menggunakan verifier untuk menilai kepercayaan terhadap hasil retrieval dan menggabungkan hasil kedua jalur.
3. **Deeper Thinking:** melakukan refinement terhadap query ketika hasil retrieval belum meyakinkan.

WISER menggunakan beberapa model pretrained, antara lain BAGEL sebagai editor, Qwen2.5-VL-7B sebagai verifier, GPT-4o sebagai refiner, BLIP-2 sebagai captioner, serta CLIP sebagai retrieval model.

Untuk mini-project ini, hanya konsep dual-path retrieval dan fusion yang akan diadaptasi.

## 2. Tujuan Eksperimen

**Research question:**

> Does combining text-based retrieval and image-text composed retrieval improve zero-shot composed image retrieval performance compared with using either retrieval path independently?

Tujuan eksperimen:

- Mengimplementasikan composed image retrieval menggunakan pretrained CLIP.
- Menguji dua jalur retrieval yang memiliki representasi query berbeda.
- Menggabungkan hasil kedua jalur menggunakan Reciprocal Rank Fusion.
- Membandingkan performa masing-masing jalur dengan hasil fusion.
- Menganalisis jenis perubahan atribut yang paling mudah dan paling sulit dikenali model.

### Hipotesis

Penggabungan dua jalur retrieval berpotensi meningkatkan Recall@K karena kedua jalur memiliki karakteristik yang saling melengkapi.

Namun, fusion belum tentu selalu lebih baik. Jika salah satu jalur menghasilkan ranking yang buruk, penggabungan justru berpotensi menurunkan performa. Hal tersebut tetap harus diuji melalui eksperimen.

## 3. Ruang Lingkup dan Batasan

| Komponen | Keputusan |
|---|---|
| Task | Zero-Shot Composed Image Retrieval |
| Domain | Fashion / Clothing |
| Dataset utama | FashionIQ |
| Kategori | Satu kategori, disarankan Shirt |
| Backbone | CLIP ViT-B/32 |
| Model training | Tidak ada |
| Feature extraction | Pretrained CLIP |
| Retrieval path | Edited-caption dan composed embedding |
| Fusion | Reciprocal Rank Fusion |
| Evaluasi | Recall@1, Recall@5, Recall@10, MRR |
| Refinement | Tidak diimplementasikan |
| API eksternal | Tidak diperlukan |

**Definisi training-free dalam eksperimen ini:** tidak ada proses fine-tuning atau pembaruan parameter model. Seluruh representasi diperoleh dari model CLIP pretrained.

## 4. Dataset

### Dataset utama: FashionIQ

FashionIQ dipilih karena berisi gambar fashion dan anotasi perubahan deskriptif yang sesuai dengan task composed image retrieval.

Repo resmi WISER menyediakan dataset FashionIQ melalui Hugging Face:

https://huggingface.co/datasets/Physicsmile/WISER

Repo tersebut mencantumkan arsip `fashion-iq.7z` berukuran sekitar 978 MB.

**Strategi penggunaan dataset:**

- Gunakan satu kategori saja, yaitu Shirt.
- Gunakan validation split untuk eksperimen.
- Ambil sekitar 25–30 query terlebih dahulu.
- Gunakan seluruh gallery yang tersedia untuk kategori tersebut jika waktu dan memori memungkinkan.
- Pastikan target image dari setiap query tersedia dalam gallery.

Jangan membatasi gallery hanya menjadi 50–100 gambar apabila tujuan utamanya adalah menguji retrieval secara lebih bermakna. Gallery yang terlalu kecil dapat membuat tugas pencarian terlalu mudah dan hasil evaluasi kurang representatif.

### Alternatif jika dataset tidak berhasil diunduh

Gunakan mini-gallery yang dikurasi sendiri:

- 80–120 gambar fashion.
- 15–20 query.
- Setiap query mempunyai reference image, modification text, dan target image.
- Target image harus tersedia di gallery.

Alternatif ini hanya cocok untuk proof-of-concept dan demonstrasi visual. Hasilnya tidak boleh diklaim sebagai hasil benchmark FashionIQ.

### Format data query

Siapkan metadata dalam CSV dengan kolom berikut:

| query_id | reference_image | reference_caption | modification_text | edited_caption | target_image |
|---|---|---|---|---|---|
| Q001 | white_shirt.jpg | A white striped shirt | Change the color to black | A black striped shirt | black_shirt.jpg |
| Q002 | long_sleeve.jpg | A long-sleeved shirt | Make it short-sleeved | A short-sleeved shirt | short_sleeve.jpg |

`reference_caption` dan `edited_caption` dibuat secara manual berdasarkan gambar referensi dan instruksi perubahan.

Penting: buat deskripsi target sebelum melihat gambar ground truth atau hasil retrieval. Ini mengurangi risiko kebocoran informasi target ke dalam query.

## 5. Metodologi Eksperimen

### 5.1. Model dan Feature Extraction

Gunakan CLIP ViT-B/32 melalui OpenCLIP.

Model:
- Architecture: ViT-B/32
- Pretrained weights: `laion2b_s34b_b79k`
- Library: `open_clip_torch`

CLIP mempunyai dua encoder utama:

- Image encoder untuk menghasilkan embedding gambar.
- Text encoder untuk menghasilkan embedding teks.

Keduanya menghasilkan representasi pada ruang embedding bersama sehingga cosine similarity dapat digunakan untuk mengukur kesesuaian gambar dan teks.

Tidak ada fine-tuning yang dilakukan.

### 5.2. Preprocessing dan Embedding Gallery

Semua gambar di dalam gallery diproses menggunakan preprocessing bawaan CLIP.

Setelah itu, setiap gambar diubah menjadi embedding:

\[
v_i = \operatorname{Normalize}(CLIP_{image}(I_i))
\]

Embedding disimpan agar tidak perlu diekstrak ulang untuk setiap query.

Dengan demikian, eksperimen retrieval hanya perlu menghitung embedding query dan similarity terhadap embedding gallery.

### 5.3. Retrieval Path A — Edited Caption Retrieval

Jalur pertama menggunakan deskripsi target yang telah diperbarui berdasarkan gambar referensi dan instruksi perubahan.

Contoh:

Reference caption:

> A white striped shirt with long sleeves.

Modification:

> Change the shirt color to black.

Edited caption:

> A black striped shirt with long sleeves.

Edited caption diproses menggunakan text encoder CLIP:

\[
q_A = \operatorname{Normalize}(CLIP_{text}(T_{edited}))
\]

Kemudian hitung cosine similarity terhadap seluruh embedding gambar di gallery:

\[
S_A(i) = q_A \cdot v_i
\]

Gallery diurutkan berdasarkan similarity tertinggi.

Jalur ini merepresentasikan pencarian gambar berdasarkan deskripsi target dalam bentuk teks.

### 5.4. Retrieval Path B — Image-Text Composed Embedding

Jalur kedua menggabungkan embedding gambar referensi dan embedding instruksi perubahan.

Embedding gambar referensi:

\[
v_r = \operatorname{Normalize}(CLIP_{image}(I_r))
\]

Embedding instruksi:

\[
v_t = \operatorname{Normalize}(CLIP_{text}(T_{edit}))
\]

Bentuk query gabungan:

\[
q_B = \operatorname{Normalize}(v_r + \lambda v_t)
\]

Gunakan \(\lambda = 1.0\) sebagai konfigurasi awal.

Setelah itu, hitung similarity:

\[
S_B(i) = q_B \cdot v_i
\]

Gallery kembali diurutkan berdasarkan similarity tertinggi.

**Catatan metodologis:** ini adalah pendekatan komposisi embedding CLIP yang sederhana. Ini bukan jalur image-to-image WISER yang menghasilkan edited image menggunakan editor generatif. Jangan menyebutnya sebagai implementasi asli jalur I2I WISER.

### 5.5. Fusion — Reciprocal Rank Fusion

Setelah kedua jalur menghasilkan ranking, gabungkan hasilnya menggunakan Reciprocal Rank Fusion (RRF).

RRF memberikan skor berdasarkan posisi suatu gambar di masing-masing ranking:

\[
RRF(d) =
\frac{1}{k + rank_A(d)}
+
\frac{1}{k + rank_B(d)}
\]

Gunakan:

\[
k = 60
\]

Gambar dengan nilai RRF tertinggi menjadi hasil retrieval terbaik.

Metode ini menggabungkan urutan ranking kedua jalur tanpa harus mengasumsikan bahwa skor similarity keduanya mempunyai distribusi yang identik.

### 5.6. Alur Eksperimen

```text
                    Reference Image
                           |
                    CLIP Image Encoder
                           |
                      Image Vector
                           |
                           +------------------+
                           |                  |
                           |                  |
                   Modification Text         |
                           |                  |
                    CLIP Text Encoder         |
                           |                  |
                      Text Vector             |
                           |                  |
              +------------+                  |
              |                               |
              v                               v
     Edited Caption Path             Composed Embedding Path
              |                               |
        Text Encoder                   Image + Text Vector
              |                               |
         Query A                          Query B
              |                               |
              v                               v
       Similarity Search               Similarity Search
              |                               |
          Ranking A                        Ranking B
              |                               |
              +---------------+---------------+
                              |
                     Reciprocal Rank Fusion
                              |
                       Final Ranking
                              |
                       Top-K Images
```

## 6. Konfigurasi Eksperimen

Lakukan tiga eksperimen utama:

| Eksperimen | Metode | Tujuan |
|---|---|---|
| E1 | Edited Caption Retrieval | Mengukur performa jalur teks |
| E2 | Image-Text Composition | Mengukur performa komposisi embedding |
| E3 | Dual-Path + RRF | Mengukur pengaruh penggabungan ranking |

### Ablation opsional

Jika eksperimen utama sudah selesai, uji pengaruh nilai \(\lambda\):

- \(\lambda = 0.5\)
- \(\lambda = 1.0\)
- \(\lambda = 1.5\)

Gunakan validation subset untuk analisis ini. Jangan memilih nilai terbaik berdasarkan test set lalu melaporkannya sebagai evaluasi independen.

Ablation ini bersifat opsional dan bukan prioritas untuk pengerjaan satu hari.

## 7. Evaluasi

Gunakan metrik berikut.

### Recall@K

Mengukur persentase query yang berhasil menempatkan target image pada posisi K teratas.

\[
Recall@K =
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}(rank_i \leq K)
\]

Hitung:
- Recall@1
- Recall@5
- Recall@10

### Mean Reciprocal Rank (MRR)

Mengukur rata-rata kebalikan dari posisi ranking target yang benar.

\[
MRR =
\frac{1}{N}
\sum_{i=1}^{N}
\frac{1}{rank_i}
\]

Semakin tinggi nilainya, semakin baik posisi target image dalam ranking.

### Inference Time

Catat waktu:
- Gallery feature extraction.
- Query embedding.
- Similarity search.
- Ranking fusion.

Pisahkan waktu ekstraksi gallery dari waktu retrieval per query karena embedding gallery hanya dihitung satu kali.

### Tabel hasil

| Method | R@1 | R@5 | R@10 | MRR | Avg. Retrieval Time |
|---|---:|---:|---:|---:|---:|
| Edited Caption | - | - | - | - | - |
| Composed Embedding | - | - | - | - | - |
| Dual-Path + RRF | - | - | - | - | - |

Jangan mengisi tabel dengan angka perkiraan. Seluruh nilai harus berasal dari hasil eksekusi.

### Visualisasi

Minimal buat lima contoh hasil retrieval yang berisi:

1. Reference image.
2. Modification text.
3. Ground-truth target.
4. Top-5 hasil retrieval.
5. Posisi target image.

Tambahkan contoh gagal untuk menjelaskan keterbatasan model.

## 8. Struktur Notebook

Nama notebook:

`WISER_Inspired_Dual_Path_CLIP.ipynb`

| Section | Isi |
|---|---|
| 1. Introduction | Latar belakang dan tujuan eksperimen |
| 2. Environment Setup | Instalasi library dan konfigurasi device |
| 3. Dataset Preparation | Load FashionIQ dan metadata query |
| 4. Data Inspection | Visualisasi sampel dan pengecekan data |
| 5. CLIP Initialization | Load model pretrained |
| 6. Gallery Embedding | Ekstraksi dan penyimpanan embedding gallery |
| 7. Text Retrieval | Implementasi edited caption retrieval |
| 8. Composed Retrieval | Implementasi image-text composition |
| 9. Rank Fusion | Implementasi RRF |
| 10. Evaluation | Recall@K, MRR, dan waktu inferensi |
| 11. Visualization | Perbandingan hasil retrieval |
| 12. Error Analysis | Analisis kegagalan model |
| 13. Conclusion | Kesimpulan dan keterbatasan |

## 9. Struktur Folder Project

```text
WISER-Inspired-CLIP/
│
├── data/
│   ├── fashioniq/
│   └── queries.csv
│
├── artifacts/
│   ├── gallery_embeddings.npy
│   └── gallery_index.csv
│
├── results/
│   ├── retrieval_results.csv
│   └── metrics.csv
│
├── figures/
│   ├── retrieval_examples.png
│   ├── method_comparison.png
│   └── failure_analysis.png
│
├── notebooks/
│   └── WISER_Inspired_Dual_Path_CLIP.ipynb
│
└── README.md
```

## 10. Planning Pengerjaan Satu Hari

Target total pengerjaan: sekitar 7 jam, belum termasuk gangguan download yang tidak terduga.

| Waktu | Aktivitas | Output |
|---|---|---|
| 00.00–00.30 | Setup environment dan mulai download dataset | Environment siap |
| 00.30–01.30 | Persiapan dataset dan query subset | Gallery dan query siap |
| 01.30–02.30 | Load CLIP dan ekstraksi embedding gallery | Gallery embedding |
| 02.30–03.30 | Implementasi E1 dan E2 | Dua ranking baseline |
| 03.30–04.00 | Implementasi RRF | Ranking fusion |
| 04.00–05.00 | Evaluasi Recall@K, MRR, dan latency | Tabel hasil |
| 05.00–06.00 | Visualisasi dan error analysis | Gambar hasil retrieval |
| 06.00–07.00 | Dokumentasi, README, dan kesimpulan | Portfolio siap dipublikasikan |

### Prioritas pengerjaan

**P0 — Wajib selesai**

- Dataset dapat dibaca.
- CLIP pretrained berhasil dijalankan.
- Embedding gallery berhasil dibuat.
- Dua jalur retrieval berjalan.
- RRF berjalan.
- Recall@K berhasil dihitung.

**P1 — Penting untuk portfolio**

- Visualisasi Top-5 retrieval.
- Tabel perbandingan tiga eksperimen.
- Error analysis.
- README yang menjelaskan metode dan hasil.

**P2 — Tambahan jika masih ada waktu**

- Ablation nilai \(\lambda\).
- Analisis berdasarkan jenis atribut perubahan.
- Demo interaktif sederhana.

### Batas waktu dan strategi fallback

Jangan menghabiskan sebagian besar hari hanya untuk menyiapkan dataset.

Apabila FashionIQ belum berhasil disiapkan dalam sekitar 90 menit:
1. Gunakan mini-gallery 80–120 gambar.
2. Buat 15–20 query yang memiliki target jelas.
3. Lanjutkan eksperimen dengan protokol yang sama.
4. Dokumentasikan bahwa evaluasi menggunakan dataset mini buatan sendiri, bukan benchmark FashionIQ.

## 11. Kriteria Keberhasilan

Eksperimen dianggap selesai apabila:

- [ ] CLIP pretrained berhasil digunakan tanpa fine-tuning.
- [ ] Gallery embedding berhasil diekstrak.
- [ ] Edited-caption retrieval berjalan.
- [ ] Image-text composed retrieval berjalan.
- [ ] RRF menghasilkan ranking gabungan.
- [ ] Recall@1, Recall@5, Recall@10, dan MRR berhasil dihitung.
- [ ] Tabel perbandingan tiga eksperimen tersedia.
- [ ] Minimal lima contoh visual retrieval tersedia.
- [ ] Minimal satu kasus kegagalan dianalisis.
- [ ] README menjelaskan adaptasi terhadap paper WISER.

**Keberhasilan tidak mensyaratkan E3 harus selalu mengungguli E1 dan E2.** Hasil negatif tetap valid selama eksperimen dilakukan secara konsisten dan analisisnya jelas.

## 12. Batas Klaim Penelitian

Ada perbedaan penting antara WISER asli dan mini-project ini.

| Komponen | WISER Original | Mini-Project |
|---|---|---|
| Editor | BAGEL | Manual edited caption |
| Image editing | Menghasilkan edited image | Tidak dilakukan |
| Text retrieval | Edited caption | Edited caption |
| Image retrieval | Edited image | CLIP image-text composition |
| Verifier | Qwen2.5-VL-7B | Tidak digunakan |
| Refiner | GPT-4o | Tidak digunakan |
| Fusion | Adaptive fusion | RRF |
| Refinement | Ada | Tidak ada |
| Backbone retrieval | Berbagai varian CLIP | CLIP ViT-B/32 |

Oleh karena itu, jangan menyebut proyek ini sebagai implementasi penuh atau reproduksi WISER.

Gunakan istilah:

- WISER-inspired adaptation.
- Training-free dual-path CLIP retrieval.
- Simplified composed image retrieval.

Jangan membandingkan angka eksperimen mini-project secara langsung dengan angka benchmark utama WISER karena konfigurasi, dataset split, backbone, query generation, dan prosedur evaluasinya berbeda.

## 13. Output Akhir untuk Portfolio

Hasil yang akan dipublikasikan:

**GitHub**
- Notebook eksperimen.
- README.
- Hasil evaluasi.
- Visualisasi retrieval.
- Penjelasan keterbatasan.

**LinkedIn**
- Permasalahan composed image retrieval.
- Ringkasan gagasan WISER CVPR 2026.
- Arsitektur dual-path CLIP yang diadaptasi.
- Hasil perbandingan tiga eksperimen.
- Contoh keberhasilan dan kegagalan.
- Insight tentang keterbatasan CLIP dalam memahami perubahan atribut.

### Usulan judul publikasi

**Building a Training-Free Composed Image Retrieval System: A Simplified WISER-Inspired Approach**

### Kesimpulan target

Proyek ini bertujuan menunjukkan bagaimana konsep dual-path retrieval dari WISER dapat diadaptasi menjadi sistem pencarian gambar yang ringan menggunakan pretrained CLIP.

Fokusnya bukan mengejar hasil terbaik dari paper, melainkan memahami konsep, membangun implementasi yang dapat dijalankan, menguji hipotesis melalui eksperimen terukur, dan menyajikan hasilnya secara transparan.

---

## Referensi

1. Wang et al. (2026). [WISER: Wider Search, Deeper Thinking, and Adaptive Fusion for Training-Free Zero-Shot Composed Image Retrieval — CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_WISER_Wider_Search_Deeper_Thinking_and_Adaptive_Fusion_for_Training-Free_CVPR_2026_paper.html).
2. [Official WISER GitHub Repository](https://github.com/Physicsmile/WISER).
3. [WISER Dataset — Hugging Face](https://huggingface.co/datasets/Physicsmile/WISER).
4. [OpenCLIP GitHub Repository](https://github.com/mlfoundations/open_clip).
