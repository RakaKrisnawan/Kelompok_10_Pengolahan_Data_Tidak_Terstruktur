# Road Damage Detection

## Tentang Proyek

Road Damage Detection merupakan proyek pengolahan data tidak terstruktur yang bertujuan untuk mengidentifikasi kondisi jalan berdasarkan gambar. Sistem ini dikembangkan untuk membantu mengelompokkan kondisi jalan ke dalam tiga kategori, yaitu baik, rusak ringan, dan rusak berat.

Dalam proyek ini, kami menggunakan pendekatan Machine Learning dan Deep Learning untuk melakukan klasifikasi gambar. Kami juga melakukan eksperimen menggunakan CLAHE (Contrast Limited Adaptive Histogram Equalization) untuk melihat pengaruh peningkatan kontras gambar terhadap hasil klasifikasi.

Proyek ini merupakan tugas kelompok untuk mata kuliah Pengolahan Data Tidak Terstruktur, dengan mengambil studi kasus Case 3: Road Damage Detection from Citizen Photos.

## Identitas Kelompok

**Kelompok 10**

Anggota kelompok:
1. I Putu Dyatmika Sujana (240030059)
2. Made Raka Krisnawan Maheswara (240030209)
3. Ida Bagus Pidada Dwipayana (240030262)

Semester Ganjil 2026/2027

## Tujuan Proyek

Proyek ini memiliki beberapa tujuan utama:

- Mengembangkan model untuk mengklasifikasikan kondisi jalan berdasarkan gambar.
- Membandingkan performa beberapa algoritma Machine Learning dan Deep Learning.
- Mengetahui pengaruh penggunaan CLAHE terhadap hasil klasifikasi.
- Mengembangkan aplikasi sederhana untuk mencoba proses deteksi kerusakan jalan.

## Kategori Klasifikasi

Sistem menggunakan tiga kategori kondisi jalan:

- **Baik:** Kondisi jalan yang terlihat masih baik dan tidak menunjukkan kerusakan berarti.
- **Rusak Ringan:** Kondisi jalan yang memiliki kerusakan ringan, seperti retakan atau kerusakan permukaan.
- **Rusak Berat:** Kondisi jalan yang memiliki kerusakan lebih parah, seperti lubang atau kerusakan permukaan yang cukup luas.

## Dataset

Dataset yang digunakan dalam proyek ini adalah Road Quality Dataset (RQD), dengan total 900 gambar yang dibagi menjadi data training dan testing.

Pembagian dataset terdiri dari:

- Data training: 600 gambar.
- Data testing: 300 gambar.

Setiap kategori memiliki jumlah gambar yang seimbang, yaitu 200 gambar untuk training dan 100 gambar untuk testing.

Dataset digunakan dalam dua skenario eksperimen, yaitu tanpa CLAHE dan dengan CLAHE. Dengan demikian, kedua eksperimen menggunakan pembagian data yang sama agar hasilnya dapat dibandingkan.

Dataset tidak disimpan langsung di repository GitHub karena ukuran file cukup besar. Dataset dapat diakses melalui tautan berikut:

[Download Dataset melalui Google Drive](https://drive.google.com/file/d/1FU-TK22Qrbk9y6Hqg4I8D6o08ip1a8kl/view?usp=sharing)

Sumber dataset:
[Road Quality Classification](https://github.com/lenoch0d/road-quality-classification)

## Metode dan Eksperimen

Dalam proses pengembangan, kami melakukan beberapa eksperimen untuk membandingkan hasil klasifikasi dari masing-masing model.

Model yang digunakan meliputi:

1. HOG-SVM
2. CNN Original
3. CNN Improved
4. MobileNetV2

Pengujian dilakukan dalam dua kondisi preprocessing.

**Tanpa CLAHE**

Gambar digunakan tanpa peningkatan kontras menggunakan CLAHE. Skenario ini menjadi pembanding awal untuk melihat performa model terhadap gambar asli.

**Dengan CLAHE**

Gambar diproses menggunakan metode CLAHE untuk meningkatkan kontras, terutama pada bagian pencahayaan gambar. Setelah itu, gambar digunakan sebagai input model untuk proses klasifikasi.

Pengaturan CLAHE yang digunakan adalah clip limit 2.0 dengan ukuran tile 8 × 8 pada kanal luminance dalam ruang warna LAB.

## Hasil Eksperimen

Berikut merupakan hasil utama pengujian model dengan dan tanpa CLAHE.

| Model | Tanpa CLAHE | Dengan CLAHE |
|---|---:|---:|
| HOG-SVM | 45,33% | 46,33% |
| CNN Original | 33,33% | 39,33% |
| CNN Improved | 32,00% | 57,00% |
| MobileNetV2 | 63,67% | 65,67% |

Berdasarkan hasil tersebut, MobileNetV2 dengan CLAHE memperoleh akurasi tertinggi sebesar **65,67%**, dengan nilai Macro F1-Score sebesar **0,6616**.

Penggunaan CLAHE meningkatkan akurasi pada seluruh model dalam eksperimen ini. Peningkatan paling besar terlihat pada CNN Improved, yaitu sebesar 25 poin persentase.

Meskipun demikian, hasil tersebut masih menunjukkan bahwa model memiliki keterbatasan dalam membedakan beberapa kategori kerusakan jalan. Oleh karena itu, hasil klasifikasi perlu dikembangkan dan dievaluasi lebih lanjut.

## Aplikasi Road Damage Detection

Selain melakukan eksperimen model, proyek ini juga dilengkapi dengan aplikasi berbasis web menggunakan Flask.

Aplikasi memungkinkan pengguna mengunggah gambar jalan dan memasukkan informasi lokasi untuk mendapatkan hasil prediksi kondisi jalan.

Beberapa fitur yang tersedia meliputi:

- Upload gambar jalan.
- Prediksi kondisi jalan menggunakan model MobileNetV2.
- Penyimpanan hasil prediksi dan laporan.
- Dashboard untuk melihat data laporan.
- Informasi statistik dan prioritas laporan.

Aplikasi menggunakan MongoDB sebagai database untuk menyimpan laporan dan hasil prediksi.

Perlu diperhatikan bahwa model yang digunakan oleh aplikasi merupakan bagian dari implementasi aplikasi. Hasil akurasi eksperimen pada notebook tidak otomatis mewakili akurasi aplikasi karena konfigurasi model dan preprocessing yang digunakan perlu diperiksa secara terpisah.

## Pengujian Aplikasi

Pengujian dilakukan untuk memastikan fitur utama aplikasi dapat berjalan sesuai fungsinya.

Beberapa bagian yang diuji meliputi:

- Membuka halaman dashboard dan upload.
- Mengunggah gambar dengan format yang sesuai.
- Memasukkan informasi lokasi.
- Melakukan prediksi kondisi jalan.
- Menyimpan hasil prediksi ke MongoDB.
- Menampilkan laporan yang telah tersimpan.
- Memeriksa validasi apabila gambar atau informasi lokasi tidak sesuai.

Berdasarkan pengujian fungsional, fitur utama aplikasi dapat dijalankan. Namun, masih terdapat beberapa keterbatasan, seperti hasil prediksi yang belum selalu tepat dan belum adanya pemeriksaan gambar duplikat.

## Struktur Repository

Repository ini dibagi menjadi beberapa bagian sesuai dengan pekerjaan masing-masing anggota kelompok.

```text
Kelompok_10_Pengolahan_Data_Tidak_Terstruktur/
│
├── dyatmika/
│   └── File pengembangan aplikasi
│
├── gusdwipayana/
│   └── File dokumentasi dan pengujian
│
├── raka/
│   ├── README.md
│   ├── Road_Damage_Detection_rapi.ipynb
│   └── hasil_eksperimen/
│       ├── ringkasan_tanpa_clahe.csv
│       └── ringkasan_dengan_clahe.csv
│
└── README.md
```

Struktur di atas merupakan gambaran pembagian file utama proyek. Untuk mengetahui petunjuk eksperimen dan penggunaan notebook secara lebih rinci, silakan membaca README yang terdapat di folder `raka`.

## Cara Menjalankan Aplikasi

Aplikasi dijalankan menggunakan Python dan Flask. Sebelum menjalankan aplikasi, pastikan Python, MongoDB, dan seluruh library yang dibutuhkan sudah tersedia.

Masuk ke folder aplikasi melalui terminal, kemudian aktifkan virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Instal library yang dibutuhkan:

```powershell
pip install -r requirements.txt
```

Pastikan MongoDB sudah berjalan, kemudian jalankan aplikasi:

```powershell
python app.py
```

Jika berhasil dijalankan, aplikasi dapat diakses melalui alamat berikut:

- Halaman utama: http://127.0.0.1:5000
- Dashboard: http://127.0.0.1:5000/dashboard
- Upload gambar: http://127.0.0.1:5000/upload

## Pembagian Tugas Kelompok

Pengembangan proyek dilakukan secara bersama dengan pembagian fokus pekerjaan sebagai berikut.

**I Putu Dyatmika Sujana**

Berfokus pada pengembangan aplikasi web, integrasi model ke dalam aplikasi, pengelolaan database, serta implementasi fitur prediksi kondisi jalan.

**Made Raka**

Berfokus pada pengolahan dataset, pengembangan dan perapian notebook eksperimen, perbandingan model, serta evaluasi hasil klasifikasi dengan dan tanpa CLAHE.

**Ida Bagus Pidada Dwipayana**

Berfokus pada dokumentasi proyek dan pengujian fungsional aplikasi untuk memeriksa apakah fitur yang dikembangkan berjalan sesuai kebutuhan.

## Keterbatasan dan Pengembangan

Berdasarkan hasil eksperimen dan pengujian aplikasi, masih terdapat beberapa hal yang perlu dikembangkan.

Model masih dapat menghasilkan prediksi yang kurang tepat, terutama ketika kondisi gambar memiliki karakteristik yang mirip antar kategori. Selain itu, sistem belum memiliki fitur untuk mendeteksi gambar laporan yang sama.

Pengembangan selanjutnya dapat dilakukan dengan menambah variasi dataset, meningkatkan kualitas preprocessing, melakukan eksperimen model lebih lanjut, serta mengembangkan fitur validasi laporan.

## Referensi

### Sumber Dataset

1. Lank, M. (2021). *Road Quality Classification*. [GitHub Repository](https://github.com/lenoch0d/road-quality-classification).
2. Road Quality Dataset (RQD), digunakan sebagai dataset eksperimen dalam proyek ini.

### Artikel Ilmiah

1. Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal, 11*, 846–862. https://doi.org/10.1002/gdj3.260

2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*. https://doi.org/10.1109/CVPR.2018.00474

3. Sulistyaningrum, D. R., Putri, S. A. M., Setiyono, B., Ahyudanari, E., & Oranova, D. (2021). Classification of Damaged Road Types Using Multiclass Support Vector Machine (SVM). *Journal of Physics: Conference Series, 1821*(1), 012048. https://doi.org/10.1088/1742-6596/1821/1/012048

4. Freitas, G. T. M., Mota, G. G. C., Nobre Júnior, E. F., & Albuquerque, V. H. C. (2025). Impact of Image Enhancement Filters on Road Defect Detection Using Deep Learning. *Computer on the Beach*. https://doi.org/10.14210/cotb.v16.p213-218

5. Alqethami, S., Alghamdi, S., Alsubait, T., & Alhakami, H. (2022). RoadNet: Efficient Model to Detect and Classify Road Damages. *Applied Sciences, 12*(22), 11529. https://doi.org/10.3390/app122211529
