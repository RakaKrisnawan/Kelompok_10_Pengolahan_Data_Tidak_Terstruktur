# Kontribusi Raka — Road Damage Detection

Proyek PDTT Kelompok 10, Semester Ganjil 2026/2027, Kasus 3.

## Ruang lingkup kontribusi

Notebook ini merupakan pengembangan atas notebook kelompok yang disiapkan sebelumnya oleh Dyatmika. Kontribusi Raka meliputi pemeriksaan dan eksekusi pada dataset final RQD, penambahan pemeriksaan keterbacaan citra, duplikasi hash SHA-256 lintas train-test, benturan nama file CLAHE, verifikasi kesamaan pembagian data, serta analisis hasil kedua eksperimen. Implementasi model dan visualisasi yang sudah tersedia tidak diklaim sebagai karya Raka dari nol.

## Isi folder

- Road_Damage_Detection_rapi.ipynb: notebook publik tanpa output gambar dengan lokasi data yang dapat dikonfigurasi.
- hasil_eksperimen/ringkasan_tanpa_clahe.csv: hasil asli baseline.
- hasil_eksperimen/ringkasan_dengan_clahe.csv: hasil asli CLAHE.

## Akses dataset

Dataset final RQD terdiri dari 900 citra kondisi jalan
dengan pembagian sebagai berikut:

- Training: 600 citra.
- Testing: 300 citra.
- Kelas: baik, rusak berat, dan rusak ringan.

[Unduh Dataset RQD (900 Citra)](https://drive.google.com/file/d/1FU-TK22Qrbk9y6Hqg4I8D6o08ip1a8kl/view?usp=sharing)

Dataset yang sama digunakan dalam eksperimen tanpa CLAHE
dan dengan CLAHE.
## Cara menjalankan

1. Siapkan ZIP dataset final RQD melalui bagian Akses dataset,
   kemudian simpan pada Google Drive. Dataset tidak disimpan
   langsung dalam repository GitHub. Sumber, lisensi, dan
   pemetaan label asli masih perlu diverifikasi.
2. Buka notebook di Colab, pilih GPU jika tersedia, sesuaikan PROJECT_DIR dan ZIP_PATH. ZIP berisi dataset_900/train/{baik,rusak_berat,rusak_ringan} dan dataset_900/test/{baik,rusak_berat,rusak_ringan}.
3. Gunakan USE_CLAHE = False dan Run all; hasil serta daftar pembagian data disimpan di subfolder hasil_colab pada Drive.
4. Ubah USE_CLAHE = True dan Run all dengan folder output yang sama. Pastikan pemeriksaan pembagian data lolos.
5. Lihat bagian 7–9. Angka naratif bagian 9 merujuk pada eksperimen 26 Desember 2026, bukan angka otomatis dari run baru.

## Hasil eksperimen terdokumentasi

Google Colab, GPU T4 (metadata notebook), TensorFlow 2.22.0, OpenCV 4.14.0; input 224 × 224, batch 8, maksimum 20 epoch, seed 42. Dataset 900 citra: 600 train dan 300 test, seimbang 200 dan 100 per kelas. Deep learning memakai 480 latih dan 120 validasi.

Output notebook mencatat nol gambar tidak terbaca, nol hash identik lintas train-test, nol benturan nama CLAHE, dan pembagian data identik berdasarkan identitas file. Hash tidak mendeteksi citra yang hampir sama.

| Model | Accuracy tanpa CLAHE | Accuracy dengan CLAHE | F1 makro tanpa CLAHE | F1 makro dengan CLAHE |
|---|---:|---:|---:|---:|
| HOG-SVM | 45.33% | 46.33% | 0.4464 | 0.4608 |
| CNN-asli | 33.33% | 39.33% | 0.1796 | 0.3462 |
| CNN-perbaikan | 32.00% | 57.00% | 0.2489 | 0.5456 |
| MobileNetV2 | 63.67% | 65.67% | 0.6281 | 0.6616 |

MobileNetV2 dengan CLAHE memperoleh akurasi tertinggi (65,67%) dan F1 makro 0,6616. Namun recall rusak berat menurun dari 69% menjadi 55%, dan 42 gambar rusak berat diprediksi sebagai rusak ringan. Evaluasi independen dan verifikasi manusia diperlukan sebelum hasil digunakan untuk menentukan prioritas perbaikan.

## Keterbatasan

- Satu run per konfigurasi, tanpa pengujian signifikansi.
- HOG-SVM memakai 600 citra train; deep learning memakai 480 latih.
- Waktu training HOG-SVM tidak memasukkan ekstraksi fitur train; waktu Colab bukan latensi aplikasi.
- Pipeline resize deep learning baseline (Keras) dan CLAHE (OpenCV) berbeda.
- Sumber dan lisensi RQD belum diverifikasi; tidak ada gambar atau bobot model dalam paket ini.
- Versi publik telah berhasil dijalankan ulang pada dataset RQD menggunakan CPU pada 27 Desember 2026 dengan konfigurasi tanpa CLAHE. Pemeriksaan integritas dataset dan evaluasi seluruh model berhasil dilakukan, dengan MobileNetV2 memperoleh akurasi tertinggi sebesar 64,00%. Konfigurasi dengan CLAHE belum diuji ulang pada versi publik berdasarkan kesepakatan kelompok. Kedua CSV tetap menggunakan hasil eksperimen GPU T4 pada 26 Desember 2026.
