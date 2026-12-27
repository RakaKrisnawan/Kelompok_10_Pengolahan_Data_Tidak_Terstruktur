# Dokumentasi Hasil Pengujian Sistem Road Damage Detection

## 1. Informasi Pengujian

| Keterangan | Detail |
|---|---|
| Nama sistem | Road Damage Detection |
| Penguji | Gus Dwi Payana |
| Lingkungan pengujian | Laptop anggota kelompok (Dyatmika) |
| Aplikasi | Flask Web Application |
| Database | MongoDB |
| Model prediksi | MobileNetV2 |
| Jenis pengujian | Pengujian fungsional |

Pengujian dilakukan pada aplikasi yang dijalankan secara lokal. Gus Dwi melakukan pengujian dengan menggunakan laptop Dyatmika karena lingkungan project belum tersedia di laptop Gus.

## 2. Tujuan Pengujian

Memeriksa fungsi utama sistem: dashboard, pengiriman laporan foto jalan, prediksi kerusakan, penyimpanan data ke MongoDB, validasi input, dan pembaruan dashboard.

## 3. Hasil Pengujian

| No. | Skenario pengujian | Hasil yang diamati | Status |
|---:|---|---|---|
| 1 | Membuka dashboard | Dashboard tampil dengan ringkasan jumlah laporan dan grafik. | Berhasil |
| 2 | Membuka halaman upload | Form upload tampil dengan input foto dan informasi lokasi. | Berhasil |
| 3 | Mengirim foto dan lokasi valid | Sistem menampilkan prediksi `rusak_ringan`, confidence sekitar 52,46%. | Berhasil |
| 4 | Memeriksa collection `reports` | Dokumen laporan ditemukan di `road_damage_db`, termasuk file, lokasi, status, dan waktu. | Berhasil |
| 5 | Memeriksa collection `predictions` | Dokumen prediksi ditemukan dengan `report_id` terkait laporan. | Berhasil |
| 6 | Memeriksa pembaruan dashboard | Ringkasan berubah setelah laporan masuk. Total terlihat naik dari 22 menjadi 29; kenaikan mencakup beberapa pengujian sebelumnya. | Berhasil |
| 7 | Memeriksa prioritas wilayah dan laporan terbaru | Kedua bagian tampil pada dashboard. | Berhasil |
| 8 | Navigasi dari dashboard ke upload | Tombol upload membuka form upload. | Berhasil |
| 9 | Mengirim form tanpa foto | Browser menolak pengiriman dan meminta file dipilih. | Berhasil |
| 10 | Mengunggah PDF lebih dari 5 MB | Sistem menolak file dan menampilkan batas maksimal 5 MB. | Berhasil |
| 11 | Mengunggah PDF di bawah batas ukuran | Sistem menolak format; hanya JPG, JPEG, dan PNG yang diterima. | Berhasil |
| 12 | Mengirim foto tanpa lokasi wajib | Browser meminta kolom wajib diisi. | Berhasil |
| 13 | Latitude di luar rentang | Latitude 999 ditolak; batas maksimum 90. | Berhasil |
| 14 | Longitude di luar rentang | Longitude 999 ditolak; batas maksimum 180. | Berhasil |
| 15 | Memasukkan huruf pada koordinat | Kolom koordinat menggunakan input numerik sehingga huruf tidak dapat dimasukkan. | Teramati |
| 16 | Menggunakan tombol “Gunakan Lokasi Saya” | Koordinat dan informasi alamat terisi otomatis. Isian administrasi kabupaten/kecamatan tampak perlu diperiksa kembali; data ini tidak dikirim. | Berhasil dengan catatan |
| 17 | Mengirim foto dan lokasi valid kembali | Sistem kembali menampilkan `rusak_ringan` dengan confidence sekitar 52,46%. | Berhasil |
| 18 | Memeriksa laporan setelah pengiriman kedua | Laporan baru tampil pada dashboard dengan status diproses. | Berhasil |
| 19 | Memeriksa dokumen prediksi lain | Ditemukan prediksi `baik` dengan confidence sekitar 67,83%. | Berhasil |
| 20 | Memeriksa hubungan laporan dan prediksi | `report_id` pada `predictions` cocok dengan `_id` pada `reports`; informasi lokasi tersimpan. | Berhasil |
| 21 | Mengulangi pengiriman tanpa foto | Browser kembali menolak form. Ini pengulangan skenario nomor 9. | Berhasil |
| 22 | Mengirim foto yang sama lebih dari sekali | Sistem menerima laporan kembali; belum ada deteksi atau pencegahan foto duplikat. | Diterima, dengan keterbatasan |
| 23 | Memeriksa data setelah aplikasi dibuka kembali | Berdasarkan pengalaman pengguna sebelumnya, data tetap tersedia. Pengujian ini tidak memiliki screenshot khusus pada sesi ini. | Teramati sebelumnya |

## 4. Temuan dan Keterbatasan

1. **Prediksi dapat berbeda dari penilaian visual penguji.** Pada salah satu pengujian, foto jalan yang menurut penguji tampak baik diprediksi sebagai `rusak_ringan` dengan confidence sekitar 52,46%. Pengaruh sudut pengambilan, jarak, pencahayaan, dan kejelasan foto masih perlu diuji lebih lanjut.
2. **Belum ada deteksi laporan duplikat.** Foto yang sama dapat dikirim kembali dan diterima sebagai laporan baru.
3. **Informasi administrasi GPS perlu diperiksa.** Isian kabupaten/kecamatan tampak kurang tepat pada tampilan pengujian. Data GPS tersebut tidak dikirim sebagai laporan.
4. **Persistensi setelah restart** berdasarkan pengalaman pengguna sebelumnya dan belum didokumentasikan dengan screenshot khusus pada sesi ini.

## 5. Kesimpulan

Fungsi utama aplikasi telah berjalan: dashboard dapat ditampilkan, laporan foto dan lokasi dapat dikirim, prediksi dihasilkan, serta laporan dan prediksi tersimpan di MongoDB. Validasi input dasar juga berjalan. Keterbatasan yang ditemukan meliputi prediksi yang tidak selalu sesuai penilaian visual, belum adanya deteksi laporan duplikat, dan perlunya pemeriksaan informasi administrasi dari fitur GPS.

## 6. Bukti Pengujian

Folder `screenshots/` berisi screenshot yang diberikan selama sesi pengujian. Nama berkas diberi nomor urut agar mudah dirujuk. Cocokkan nomor dan isi gambar ketika menyusun penjelasan atau presentasi.
