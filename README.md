# Aeris – Dashboard Klasifikasi Kualitas Udara

Buka `index.html` langsung di browser (dobel-klik). Tidak perlu server.

## Struktur

| File | Isi |
|---|---|
| `index.html` | Halaman web dan seluruh logika JavaScript (prediksi KNN/SVM/NB, rumus AQI & ISPU, grafik) |
| `style.css` | Tampilan |
| `model.js` | Parameter model hasil latih, dibuat otomatis oleh `export_model.py` |
| `export_model.py` | Melatih model dan menulis `model.js` |
| `lib/` | Tempat salinan Chart.js & SheetJS untuk presentasi tanpa internet (lihat `lib/BACA-SAYA.txt`) |

## Melatih ulang model

```bash
pip install pandas numpy scikit-learn openpyxl
python export_model.py                                  # memakai Dataset/Dataset_Kualitas_Udara_Pekanbaru_Berlabel.xlsx
python export_model.py Dataset/file_lain.xlsx           # atau dataset lain dengan kolom yang sama
```

## Yang baru di versi ini

1. **Ambil data langsung dari Open-Meteo**: cari kota atau isi koordinat, pilih periode (24 jam terakhir s.d. 100 hari), lalu data langsung diklasifikasikan. Tidak perlu lagi mengunduh dan mengunggah file.
2. **Fitur rata-rata 24 jam PM2.5 & PM10**: label `us_aqi` Open-Meteo dihitung dari rata-rata 24 jam, jadi menambahkan dua fitur ini menaikkan akurasi dari sekitar 67–79% menjadi 94–96% (uji acak) dan 88–92% (uji berdasarkan waktu). Model lama (6 fitur per jam) tetap tersedia dan angkanya sama persis dengan laporan.
3. **Pembanding rumus resmi US AQI (EPA)**: dihitung dari nilai per jam dan dari rata-rata 24 jam.
4. **Kecocokan dengan US AQI Open-Meteo**: jika data memuat kolom `us_aqi`, web menampilkan seberapa sering tiap model menebak kategori yang benar.
5. **Penjelasan per baris**: klik baris tabel untuk melihat nilai, rumus, polutan dominan, dan tingkat keyakinan tiap model.
6. **Perkiraan ISPU** (PermenLHK No. 14/2020) dan **saran kesehatan** per kategori.
7. **Unduh hasil** dalam CSV atau XLSX.
8. **Cadangan offline**: jika CDN gagal, web memuat pustaka dari folder `lib/`.

## Catatan

- Perhitungan di browser sudah diuji: prediksi keenam model 100% sama dengan scikit-learn pada 447 baris data uji.
- Data latih hanya mencakup 19 Juli–19 Oktober 2026 (musim kemarau) di Pekanbaru. Kategori Sangat Tidak Sehat hanya 70 dari 2.232 jam.
- Hasil untuk pembelajaran, bukan dasar keputusan kesehatan.
