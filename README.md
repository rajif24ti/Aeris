# Aeris – Dashboard Klasifikasi Kualitas Udara

Aeris adalah dashboard web untuk mengklasifikasikan kualitas udara ke kategori **US AQI** memakai tiga model machine learning: **KNN**, **SVM**, dan **Naive Bayes**. Model dilatih dengan data polutan per jam Kota Pekanbaru dari Open-Meteo (19 Juli – 19 Oktober 2026).

🔗 **Demo:** https://aeris-aqi.netlify.app

> Proyek ini dibuat untuk pembelajaran (Individual Project mata kuliah Machine Learning), bukan sebagai dasar keputusan kesehatan.

## Fitur

- **Ambil data langsung dari Open-Meteo**: cari kota atau isi koordinat, pilih periode (24 jam terakhir sampai 100 hari), lalu data langsung diklasifikasikan.
- **Unggah file CSV/XLSX** atau **input manual** nilai polutan.
- **Tiga model sekaligus**: KNN, SVM, dan Naive Bayes dibandingkan pada setiap baris data.
- **Pembanding rumus resmi US AQI (EPA)** dan **perkiraan ISPU** (standar Indonesia, PermenLHK No. 14/2020).
- **Penjelasan per baris**: polutan dominan dan tingkat keyakinan tiap model.
- **Saran kesehatan** sesuai kategori kualitas udara.
- **Grafik**: sebaran kategori, tren PM2.5, profil polutan, dan perbandingan model.
- **Unduh hasil** dalam CSV atau XLSX.
- **Halaman kinerja model**: akurasi, F1 macro, confusion matrix, uji kestabilan, dan uji berdasarkan waktu.
- Semua perhitungan berjalan di browser. File yang diunggah tidak dikirim ke server.

## Hasil Model

Data: 2.232 jam, dibagi 80% latih dan 20% uji (447 baris, stratified, `random_state=42`).

| Model | Fitur per jam (6 polutan) | + Rata-rata 24 jam PM2.5 & PM10 |
|---|---|---|
| KNN | Akurasi 0,794 · F1 0,709 | Akurasi 0,955 · F1 0,946 |
| SVM | Akurasi 0,763 · F1 0,724 | Akurasi 0,962 · F1 0,959 |
| Naive Bayes | Akurasi 0,671 · F1 0,581 | Akurasi 0,937 · F1 0,925 |

**Temuan:** label `us_aqi` dari Open-Meteo dihitung dari rata-rata 24 jam PM2.5 dan PM10. Karena itu, menambahkan dua fitur rata-rata 24 jam menaikkan akurasi ketiga model dari sekitar 67–79% menjadi 94–96%. Pada uji berdasarkan waktu (80% data awal untuk latih, 20% data akhir untuk uji), akurasinya naik dari 64–69% menjadi 88–92%.

## Cara Menjalankan

Tidak perlu instalasi atau server. Unduh repository ini, lalu buka `index.html` di browser.

Fitur yang membutuhkan internet: ambil data Open-Meteo, grafik (Chart.js dari CDN), pembaca XLSX (SheetJS dari CDN), dan peta lokasi. Untuk presentasi tanpa internet, lihat `lib/BACA-SAYA.txt`.

## Melatih Ulang Model

```bash
pip install pandas numpy scikit-learn openpyxl
python export_model.py Dataset/Dataset_Kualitas_Udara_Pekanbaru_Berlabel.xlsx
```

Script ini melatih ulang ketiga model, menghitung semua metrik, lalu menulis `model.js` yang dibaca oleh web.

## Struktur Folder

```
├── index.html        # halaman web dan logika prediksi (JavaScript)
├── style.css         # tampilan
├── model.js          # parameter model hasil latih (dibuat oleh export_model.py)
├── export_model.py   # melatih model dan membuat model.js
├── icon/             # logo dan foto
└── lib/              # tempat salinan pustaka untuk mode offline
```

## Teknologi

- **Machine learning:** Python, pandas, scikit-learn
- **Web:** HTML, CSS, JavaScript (tanpa framework)
- **Pustaka:** Chart.js, SheetJS
- **Layanan:** Open-Meteo Air Quality API, Open-Meteo Geocoding, OpenStreetMap / Nominatim

## Sumber Data

- Data polutan per jam: [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), lokasi Pekanbaru (0,5° LU; 101,4° BT).
- Data Open-Meteo merupakan estimasi model atmosfer (CAMS), bukan pembacaan sensor lokal.

## Batasan

- Model hanya dilatih dengan data musim kemarau 2026 di Pekanbaru, sehingga bisa kurang akurat untuk periode atau lokasi lain.
- Kategori "Sangat Tidak Sehat" hanya 70 dari 2.232 jam (3%).
- Nilai ISPU adalah perkiraan, bukan ISPU resmi dari stasiun KLHK.

## Pembuat

**M. Rajif Dauta Abimanyu**
D4 Teknik Informatika, Politeknik Caltex Riau
Individual Project – Machine Learning
