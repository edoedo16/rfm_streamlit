# RFM Analytics: Aplikasi Streamlit Segmentasi Pelanggan

Aplikasi presentasi untuk penelitian segmentasi pelanggan **RFM vs RFM-B** (dataset UCI Online Retail).
Isinya sama dengan notebook Colab: preprocessing, pemilihan K, 10 skenario clustering, evaluasi,
pemilihan model terbaik, dan uji data baru.

## Menu

| Menu | Isi |
|---|---|
| **Dataset** | Upload `Online Retail.xlsx` / CSV, unduh otomatis dari UCI, atau data demo; pilih fitur, algoritma, parameter; tombol **Jalankan eksperimen** |
| **Preprocessing** | Ringkasan pembersihan, grafik corong, baris bermasalah sebelum vs sesudah, distribusi fitur RFM-B, korelasi |
| **Eksperimen** | Grafik pemilihan K (Silhouette, DBI, CH, ARI, Elbow), diagram silhouette, sebaran PCA tiap skenario, uji Torque Clustering |
| **Evaluasi** | Model terpilih + kartu metrik + kartu klaster, tabel perbandingan, grafik per metrik, peringkat, RFM vs RFM-B, ekspor CSV |
| **Segmentasi** | Profil segmen (bisa diganti nama), peta 3D; **uji data baru** (unduh Excel → edit → upload); **cek satu pelanggan** lewat form |

## Cara menjalankan di laptop

Butuh Python 3.10–3.13.

```bash
cd rfm_streamlit
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`.

**Saran untuk presentasi:** unduh dulu `Online Retail.xlsx` dari
<https://archive.ics.uci.edu/dataset/352/online+retail>, lalu pakai opsi **Upload** supaya tidak bergantung
pada internet. Jalankan eksperimen sebelum presentasi dimulai (dengan 10 seed, waktunya beberapa menit).
Hasil tetap tersimpan selama tab browser tidak di-refresh.

## Online (opsional): Streamlit Community Cloud

1. Upload folder ini ke repositori GitHub.
2. Buka <https://share.streamlit.io>, pilih repositori, file utama `app.py`.

## Struktur file

```
app.py            tampilan (5 menu)
core.py           mesin komputasi (tidak bergantung Streamlit)
charts.py         semua grafik Plotly
requirements.txt
.streamlit/config.toml   tema warna teal
```

## Catatan penting

- **Torque Clustering** memakai implementasi ulang berdasarkan paper Yang & Lin (IEEE TPAMI 2025), karena kode
  resmi hanya tersedia untuk MATLAB (terenkripsi). Tuliskan ini di laporan.
- **Data demo** adalah data buatan untuk mencoba aplikasi. Jangan dipakai untuk hasil penelitian.
- Jika `pyflasc` / `fast-hdbscan` gagal dipasang, aplikasi tetap jalan; FLASC dan PLSCAN hanya tidak muncul di pilihan.
- ARI di menu Evaluasi adalah **ARI stabilitas** (data diambil acak 80%, di-cluster ulang, dibandingkan dengan hasil
  data penuh). ARI antar-seed untuk pemilihan K ada di menu Eksperimen.
