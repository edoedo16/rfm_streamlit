"""RFM Analytics: aplikasi Streamlit segmentasi pelanggan (RFM vs RFM-B).

Jalankan:  streamlit run app.py
"""
import io
import time

import numpy as np
import pandas as pd
import streamlit as st

import charts as G
import core as C

st.set_page_config(page_title='RFM Analytics', page_icon='📊', layout='wide', initial_sidebar_state='expanded')

# =====================================================================
# Gaya tampilan 
# =====================================================================
st.markdown("""
<style>
:root { --brand:#0e7c86; --brand-tua:#0b4a4f; --kartu:#f1f5f4; --teks:#1f3b3d; --teks2:#5f7274; }
.stApp { background:#ffffff; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top:3.4rem; padding-bottom:3rem; max-width:1320px; }
h1, h2, h3, h4 { color:var(--brand-tua) !important; }
section[data-testid="stSidebar"] { background:#e3efef; border-right:1px solid #c9dcdc; }
section[data-testid="stSidebar"] .block-container { padding-top:1.5rem; }
.brand { font-size:1.5rem; font-weight:700; color:var(--brand-tua); margin:.2rem 0 1.6rem .2rem; }
.brand small { display:block; font-size:.78rem; font-weight:400; color:var(--teks2); margin-top:.2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap:.2rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding:.6rem .8rem; border-radius:6px; width:100%; margin:0; cursor:pointer; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child:not(:has(p)) { display:none; }
section[data-testid="stSidebar"] div[role="radiogroup"] label p { font-size:1.02rem; color:var(--teks); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:#d4e7e7; }
section[data-testid="stSidebar"] div[role="radiogroup"] label:is([data-selected="true"], :has(input:checked)) { background:#ffffff;
  box-shadow:0 1px 4px rgba(11,74,79,.15); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:is([data-selected="true"], :has(input:checked)) p { font-weight:700; color:var(--brand-tua); }
section[data-testid="stSidebar"] div[role="radiogroup"] label:is([data-selected="true"], :has(input:checked)) p::before { content:'▸  '; color:var(--brand); }
.status { font-size:.85rem; color:var(--teks2); line-height:1.7; margin-top:1.5rem; padding-top:1rem; border-top:1px solid #c9dcdc; }
.status b { color:var(--teks); }
.eyebrow { font-size:.8rem; font-weight:700; letter-spacing:.05em; color:var(--brand); text-transform:uppercase; margin-bottom:.1rem; }
.judul { font-size:2.1rem; font-weight:700; color:var(--brand-tua); line-height:1.2; margin-bottom:.3rem; }
.subjudul { font-size:1.02rem; color:var(--teks2); margin-bottom:1.4rem; }
.seksi { font-size:1.3rem; font-weight:700; color:var(--brand-tua); margin:2rem 0 .3rem; padding-bottom:.35rem; border-bottom:2px solid #e3efef; }
.kartu-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:1.1rem; margin:.4rem 0 1rem; }
.kartu { background:var(--kartu); border-top:5px solid var(--brand); box-shadow:0 2px 6px rgba(0,0,0,.13);
  padding:1rem 1.2rem 1.1rem; border-radius:2px; }
.kartu .k-judul { font-size:1.08rem; font-weight:700; color:var(--brand-tua); margin-bottom:.55rem; }
.kartu .k-nilai { font-size:1.65rem; font-weight:600; color:var(--teks); line-height:1.15; }
.kartu .k-sub { font-size:.92rem; color:var(--teks2); margin-top:.35rem; line-height:1.45; }
.kartu.besar .k-judul { font-size:1.2rem; }
.lencana { display:inline-block; font-size:.72rem; font-weight:700; padding:.12rem .5rem; border-radius:20px;
  background:#d7ecec; color:var(--brand-tua); margin-left:.4rem; vertical-align:middle; }
.titik { display:inline-block; width:.8rem; height:.8rem; border-radius:50%; margin-right:.45rem; vertical-align:baseline; }
.penjelasan { background:#f6f9f9; border-left:4px solid var(--brand); padding:.75rem 1rem; color:var(--teks);
  font-size:.95rem; line-height:1.6; margin:.4rem 0 1rem; border-radius:0 4px 4px 0; }
[class*="st-key-kartu"] { background:var(--kartu); border-top:5px solid var(--brand) !important;
  box-shadow:0 2px 6px rgba(0,0,0,.13); padding:1rem 1.2rem 1.2rem; border-radius:2px; }
[class*="st-key-kartu"] h4 { margin-top:0; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"], [data-testid="stFormSubmitButton"] button {
  background:var(--brand); border:none; font-weight:700; font-size:1.05rem; padding:.7rem 1rem; border-radius:2px; }
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover { background:#0b6b74; color:#fff; }
[data-testid="stFormSubmitButton"] button p { color:#fff; font-weight:700; }
[data-testid="stPlotlyChart"] { border:1px solid #e3ebeb; border-radius:4px; padding:.4rem .4rem .1rem; background:#fff; }
[data-testid="stTabs"] button p { font-size:1rem; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Helper tampilan
# =====================================================================
def fid(x, d=2):
    """Format angka gaya Indonesia: 3.229,50"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '–'
    return f'{x:,.{d}f}'.replace(',', '#').replace('.', ',').replace('#', '.')


def fmt_id(kolom_desimal):
    """kolom_desimal: dict kolom -> jumlah desimal, untuk Styler.format gaya Indonesia."""
    return {k: (lambda v, d=d: fid(v, d)) for k, d in kolom_desimal.items()}


def kepala(no, eyebrow, judul, sub=''):
    st.markdown(f'<div class="eyebrow">{no:02d} / {eyebrow}</div><div class="judul">{judul}</div>'
                + (f'<div class="subjudul">{sub}</div>' if sub else ''), unsafe_allow_html=True)


def seksi(teks):
    st.markdown(f'<div class="seksi">{teks}</div>', unsafe_allow_html=True)


def jelaskan(teks):
    st.markdown(f'<div class="penjelasan">{teks}</div>', unsafe_allow_html=True)


def kartu_html(judul, nilai='', sub='', kelas=''):
    return (f'<div class="kartu {kelas}"><div class="k-judul">{judul}</div>'
            + (f'<div class="k-nilai">{nilai}</div>' if nilai != '' else '')
            + (f'<div class="k-sub">{sub}</div>' if sub else '') + '</div>')


def kartu_grid(kartu, min_lebar=190):
    st.markdown(f'<div class="kartu-grid" style="grid-template-columns:repeat(auto-fit,minmax({min_lebar}px,1fr))">'
                + ''.join(kartu) + '</div>', unsafe_allow_html=True)


def grafik(fig):
    st.plotly_chart(fig, use_container_width=True, config=G.KONFIG)


def titik(c):
    return f'<span class="titik" style="background:{G.warna(c)}"></span>'


def belum_siap(pesan='Jalankan eksperimen terlebih dahulu di menu <b>Dataset</b>.'):
    st.markdown(kartu_html('Belum ada hasil', '', pesan), unsafe_allow_html=True)
    st.button('Ke menu Dataset', on_click=pindah, args=('Dataset',), type='primary')
    st.stop()


def pindah(hal):
    st.session_state['halaman'] = hal


def kat_sil(v):
    return 'kuat' if v > 0.5 else ('sedang' if v > 0.25 else 'lemah')


# =====================================================================
# Data dan komputasi (cache)
# =====================================================================
@st.cache_data(show_spinner=False)
def muat_upload(isi: bytes, nama: str):
    return C.baca_transaksi(io.BytesIO(isi), nama)


@st.cache_data(show_spinner=False)
def muat_uci():
    return C.baca_transaksi(C.UCI_URL, 'online_retail.xlsx')


@st.cache_data(show_spinner=False)
def muat_demo(n):
    return C.data_demo(n)


@st.cache_data(show_spinner=False)
def praproses(kunci, _df_raw):
    df, log = C.bersihkan_transaksi(_df_raw)
    profil, ref = C.bangun_profil(df)
    masalah = (C.hitung_masalah(_df_raw), C.hitung_masalah(df.drop(columns='TotalPrice')))
    return df, log, profil, ref, masalah


def siapkan_ruang(profil):
    ruang = C.RuangFitur(profil)
    df_scaled = ruang.transform(profil)
    fitur_set = {f: C.RuangFitur.matriks(df_scaled, f) for f in C.KOLOM_FITUR}
    return ruang, df_scaled, fitur_set


def jalankan_eksperimen(cfg, profil, bar):
    ruang, df_scaled, fitur_set = siapkan_ruang(profil)
    X_eval = fitur_set['RFM']
    algo_k = [a for a in cfg['algoritma'] if a in C.ALGO_DENGAN_K]
    algo_lain = [a for a in cfg['algoritma'] if a not in C.ALGO_DENGAN_K]
    seeds = list(range(cfg['seed_awal'], cfg['seed_awal'] + cfg['n_seed']))
    k_range = range(cfg['k_min'], cfg['k_max'] + 1)
    bobot = 0.6 if algo_k and algo_lain else (1.0 if algo_k else 0.0)

    df_k = k_pilih = None
    kandidat = {}
    if algo_k:
        df_k = C.seleksi_k(fitur_set, algo_k, cfg['fitur'], k_range, seeds, cfg['n_init'], X_eval,
                           progres=lambda p, t: bar.progress(p * bobot, text=t))
        k_pilih = C.pilih_k(df_k, cfg['metode_k'])
        for _, r in k_pilih.iterrows():
            kandidat[r['Skenario']] = dict(algo=r['Algoritma'], fitur=r['Fitur'], K=int(r['K']),
                                           fit=C.buat_fit(r['Algoritma'], int(r['K'])))
    for a in algo_lain:
        for fs in cfg['fitur']:
            kandidat[C.nama_skenario(a, fs)] = dict(algo=a, fitur=fs, K=None,
                                                    fit=C.buat_fit(a, flasc_mcs=cfg['flasc_mcs'], plscan_ms=cfg['plscan_ms']))
    kandidat = dict(sorted(kandidat.items()))
    df_hasil, labels, models = C.jalankan_skenario(
        kandidat, fitur_set, X_eval, n_iter=cfg['n_iter'],
        progres=lambda p, t: bar.progress(bobot + p * (1 - bobot), text=t))
    cmp = C.bandingkan(df_hasil, cfg['maks_noise'])
    pca = C.pca_2d(X_eval)
    return dict(cfg=cfg, ruang=ruang, df_scaled=df_scaled, fitur_set=fitur_set, X_eval=X_eval, df_k=df_k,
                k_pilih=k_pilih, kandidat={k: {kk: vv for kk, vv in v.items() if kk != 'fit'} for k, v in kandidat.items()},
                df_hasil=df_hasil, labels=labels, models=models, cmp=cmp, terbaik=cmp.loc[0, 'Skenario'],
                pca=pca, P=pca.transform(X_eval), profil=profil, waktu=time.strftime('%d-%m-%Y %H:%M'))


def model_aktif():
    h = st.session_state['hasil']
    nama = st.session_state.get('model_pilihan') or h['terbaik']
    if nama not in h['labels']:
        nama = h['terbaik']
    info = h['kandidat'][nama]
    lab = h['labels'][nama]
    kunci = ('prediktor', nama, h['waktu'])
    if st.session_state.get('_pred_key') != kunci:
        st.session_state['_pred'] = C.PrediktorSegmen(info['algo'], info['fitur'], h['models'][nama],
                                                      h['fitur_set'][info['fitur']], lab)
        st.session_state['_pred_key'] = kunci
    auto = C.beri_nama_segmen(h['profil'], h['profil'], lab)
    custom = st.session_state.get('nama_custom', {}).get(nama, {})
    nama_seg = {c: custom.get(c) or v for c, v in auto.items()}
    return nama, info, lab, st.session_state['_pred'], nama_seg


# =====================================================================
# Sidebar
# =====================================================================
HALAMAN = ['Dataset', 'Preprocessing', 'Eksperimen', 'Evaluasi', 'Segmentasi']
st.session_state.setdefault('halaman', 'Dataset')
with st.sidebar:
    st.markdown('<div class="brand">RFM Analytics<small>Segmentasi pelanggan RFM vs RFM-B</small></div>',
                unsafe_allow_html=True)
    hal = st.radio('Menu', HALAMAN, key='halaman', label_visibility='collapsed')
    d = st.session_state.get('data')
    h = st.session_state.get('hasil')
    st.markdown('<div class="status">'
                + (f"Data: <b>{d['nama']}</b><br>{fid(len(d['raw']), 0)} baris" if d else 'Data: <b>belum dimuat</b>')
                + '<br>'
                + (f"Eksperimen: <b>selesai</b> ({h['waktu']})<br>Model: <b>{st.session_state.get('model_pilihan') or h['terbaik']}</b>"
                   if h else 'Eksperimen: <b>belum dijalankan</b>')
                + '</div>', unsafe_allow_html=True)


# =====================================================================
# 1. DATASET
# =====================================================================
def halaman_dataset():
    kepala(1, 'Dataset', 'Dataset & konfigurasi eksperimen',
           'Pilih sumber data, fitur, algoritma, dan parameter, lalu jalankan eksperimen.')

    with st.container(key='kartu_data'):
        st.markdown('#### Sumber data')
        sumber = st.radio('Sumber data', ['Upload file (CSV/XLSX)', 'Unduh otomatis dari UCI', 'Data demo (sintetis)'],
                          horizontal=True, label_visibility='collapsed', key='sumber')
        if sumber.startswith('Upload'):
            f = st.file_uploader('Unggah file transaksi berformat Online Retail (mis. Online Retail.xlsx)',
                                 type=['xlsx', 'xls', 'csv'])
            if f is not None and (st.session_state.get('data') or {}).get('nama') != f.name:
                with st.spinner(f'Membaca {f.name}…'):
                    try:
                        st.session_state['data'] = dict(nama=f.name, raw=muat_upload(f.getvalue(), f.name),
                                                        kunci=f'up:{f.name}:{f.size}')
                        st.session_state.pop('hasil', None)
                    except Exception as e:
                        st.error(f'File tidak bisa dibaca: {e}')
        elif sumber.startswith('Unduh'):
            st.caption('Mengunduh *Online Retail.xlsx* (±23 MB) dari UCI Machine Learning Repository. Butuh 1–2 menit.')
            if st.button('Unduh dataset'):
                with st.spinner('Mengunduh dan membaca dataset…'):
                    try:
                        st.session_state['data'] = dict(nama='Online Retail.xlsx (UCI)', raw=muat_uci(), kunci='uci')
                        st.session_state.pop('hasil', None)
                    except Exception as e:
                        st.error(f'Gagal mengunduh: {e}. Unduh manual lalu pakai opsi Upload.')
        else:
            st.caption('Data transaksi buatan untuk mencoba aplikasi. **Jangan dipakai untuk hasil penelitian.**')
            n = st.slider('Jumlah pelanggan demo', 300, 4000, 1500, 100)
            if st.button('Muat data demo'):
                st.session_state['data'] = dict(nama=f'Data demo sintetis ({n} pelanggan)', raw=muat_demo(n), kunci=f'demo:{n}')
                st.session_state.pop('hasil', None)

        d = st.session_state.get('data')
        if d:
            raw = d['raw']
            st.markdown(f"**{d['nama']}** &nbsp;|&nbsp; {fid(len(raw), 0)} baris · {raw.shape[1]} kolom · "
                        f"{fid(raw['CustomerID'].nunique(), 0)} ID pelanggan · "
                        f"{raw['InvoiceDate'].min():%d-%m-%Y} s/d {raw['InvoiceDate'].max():%d-%m-%Y}")
            with st.expander('Lihat 10 baris pertama'):
                st.dataframe(raw.head(10), use_container_width=True, hide_index=True)

    tersedia = C.algoritma_tersedia()
    c1, c2 = st.columns(2, gap='medium')
    with c1:
        with st.container(key='kartu_fitur'):
            st.markdown('#### Fitur & algoritma')
            fitur = st.pills('Fitur', ['RFM', 'RFM-B'], selection_mode='multi', default=['RFM', 'RFM-B'], key='p_fitur')
            pil = [a for a in C.ALGORITMA if tersedia[a]]
            algo = st.pills('Algoritma', pil, selection_mode='multi', default=pil, key='p_algo')
            if not all(tersedia.values()):
                st.caption('Tidak terpasang: ' + ', '.join(a for a, ok in tersedia.items() if not ok)
                           + ' (pip install pyflasc fast-hdbscan).')
    with c2:
        with st.container(key='kartu_param'):
            st.markdown('#### Parameter')
            k_min, k_max = st.slider('Rentang K (K-Means & Bisecting)', 2, 15, (2, 10))
            a, b, c = st.columns(3)
            seed_awal = a.number_input('Seed awal', 0, 10_000, 42)
            n_seed = b.number_input('Jumlah seed', 1, 30, 10)
            n_init = c.number_input('n_init', 1, 50, 10)
            st.caption(f'K: {k_min}–{k_max} · Seed: {seed_awal}–{seed_awal + n_seed - 1} · n_init: {n_init}')
            with st.expander('Pengaturan lanjutan'):
                metode_k = st.radio('Cara memilih K', ['komposit', 'silhouette'], horizontal=True,
                                    help='komposit = rata-rata peringkat Silhouette, DBI, CH, dan ARI antar-seed')
                x, y = st.columns(2)
                n_iter = x.number_input('Ulangan uji stabilitas (ARI)', 1, 20, 5)
                maks_noise = y.number_input('Batas noise (%)', 0.0, 100.0, 20.0, 5.0)
                flasc_mcs = x.number_input('FLASC min_cluster_size', 5, 500, 50)
                plscan_ms = y.number_input('PLSCAN min_samples', 2, 200, 10)

    siap = bool(st.session_state.get('data')) and fitur and algo
    if st.button('Jalankan eksperimen', type='primary', use_container_width=True, disabled=not siap):
        cfg = dict(fitur=list(fitur), algoritma=[a for a in C.ALGORITMA if a in algo], k_min=k_min, k_max=k_max,
                   seed_awal=int(seed_awal), n_seed=int(n_seed), n_init=int(n_init), metode_k=metode_k,
                   n_iter=int(n_iter), maks_noise=float(maks_noise), flasc_mcs=int(flasc_mcs), plscan_ms=int(plscan_ms))
        d = st.session_state['data']
        bar = st.progress(0.0, text='Membersihkan data…')
        t0 = time.time()
        _, _, profil, _, _ = praproses(d['kunci'], d['raw'])
        st.session_state['hasil'] = jalankan_eksperimen(cfg, profil, bar)
        st.session_state['model_pilihan'] = None
        bar.empty()
        st.success(f'Eksperimen selesai dalam {time.time() - t0:.0f} detik. '
                   f"Model terbaik: **{st.session_state['hasil']['terbaik']}**.")
        st.button('Lihat hasil evaluasi →', on_click=pindah, args=('Evaluasi',))
    if not st.session_state.get('data'):
        st.caption('Muat data terlebih dahulu untuk mengaktifkan tombol.')
    elif not (fitur and algo):
        st.caption('Pilih minimal satu fitur dan satu algoritma.')
    else:
        n_km = len([a for a in algo if a in C.ALGO_DENGAN_K]) * len(fitur) * (k_max - k_min + 1) * n_seed
        st.caption(f'Akan menjalankan {fid(n_km, 0)} kali K-Means/Bisecting untuk pemilihan K, '
                   f'lalu {len(algo) * len(fitur)} skenario. Pada data asli (±4.300 pelanggan) '
                   f'perkiraan waktunya beberapa menit.')


# =====================================================================
# 2. PREPROCESSING
# =====================================================================
def halaman_preprocessing():
    kepala(2, 'Preprocessing', 'Pembersihan data & fitur RFM-B',
           'Dari baris transaksi mentah menjadi satu baris per pelanggan.')
    d = st.session_state.get('data')
    if not d:
        belum_siap('Muat data terlebih dahulu di menu <b>Dataset</b>.')
    raw = d['raw']
    df, log, profil, ref, (m_sebelum, m_sesudah) = praproses(d['kunci'], raw)

    kartu_grid([
        kartu_html('Baris mentah', fid(len(raw), 0)),
        kartu_html('Baris bersih', fid(len(df), 0), f'{fid(100 * len(df) / len(raw), 1)}% dari data mentah'),
        kartu_html('Pelanggan', fid(len(profil), 0), 'satu baris per pelanggan'),
        kartu_html('Tanggal acuan', f'{ref:%d-%m-%Y}', 'untuk menghitung Recency'),
    ])

    seksi('Gambaran data mentah')
    a, b = st.columns([1.4, 1])
    with a:
        grafik(G.tren_bulanan(raw))
    with b:
        grafik(G.top_negara(raw))

    seksi('Tahapan pembersihan')
    jelaskan('Baris dibuang berurutan: <b>(1)</b> tanpa CustomerID atau kolom penting, <b>(2)</b> duplikat persis, '
             '<b>(3)</b> faktur batal (nomor diawali <b>C</b>), <b>(4)</b> jumlah atau harga ≤ 0. '
             'Grafik kanan memastikan setiap jenis masalah sudah menjadi 0.')
    a, b = st.columns(2)
    with a:
        grafik(G.corong(log))
    with b:
        grafik(G.masalah(m_sebelum, m_sesudah))

    seksi('Fitur RFM-B')
    kartu_grid([
        kartu_html('Recency (R)', '', 'Hari sejak belanja terakhir. <b>Makin kecil makin baik</b>.'),
        kartu_html('Frequency (F)', '', 'Jumlah faktur berbeda (berapa kali belanja).'),
        kartu_html('Monetary (M)', '', 'Total uang yang dibelanjakan.'),
        kartu_html('BasketDepth (B)', '', 'Rata-rata jenis barang berbeda per faktur.'),
    ], 220)
    jelaskan('F, M, dan B sangat timpang (banyak pelanggan kecil, sedikit yang sangat besar), jadi diberi '
             '<b>log1p</b>. Setelah itu semua fitur di-skala ke <b>0–1</b> agar setara. '
             '<b>RFM</b> memakai R, F, M; <b>RFM-B</b> menambahkan B.')
    ruang = C.RuangFitur(profil)
    scaled = ruang.transform(profil)
    logf = C.transformasi_log(profil)
    tabs = st.tabs(['1 · Nilai asli', '2 · Setelah log1p', '3 · Setelah skala 0–1'])
    for tab, data, warna_ in zip(tabs, [profil[C.FITUR], logf, scaled.set_axis(C.FITUR, axis=1)],
                                 [G.PALET[1], G.PALET[3], G.BRAND]):
        with tab:
            cols = st.columns(4)
            for col, f in zip(cols, C.FITUR):
                with col:
                    grafik(G.histogram(data[f], f, warna_))
    a, b = st.columns([1, 1.3])
    with a:
        grafik(G.korelasi(scaled.set_axis(C.FITUR, axis=1).corr()))
    with b:
        st.markdown('**Statistik fitur (nilai asli)**')
        desk = profil[C.FITUR].describe().T
        st.dataframe(desk.style.format(fmt_id({c: (0 if c == 'count' else 2) for c in desk.columns})),
                     use_container_width=True)
        st.markdown('**Contoh profil pelanggan**')
        st.dataframe(profil.head(8).style.format(fmt_id({'Monetary': 2, 'BasketDepth': 2})),
                     use_container_width=True, hide_index=True)


# =====================================================================
# 3. EKSPERIMEN
# =====================================================================
def halaman_eksperimen():
    kepala(3, 'Eksperimen', 'Pemilihan K & menjalankan skenario')
    h = st.session_state.get('hasil')
    if not h:
        belum_siap()

    if h['df_k'] is not None:
        seksi('Pemilihan jumlah klaster (K)')
        jelaskan('Setiap K dicoba dengan beberapa <b>seed</b> (titik awal acak). K terpilih (★) adalah K dengan '
                 'rata-rata peringkat terbaik pada Silhouette ↑, DBI ↓, CH ↑, dan ARI antar-seed ↑. '
                 'Grafik <b>Inertia</b> dipakai untuk metode Elbow: cari titik "siku" saat penurunannya mulai melandai.')
        kartu_grid([kartu_html(r['Skenario'].split(' · ')[0] + f" · K = {r['K']}", '',
                               f"{r['Algoritma']} ({r['Fitur']})<br>Silhouette {fid(r['Silhouette'], 4)} · "
                               f"DBI {fid(r['DBI'], 4)}") for _, r in h['k_pilih'].iterrows()], 220)
        tabs = st.tabs(['Silhouette ↑', 'Davies-Bouldin ↓', 'Calinski-Harabasz ↑', 'ARI antar-seed ↑', 'Inertia (Elbow)'])
        for tab, (m, j) in zip(tabs, [('Silhouette', 'Silhouette per K (tinggi = baik)'),
                                      ('DBI', 'Davies-Bouldin per K (rendah = baik)'),
                                      ('CH', 'Calinski-Harabasz per K (tinggi = baik)'),
                                      ('ARI_seed', 'ARI antar-seed per K (tinggi = stabil)'),
                                      ('Inertia', 'Inertia per K: cari "siku"')]):
            with tab:
                grafik(G.metrik_k(h['df_k'], h['k_pilih'], m, j))
        with st.expander('Tabel lengkap hasil per K'):
            st.dataframe(h['df_k'].style.format(fmt_id({'Inertia': 2, 'Silhouette': 4, 'DBI': 4, 'CH': 0, 'ARI_seed': 4})),
                         use_container_width=True, hide_index=True)

        st.markdown('**Diagram silhouette untuk K terpilih**')
        jelaskan('Tiap pita = satu klaster, tiap garis tipis = satu pelanggan. Pita yang lebar ke kanan berarti '
                 'pelanggannya cocok dengan klasternya; bagian yang menjorok ke kiri (negatif) berarti pelanggan '
                 'itu sebenarnya lebih dekat ke klaster lain.')
        pilih = st.selectbox('Skenario', list(h['k_pilih']['Skenario']), key='sil_pilih')
        s = C.silhouette_samples(h['X_eval'], h['labels'][pilih])
        grafik(G.silhouette(s, h['labels'][pilih], f'{pilih} · K = {h["kandidat"][pilih]["K"]}'))

    seksi('Hasil semua skenario')
    jelaskan('Torque Clustering, FLASC, dan PLSCAN menentukan jumlah klaster sendiri. FLASC dan PLSCAN bisa memberi '
             'label <b>noise</b> (abu-abu) untuk pelanggan yang tidak cocok masuk klaster mana pun. '
             'Gambar memakai <b>PCA</b> untuk memproyeksikan ruang RFM ke 2 dimensi, hanya sebagai alat bantu visual.')
    nama_s = list(h['labels'])
    pil = st.selectbox('Tampilkan skenario', nama_s, index=nama_s.index(h['terbaik']), key='pca_pilih')
    info = h['df_hasil'].set_index('Skenario').loc[pil]
    nm = {c: f'C{c}' for c in set(h['labels'][pil])}
    nm[-1] = 'Noise'
    a, b = st.columns([1.5, 1])
    with a:
        grafik(G.sebaran_pca(h['P'], h['labels'][pil], nm, pil, 460))
    with b:
        st.markdown(kartu_html(pil.split(' · ')[0], f"{int(info['Jml_Klaster'])} klaster",
                               f"Noise {fid(info['Noise (%)'], 1)}%<br>Silhouette {fid(info['Silhouette'], 4)}<br>"
                               f"DBI {fid(info['DBI'], 4)}<br>CH {fid(info['CH'], 0)}<br>"
                               f"ARI stabilitas {fid(info['ARI_stabilitas'], 4)}<br>Waktu {fid(info['Waktu (detik)'], 1)} detik"),
                    unsafe_allow_html=True)

    with st.expander('Lihat semua skenario sekaligus'):
        cols = st.columns(min(5, len(nama_s)))
        for i, s_ in enumerate(nama_s):
            with cols[i % len(cols)]:
                nm2 = {c: f'C{c}' for c in set(h['labels'][s_])}
                nm2[-1] = 'Noise'
                f = G.sebaran_pca(h['P'], h['labels'][s_], nm2, s_.split(' · ')[0] + ' · ' + s_.split(' · ')[1], 280, 3)
                f.update_layout(showlegend=False, title_font_size=12)
                grafik(f)

    if any(v['algo'] == 'Torque Clustering' for v in h['kandidat'].values()):
        with st.expander('Uji keabsahan Torque Clustering (implementasi ulang)'):
            st.markdown('Kode resmi Torque Clustering hanya tersedia untuk MATLAB dan terenkripsi, jadi aplikasi ini '
                        'memakai implementasi ulang berdasarkan paper Yang & Lin (IEEE TPAMI 2025). '
                        'Uji berikut memakai data buatan yang jumlah klasternya sudah diketahui. '
                        '**Tuliskan di laporan bahwa ini implementasi ulang.**')
            if 'val_torque' not in st.session_state:
                with st.spinner('Menguji…'):
                    st.session_state['val_torque'] = C.validasi_torque()
            dv, contoh = st.session_state['val_torque']
            st.markdown(f"Tebakan jumlah klaster tepat pada **{dv['Tepat'].mean():.0%}** data uji.")
            st.dataframe(dv.style.format(fmt_id({'ARI vs jawaban asli': 3})), use_container_width=True, hide_index=True)


# =====================================================================
# 4. EVALUASI
# =====================================================================
def halaman_evaluasi():
    h = st.session_state.get('hasil')
    if not h:
        kepala(4, 'Evaluasi', 'Evaluasi & pemilihan model')
        belum_siap()
    cmp = h['cmp']
    opsi = list(cmp['Skenario'])
    st.session_state.setdefault('model_pilihan', None)
    nama_def = st.session_state['model_pilihan'] or h['terbaik']

    nama, info, lab, _, nama_seg = model_aktif()
    r = cmp.set_index('Skenario').loc[nama]
    k_txt = f"K = {int(r['Jml_Klaster'])}"
    kepala(4, 'Evaluasi', f"Model terpilih · {nama.split(' · ')[0]} | {k_txt}",
           f"{info['algo']} dengan fitur {info['fitur']}"
           + (' · <span class="lencana">★ REKOMENDASI</span>' if nama == h['terbaik'] else
              ' · <span class="lencana">dipilih manual</span>'))

    with st.expander('Ganti model yang dipakai (default: peringkat 1)'):
        lbl = {s: (f'★ {s}' if s == h['terbaik'] else s) for s in opsi}
        baru = st.selectbox('Model', opsi, index=opsi.index(nama_def), format_func=lambda s: lbl[s])
        if baru != nama_def:
            st.session_state['model_pilihan'] = None if baru == h['terbaik'] else baru
            st.rerun()

    ari = r['ARI_stabilitas']
    kartu_grid([
        kartu_html('Silhouette', fid(r['Silhouette'], 4), f'pemisahan klaster {kat_sil(r["Silhouette"])}'),
        kartu_html('DBI', fid(r['DBI'], 4), 'klaster cukup berbeda' if r['DBI'] < 1 else 'klaster masih mirip'),
        kartu_html('CH', fid(r['CH'], 0), 'makin tinggi makin baik'),
        kartu_html('ARI', fid(ari, 4), 'sangat stabil' if ari > 0.9 else ('cukup stabil' if ari > 0.7 else 'kurang stabil')),
    ])
    ring = C.ringkas_segmen(h['profil'], lab)
    kartu_grid([kartu_html(f"{titik(c)}{'Noise' if c == -1 else f'Klaster {c}'} · {fid(row['Jumlah'], 0)}",
                           '', f"<b>{nama_seg.get(c, '')}</b><br>{fid(row['Persen_Pelanggan'], 2)}% pelanggan<br>"
                               f"{fid(row['Persen_Nilai'], 1)}% nilai pembelian", 'besar')
                for c, row in ring.iterrows()], 260)

    seksi('Perbandingan semua skenario')
    jelaskan('Tiap metrik diberi peringkat (1 = terbaik), lalu keempat peringkat dirata-rata. '
             f'Skenario dengan noise di atas <b>{fid(h["cfg"]["maks_noise"], 0)}%</b> atau kurang dari 2 klaster '
             'tidak ikut seleksi, karena metrik dihitung tanpa titik noise sehingga bisa terlihat lebih bagus dari seharusnya.<br>'
             '<b>Panduan:</b> Silhouette &gt; 0,5 kuat · 0,25–0,5 sedang · &lt; 0,25 lemah &nbsp;|&nbsp; DBI &lt; 1 baik '
             '&nbsp;|&nbsp; ARI &gt; 0,9 sangat stabil.')
    tampil = cmp[['Peringkat', 'Skenario', 'Jml_Klaster', 'Noise (%)', 'Silhouette', 'DBI', 'CH', 'ARI_stabilitas',
                  'Rank_Rata2', 'Layak']].copy()
    tampil['Status'] = np.where(tampil['Skenario'] == h['terbaik'], '★ terbaik',
                                np.where(tampil['Layak'], 'layak', 'tidak layak'))
    tampil = tampil.drop(columns='Layak').rename(columns={'Jml_Klaster': 'Klaster', 'ARI_stabilitas': 'ARI',
                                                          'Rank_Rata2': 'Rata-rata peringkat'})
    st.dataframe(
        tampil.style.format(fmt_id({'Noise (%)': 1, 'Silhouette': 4, 'DBI': 4, 'CH': 0, 'ARI': 4,
                                    'Rata-rata peringkat': 2}))
        .apply(lambda row: ['background-color:#d7ecec; color:#0b4a4f; font-weight:700'
                            if row['Skenario'] == nama else '' for _ in row], axis=1),
        use_container_width=True, hide_index=True)

    tabs = st.tabs(['Silhouette ↑', 'DBI ↓', 'CH ↑', 'ARI ↑', 'Noise', 'Peringkat', 'RFM vs RFM-B'])
    spec = [('Silhouette', 'Silhouette (tinggi = baik)', '.3f', None), ('DBI', 'Davies-Bouldin (rendah = baik)', '.3f', None),
            ('CH', 'Calinski-Harabasz (tinggi = baik)', ',.0f', None), ('ARI_stabilitas', 'ARI stabilitas (tinggi = baik)', '.3f', None),
            ('Noise (%)', 'Noise (%)', '.1f', h['cfg']['maks_noise'])]
    for tab, (m, j, f, bts) in zip(tabs[:5], spec):
        with tab:
            grafik(G.batang_metrik(cmp, m, j, nama, f, bts))
            st.caption('Teal = model terpilih · abu-abu = layak · abu-abu muda = tidak layak')
    with tabs[5]:
        grafik(G.heatmap_peringkat(cmp))
    with tabs[6]:
        dh = h['df_hasil']
        if dh['Fitur'].nunique() < 2:
            st.info('Perbandingan ini butuh kedua fitur (RFM dan RFM-B) dijalankan.')
        else:
            pv = dh.pivot(index='Algoritma', columns='Fitur', values='Silhouette')
            jelaskan(f"Menambahkan BasketDepth (RFM-B) menaikkan Silhouette pada <b>{int((pv['RFM-B'] > pv['RFM']).sum())} "
                     f"dari {len(pv)}</b> algoritma.")
            a, b = st.columns(2)
            for col, (m, j) in zip([a, b, a, b], [('Silhouette', 'Silhouette ↑'), ('DBI', 'DBI ↓'),
                                                  ('CH', 'CH ↑'), ('ARI_stabilitas', 'ARI stabilitas ↑')]):
                with col:
                    grafik(G.rfm_vs_rfmb(dh, m, j))

    seksi('Ekspor hasil (CSV)')
    label_df = h['profil'].assign(Cluster=lab, Segmen=[nama_seg.get(c, '') for c in lab])
    prof_df = ring.assign(Segmen=[nama_seg.get(c, '') for c in ring.index]).reset_index()
    cols = st.columns(4)
    ekspor = [('Hasil per run (pemilihan K)', h['df_k'] if h['df_k'] is not None else pd.DataFrame(), 'hasil_per_run.csv'),
              ('Perbandingan & ARI', cmp, 'perbandingan_skenario.csv'),
              ('Label pelanggan', label_df, 'label_pelanggan.csv'),
              ('Profil agregat', prof_df, 'profil_segmen.csv')]
    for col, (j, dfx, fn) in zip(cols, ekspor):
        col.download_button(j, dfx.to_csv(index=False).encode('utf-8-sig'), fn, 'text/csv', use_container_width=True)


# =====================================================================
# 5. SEGMENTASI
# =====================================================================
def halaman_segmentasi():
    h = st.session_state.get('hasil')
    if not h:
        kepala(5, 'Segmentasi', 'Profil segmen & uji data baru')
        belum_siap()
    nama, info, lab, pred, nama_seg = model_aktif()
    kepala(5, 'Segmentasi', 'Profil segmen & uji data baru', f'Model: <b>{nama}</b>')
    t1, t2, t3 = st.tabs(['Profil segmen', 'Uji data baru (Excel)', 'Cek satu pelanggan'])

    # ---------------- Profil
    with t1:
        with st.expander('Ubah nama segmen (opsional)'):
            st.caption('Nama otomatis dibuat dari median Recency, Frequency, Monetary tiap klaster dibanding median semua '
                       'pelanggan. Ganti dengan nama bisnis, misalnya "Pelanggan Loyal".')
            custom = st.session_state.setdefault('nama_custom', {}).setdefault(nama, {})
            cols = st.columns(min(4, len(nama_seg)))
            for i, c in enumerate([c for c in sorted(set(lab))]):
                v = cols[i % len(cols)].text_input(f'Klaster {c}' if c != -1 else 'Noise', nama_seg[c], key=f'nm_{nama}_{c}')
                custom[c] = v
            nama_seg = {c: custom.get(c) or v for c, v in nama_seg.items()}
        ring = C.ringkas_segmen(h['profil'], lab)
        kartu_grid([kartu_html(f"{titik(c)}{'Noise' if c == -1 else f'C{c}'} · {nama_seg.get(c, '')}",
                               f"{fid(row['Jumlah'], 0)} pelanggan",
                               f"Median: Recency {fid(row['Median_Recency'], 0)} hari · Frequency {fid(row['Median_Frequency'], 0)}× · "
                               f"Monetary {fid(row['Median_Monetary'], 0)} · BasketDepth {fid(row['Median_BasketDepth'], 1)}")
                    for c, row in ring.iterrows()], 280)
        grafik(G.komposisi(ring, nama_seg))
        top = ring.drop(-1, errors='ignore')['Persen_Nilai'].idxmax()
        jelaskan(f"Segmen <b>C{top} · {nama_seg[top]}</b> berisi {fid(ring.loc[top, 'Persen_Pelanggan'], 1)}% pelanggan "
                 f"tetapi menyumbang <b>{fid(ring.loc[top, 'Persen_Nilai'], 1)}%</b> dari total nilai belanja.")
        a, b = st.columns([1, 1.2])
        with a:
            grafik(G.snake(h['df_scaled'], lab, nama_seg))
            st.caption('Untuk Recency, nilai rendah justru bagus (baru saja belanja).')
        with b:
            grafik(G.peta_3d(h['df_scaled'], h['profil'], lab, nama_seg, 'Peta 3D segmen (putar dengan mouse)'))
        st.markdown('**Sebaran nilai asli per segmen** (kotak = 50% pelanggan di tengah, garis = median)')
        cols = st.columns(4)
        for col, f in zip(cols, C.FITUR):
            with col:
                grafik(G.kotak(h['profil'], lab, f, nama_seg))

    # ---------------- Uji data baru
    with t2:
        jelaskan('Pelanggan baru <b>dimasukkan ke segmen yang sudah ada</b> (tidak di-cluster ulang), memakai scaler dan '
                 'model dari data latih, supaya arti tiap segmen tetap sama.')
        a, b, c = st.columns(3, gap='medium')
        with a:
            with st.container(key='kartu_l1'):
                st.markdown('#### 1 · Buat & unduh')
                n = st.slider('Jumlah pelanggan', 50, 5000, 1000, 50)
                seed = st.number_input('Seed acak', 0, 99_999, 7)
                data_t = C.buat_data_baru(h['profil'], n, int(seed))
                st.download_button('Unduh Excel', C.template_excel(h['profil'], data_t), 'data_pelanggan_baru.xlsx',
                                   'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                                   type='primary', use_container_width=True)
        with b:
            with st.container(key='kartu_l2'):
                st.markdown('#### 2 · Isi / edit')
                st.markdown('Buka file di Excel lalu ubah angka, tambah, atau hapus baris. Contoh:\n'
                            '- **loyal:** R 5, F 30, M 20000\n- **hampir hilang:** R 350, F 1, M 100\n\n'
                            'Nama kolom jangan diubah. Simpan sebagai **.xlsx**.')
        with c:
            with st.container(key='kartu_l3'):
                st.markdown('#### 3 · Upload')
                up = st.file_uploader('File Excel/CSV', type=['xlsx', 'xls', 'csv'], key='up_baru',
                                      label_visibility='collapsed')
                st.caption('Kolom wajib: Recency, Frequency, Monetary, BasketDepth (CustomerID opsional).')
        if up is not None:
            try:
                if up.name.lower().endswith('.csv'):
                    masuk = pd.read_csv(up)
                else:
                    xl = pd.ExcelFile(up)
                    masuk = xl.parse('Data_Pelanggan' if 'Data_Pelanggan' in xl.sheet_names else xl.sheet_names[0])
                baru, ditolak = C.validasi_data_baru(masuk)
            except Exception as e:
                st.error(f'File tidak bisa diproses: {e}')
                st.stop()
            if baru.empty:
                st.error('Semua baris tidak valid. Periksa isi file.')
                st.stop()
            tampilkan_hasil_baru(h, pred, lab, nama, nama_seg, baru, ditolak, up.name)

    # ---------------- Satu pelanggan
    with t3:
        with st.form('form_satu'):
            st.markdown('#### Data satu pelanggan')
            a, b, c, d = st.columns(4)
            R = a.number_input('Recency (hari)', 0, 5000, 15)
            F = b.number_input('Frequency (kali)', 1, 10_000, 8)
            M = c.number_input('Monetary', 0.01, 1e9, 3500.0, step=100.0)
            B = d.number_input('BasketDepth', 1.0, 1000.0, 18.0)
            kirim = st.form_submit_button('Tentukan segmen', type='primary', use_container_width=True)
        if kirim:
            satu = pd.DataFrame([{'CustomerID': 'FORM', 'Recency': R, 'Frequency': F, 'Monetary': M, 'BasketDepth': B}])
            xs = h['ruang'].transform(satu)
            cl = int(pred.predict(xs[pred.kolom].to_numpy())[0])
            luar = bool(((xs < 0) | (xs > 1)).any(axis=1).iloc[0])
            st.markdown(kartu_html(f"{titik(cl)}Masuk segmen: C{cl} · {nama_seg.get(cl, 'Noise')}" if cl != -1 else
                                   f"{titik(-1)}Masuk: Noise (tidak cocok dengan segmen mana pun)", '',
                                   ('<b>Perhatian:</b> nilai di luar rentang data latih, hasil kurang bisa dipercaya.'
                                    if luar else 'Nilai masih di dalam rentang data latih.'), 'besar'),
                        unsafe_allow_html=True)
            a, b = st.columns([1.1, 1])
            with a:
                nm = {c: f'C{c} · {v}' for c, v in nama_seg.items()}
                f = G.sebaran_pca(h['P'], lab, nm, 'Posisi pelanggan ini (★)', 420, 4)
                p1 = h['pca'].transform(xs[C.KOLOM_FITUR['RFM']].to_numpy())
                f.add_scatter(x=p1[:, 0], y=p1[:, 1], mode='markers', name='Pelanggan ini',
                              marker=dict(symbol='star', size=24, color=G.warna(cl), line=dict(color=G.TEKS, width=2)))
                grafik(f)
            with b:
                grafik(G.satu_vs_segmen(xs, h['df_scaled'], lab, nama_seg))
            med = h['profil'].assign(Cluster=lab).groupby('Cluster')[C.FITUR].median()
            tb = pd.DataFrame({'Pelanggan ini': satu[C.FITUR].iloc[0]})
            for c_ in med.index:
                tb[f'Median C{c_}'] = med.loc[c_]
            st.dataframe(tb.style.format(lambda v: fid(v, 2)), use_container_width=True)


def tampilkan_hasil_baru(h, pred, lab, nama, nama_seg, baru, ditolak, nama_file):
    xs = h['ruang'].transform(baru)
    luar = ((xs < 0) | (xs > 1)).any(axis=1).to_numpy()
    X_eval = np.ascontiguousarray(xs[C.KOLOM_FITUR['RFM']].to_numpy())
    lb = pred.predict(xs[pred.kolom].to_numpy())
    baru = baru.assign(Cluster=lb, Segmen=[nama_seg.get(c, f'C{c}') for c in lb],
                       Di_luar_rentang_latih=np.where(luar, 'Ya', ''))
    ev = C.evaluasi(X_eval, lb)
    r = h['cmp'].set_index('Skenario').loc[nama]

    seksi(f'Hasil · {nama_file}')
    kartu_grid([
        kartu_html('Diproses', fid(len(baru), 0), 'pelanggan'),
        kartu_html('Dilewati', fid(len(ditolak), 0), 'baris tidak valid'),
        kartu_html('Di luar rentang', fid(int(luar.sum()), 0), 'hasil kurang bisa dipercaya'),
        kartu_html('Silhouette', fid(ev['Silhouette'], 4), f"data latih {fid(r['Silhouette'], 4)}"),
        kartu_html('DBI', fid(ev['DBI'], 4), f"data latih {fid(r['DBI'], 4)}"),
    ], 170)
    if ev['Jml_Klaster'] >= 2:
        sel = ev['Silhouette'] - r['Silhouette']
        jelaskan(f"Silhouette data baru {fid(ev['Silhouette'], 3)} vs data latih {fid(r['Silhouette'], 3)} "
                 f"(selisih {'+' if sel >= 0 else ''}{fid(sel, 3)}). "
                 + ('Mirip: segmen tetap terpisah jelas pada data baru.' if abs(sel) < 0.05 else
                    ('Lebih rendah: pelanggan baru lebih banyak di perbatasan antar-segmen.' if sel < 0 else
                     'Lebih tinggi: pelanggan baru justru lebih jelas terpisah.'))
                 + ' Nilai CH bergantung jumlah data, jadi tidak dibandingkan.')
    else:
        jelaskan('Semua pelanggan baru masuk 1 segmen, jadi Silhouette dan DBI tidak bisa dihitung.')
    if len(ditolak):
        with st.expander(f'{len(ditolak)} baris dilewati, lihat alasannya'):
            st.dataframe(ditolak, use_container_width=True, hide_index=True)

    ring = C.ringkas_segmen(baru, lb)
    kartu_grid([kartu_html(f"{titik(c)}{'Noise' if c == -1 else f'C{c}'} · {nama_seg.get(c, '')}",
                           f"{fid(row['Jumlah'], 0)}", f"{fid(row['Persen_Pelanggan'], 1)}% pelanggan baru · "
                                                       f"{fid(row['Persen_Nilai'], 1)}% nilai belanja")
                for c, row in ring.iterrows()], 260)
    a, b = st.columns([1.3, 1])
    with a:
        grafik(G.posisi_baru(h['P'], h['pca'].transform(X_eval), lb, nama_seg))
    with b:
        grafik(G.proporsi(lab, lb, nama_seg))
    a, b = st.columns([1, 1.2])
    with a:
        if ev['Jml_Klaster'] >= 2:
            mk = lb != -1
            grafik(G.silhouette(C.silhouette_samples(X_eval[mk], lb[mk]), lb[mk], 'Diagram silhouette data baru'))
    with b:
        grafik(G.peta_3d(xs, baru, lb, nama_seg, 'Peta 3D pelanggan baru', 3.5))
        if luar.any():
            st.caption(f'{int(luar.sum())} pelanggan di luar rentang 0–1 tidak tampak di peta 3D.')

    hasil_out = baru[['Baris_Excel', 'CustomerID'] + C.FITUR + ['Cluster', 'Segmen', 'Di_luar_rentang_latih']]
    tabel_ev = pd.DataFrame({'Metrik': ['Jumlah pelanggan', 'Segmen terisi', 'Noise (%)', 'Silhouette', 'DBI', 'CH'],
                             'Data latih': [len(h['profil']), r['Jml_Klaster'], r['Noise (%)'], r['Silhouette'], r['DBI'], r['CH']],
                             'Data baru': [len(baru), ev['Jml_Klaster'], ev['Noise (%)'], ev['Silhouette'], ev['DBI'], ev['CH']]})
    lembar = {'Hasil_Segmentasi': hasil_out, 'Ringkasan_Segmen': ring.reset_index().round(2), 'Evaluasi': tabel_ev.round(4)}
    if len(ditolak):
        lembar['Baris_Dilewati'] = ditolak
    st.dataframe(hasil_out.head(50).style.format(fmt_id({'Monetary': 2, 'BasketDepth': 2})),
                 use_container_width=True, hide_index=True)
    st.download_button('Unduh hasil (Excel)', C.excel_bytes(lembar), 'hasil_segmentasi_data_baru.xlsx',
                       'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', type='primary',
                       use_container_width=True)


{'Dataset': halaman_dataset, 'Preprocessing': halaman_preprocessing, 'Eksperimen': halaman_eksperimen,
 'Evaluasi': halaman_evaluasi, 'Segmentasi': halaman_segmentasi}[hal]()
