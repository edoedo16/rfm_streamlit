"""Mesin komputasi segmentasi pelanggan RFM / RFM-B.
"""
import io
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples, silhouette_score)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

try:
    from flasc import FLASC
except Exception:  # paket opsional
    FLASC = None
try:
    from fast_hdbscan import PLSCAN
except Exception:  # paket opsional
    PLSCAN = None

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
FITUR = ['Recency', 'Frequency', 'Monetary', 'BasketDepth']
KOLOM_FITUR = {'RFM': ['R', 'F', 'M'], 'RFM-B': ['R', 'F', 'M', 'B']}
KOLOM_WAJIB = ['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID']

# Kode skenario tetap, apa pun pilihan pengguna
ALGORITMA = ['K-Means', 'Bisecting K-Means', 'Torque Clustering', 'FLASC', 'PLSCAN']
ALGO_DENGAN_K = ['K-Means', 'Bisecting K-Means']
KODE = {(a, f): f'S{2 * i + j + 1:02d}' for i, a in enumerate(ALGORITMA) for j, f in enumerate(['RFM', 'RFM-B'])}


def nama_skenario(algo, fitur):
    return f'{KODE[(algo, fitur)]} · {algo} ({fitur})'


def algoritma_tersedia():
    return {'K-Means': True, 'Bisecting K-Means': True, 'Torque Clustering': True,
            'FLASC': FLASC is not None, 'PLSCAN': PLSCAN is not None}


# =====================================================================
# 1. Data
# =====================================================================
def baca_transaksi(file_or_url, nama=''):
    nama = (nama or str(file_or_url)).lower()
    if nama.endswith('.csv'):
        df = pd.read_csv(file_or_url, encoding_errors='replace')
    else:
        df = pd.read_excel(file_or_url)
    hilang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if hilang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {hilang}. Kolom yang ada: {list(df.columns)}")
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df


def data_demo(n_pelanggan=1500, seed=0):
    """Transaksi SINTETIS berformat Online Retail, hanya untuk mencoba aplikasi."""
    rng = np.random.default_rng(seed)
    rows, inv = [], 536365
    start, span = pd.Timestamp('2010-12-01'), 373
    for cid in range(12346, 12346 + n_pelanggan):
        aktif = rng.random() < 0.6
        n_inv = max(1, int(rng.geometric(0.15 if aktif else 0.6)))
        last = rng.integers(0, 60) if aktif else rng.integers(60, span)
        for _ in range(n_inv):
            d = start + pd.Timedelta(days=int(span - last - rng.integers(0, max(1, span - last))),
                                     hours=int(rng.integers(8, 18)))
            no = str(inv) if rng.random() > 0.02 else 'C' + str(inv)
            inv += 1
            for _ in range(max(1, rng.poisson(20 if aktif else 8))):
                rows.append((no, f"{rng.integers(20000, 23000)}", 'ITEM', int(rng.integers(-2, 24)) or 1, d,
                             float(np.round(rng.lognormal(1, 0.8), 2)), float(cid),
                             'United Kingdom' if rng.random() < .9 else 'France'))
    df = pd.DataFrame(rows, columns=['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate',
                                     'UnitPrice', 'CustomerID', 'Country'])
    df.loc[rng.choice(len(df), len(df) // 60, replace=False), 'CustomerID'] = np.nan
    return pd.concat([df, df.sample(len(df) // 100, random_state=seed)], ignore_index=True)


def bersihkan_transaksi(df_in):
    log = [('Data mentah', len(df_in))]
    df = df_in.dropna(subset=KOLOM_WAJIB)
    log.append(('Hapus nilai kosong', len(df)))
    df = df.drop_duplicates()
    log.append(('Hapus duplikat', len(df)))
    df = df.assign(InvoiceNo=df['InvoiceNo'].astype(str))
    df = df[~df['InvoiceNo'].str.startswith('C')]
    log.append(('Hapus faktur batal', len(df)))
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)].copy()
    log.append(('Hapus Qty/Harga ≤ 0', len(df)))
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    df['CustomerID'] = df['CustomerID'].astype(float).astype(int).astype(str)
    log = pd.DataFrame(log, columns=['Tahap', 'Jumlah_Baris'])
    log['Terhapus'] = (-log['Jumlah_Baris'].diff()).fillna(0).astype(int)
    return df, log


def hitung_masalah(d):
    return pd.Series({'CustomerID kosong': int(d['CustomerID'].isna().sum()),
                      'Baris duplikat': int(d.duplicated().sum()),
                      'Faktur batal (C…)': int(d['InvoiceNo'].astype(str).str.startswith('C').sum()),
                      'Quantity ≤ 0': int((d['Quantity'] <= 0).sum()),
                      'UnitPrice ≤ 0': int((d['UnitPrice'] <= 0).sum())})


def bangun_profil(df_bersih, ref_date=None):
    if ref_date is None:
        ref_date = df_bersih['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm = df_bersih.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda x: (ref_date - x.max()).days),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalPrice', 'sum')).reset_index()
    basket = df_bersih.groupby(['CustomerID', 'InvoiceNo'])['StockCode'].nunique().reset_index()
    bd = basket.groupby('CustomerID')['StockCode'].mean().rename('BasketDepth').reset_index()
    return rfm.merge(bd, on='CustomerID'), ref_date


def transformasi_log(profil):
    f = profil[FITUR].astype(float).copy()
    for c in ['Frequency', 'Monetary', 'BasketDepth']:
        f[c] = np.log1p(f[c])
    return f


class RuangFitur:
    """log1p (F, M, B) lalu Min-Max 0–1, di-fit pada data latih."""

    def __init__(self, profil):
        self.scaler = MinMaxScaler().fit(transformasi_log(profil))

    def transform(self, profil):
        return pd.DataFrame(self.scaler.transform(transformasi_log(profil)), columns=['R', 'F', 'M', 'B'])

    @staticmethod
    def matriks(df_scaled, fitur):
        return np.ascontiguousarray(df_scaled[KOLOM_FITUR[fitur]].to_numpy(), dtype=np.float64)


# =====================================================================
# 2. Torque Clustering (implementasi ulang, Yang & Lin, IEEE TPAMI 2025)
# =====================================================================
class TorqueClusteringPy:
    """Implementasi ulang Torque Clustering. Kode resmi hanya tersedia untuk MATLAB (terenkripsi).

    1. Tiap titik = klaster bermassa 1.
    2. Tiap lapisan: klaster terhubung ke klaster terdekat yang massanya >= massanya sendiri
       (jarak = jarak minimum antar-anggota), lalu yang terhubung digabung, sampai tersisa 1.
    3. Tiap sambungan: massa M = m_i*m_j, jarak kuadrat D2, torque = M*D2.
    4. Kandidat sambungan abnormal: M, D2, torque >= rata-ratanya. Jumlah sambungan yang
       diputus L = posisi kandidat dengan torque gap (tau_i / tau_{i+1}) terbesar.
    5. Memutus L sambungan dengan torque terbesar -> L + 1 klaster.
    """

    def __init__(self, n_clusters=None):
        self.n_clusters = n_clusters

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n = len(X)
        D = squareform(pdist(X)).astype(np.float32)
        parent = np.arange(n)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        comp, links = np.arange(n), []
        while True:
            _, comp = np.unique(comp, return_inverse=True)
            k = comp.max() + 1
            if k == 1:
                break
            mass = np.bincount(comp)
            order = np.argsort(comp, kind='stable')
            starts = np.r_[0, np.cumsum(mass)[:-1]]
            C = np.minimum.reduceat(np.minimum.reduceat(D[np.ix_(order, order)], starts, axis=0), starts, axis=1)
            np.fill_diagonal(C, np.inf)
            C[mass[None, :] < mass[:, None]] = np.inf
            nb = np.argmin(C, axis=1)
            for i in range(k):
                j = nb[i]
                if not np.isfinite(C[i, j]):
                    continue
                pi = order[starts[i]:starts[i] + mass[i]]
                pj = order[starts[j]:starts[j] + mass[j]]
                sub = D[np.ix_(pi, pj)]
                a, b = np.unravel_index(np.argmin(sub), sub.shape)
                ra, rb = find(pi[a]), find(pj[b])
                if ra == rb:
                    continue
                parent[ra] = rb
                links.append((pi[a], pj[b], float(mass[i]) * mass[j], float(C[i, j]) ** 2))
            comp = np.array([find(p) for p in range(n)])

        L = np.array(links, dtype=np.float64)
        mass_, d2 = L[:, 2], L[:, 3]
        torque = mass_ * d2
        urut = np.argsort(-torque, kind='stable')
        tau = torque[urut]
        if self.n_clusters is None:
            cand = (mass_[urut] >= mass_.mean()) & (d2[urut] >= d2.mean()) & (tau >= torque.mean())
            gap = np.full(len(tau), -np.inf)
            with np.errstate(divide='ignore', invalid='ignore'):
                gap[:-1] = tau[:-1] / np.maximum(tau[1:], 1e-300)
            gap[~cand] = -np.inf
            n_cut = int(np.argmax(gap)) + 1 if cand.any() else 1
        else:
            n_cut = int(self.n_clusters) - 1
        parent = np.arange(n)
        for a, b in L[urut[n_cut:], :2].astype(int):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        _, self.labels_ = np.unique([find(p) for p in range(n)], return_inverse=True)
        return self


def validasi_torque():
    from sklearn.datasets import make_blobs, make_moons
    uji = []
    for k in [2, 3, 4, 6]:
        for s in [0, 1, 2]:
            Xb, yb = make_blobs(600, centers=k, cluster_std=0.6, random_state=s)
            uji.append((f'{k} kelompok (seed {s})', Xb, yb))
    Xm, ym = make_moons(500, noise=0.05, random_state=0)
    uji.append(('2 bulan sabit', Xm, ym))
    rows, contoh = [], []
    for nama, Xv, yv in uji:
        lab = TorqueClusteringPy().fit(Xv).labels_
        rows.append({'Data uji': nama, 'K asli': len(set(yv)), 'K tebakan Torque': len(set(lab)),
                     'Tepat': len(set(lab)) == len(set(yv)), 'ARI vs jawaban asli': adjusted_rand_score(yv, lab)})
        contoh.append((nama, Xv, yv, lab))
    return pd.DataFrame(rows), contoh


# =====================================================================
# 3. Pemilihan K dan skenario
# =====================================================================
def _kelas(algo):
    return KMeans if algo == 'K-Means' else BisectingKMeans


def evaluasi(X_eval, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    n_k = len(np.unique(labels[mask]))
    out = {'Jml_Klaster': n_k, 'Noise (%)': 100 * (~mask).mean(), 'Silhouette': np.nan, 'DBI': np.nan, 'CH': np.nan}
    if n_k >= 2:
        out.update(Silhouette=silhouette_score(X_eval[mask], labels[mask]),
                   DBI=davies_bouldin_score(X_eval[mask], labels[mask]),
                   CH=calinski_harabasz_score(X_eval[mask], labels[mask]))
    return out


def seleksi_k(fitur_set, algos, fiturs, k_range, seeds, n_init, X_eval, progres=None):
    hasil, total, langkah = [], len(algos) * len(fiturs) * len(k_range), 0
    for algo in algos:
        for fs in fiturs:
            X = fitur_set[fs]
            for k in k_range:
                sil, dbi, ch, inert, labs = [], [], [], [], []
                for seed in seeds:
                    m = _kelas(algo)(n_clusters=k, random_state=seed, n_init=n_init).fit(X)
                    lab = m.labels_
                    sil.append(silhouette_score(X_eval, lab))
                    dbi.append(davies_bouldin_score(X_eval, lab))
                    ch.append(calinski_harabasz_score(X_eval, lab))
                    inert.append(m.inertia_)
                    labs.append(lab)
                ari = [adjusted_rand_score(a, b) for a, b in combinations(labs, 2)] or [1.0]
                hasil.append({'Skenario': nama_skenario(algo, fs), 'Algoritma': algo, 'Fitur': fs, 'K': k,
                              'Inertia': np.mean(inert), 'Silhouette': np.mean(sil), 'DBI': np.mean(dbi),
                              'CH': np.mean(ch), 'ARI_seed': np.mean(ari)})
                langkah += 1
                if progres:
                    progres(langkah / total, f'Pemilihan K · {nama_skenario(algo, fs)} · K={k}')
    return pd.DataFrame(hasil)


def pilih_k(df_k, metode='komposit'):
    pilih = []
    for s, g in df_k.groupby('Skenario', sort=False):
        if metode == 'silhouette':
            pilih.append(g.loc[g['Silhouette'].idxmax()])
        else:
            rank = (g['Silhouette'].rank(ascending=False) + g['DBI'].rank() +
                    g['CH'].rank(ascending=False) + g['ARI_seed'].rank(ascending=False)) / 4
            pilih.append(g.loc[rank.idxmin()])
    out = pd.DataFrame(pilih).reset_index(drop=True)
    out['K'] = out['K'].astype(int)
    return out


def buat_fit(algo, k=None, rs=42, flasc_mcs=50, plscan_ms=10):
    if algo in ALGO_DENGAN_K:
        def f(X):
            m = _kelas(algo)(n_clusters=k, random_state=rs, n_init=10).fit(X)
            return m.labels_, m
    elif algo == 'Torque Clustering':
        def f(X):
            m = TorqueClusteringPy().fit(X)
            return m.labels_, m
    elif algo == 'FLASC':
        def f(X):
            m = FLASC(min_cluster_size=flasc_mcs).fit(X)
            return np.asarray(m.labels_), m
    else:
        def f(X):
            m = PLSCAN(min_samples=plscan_ms).fit(np.ascontiguousarray(X, dtype=np.float32))
            return np.asarray(m.labels_), m
    return f


def stabilitas_ari(fit_fn, X, labels_full, n_iter=5, frac=0.8, seed=42):
    rng = np.random.default_rng(seed)
    skor = []
    for _ in range(n_iter):
        idx = np.sort(rng.choice(len(X), int(frac * len(X)), replace=False))
        skor.append(adjusted_rand_score(labels_full[idx], fit_fn(X[idx])[0]))
    return float(np.mean(skor))


def jalankan_skenario(kandidat, fitur_set, X_eval, n_iter=5, progres=None):
    """kandidat: dict nama -> {'algo', 'fitur', 'K', 'fit'}"""
    import time
    labels, models, rows = {}, {}, []
    for i, (nama, c) in enumerate(kandidat.items()):
        if progres:
            progres(i / len(kandidat), f'Menjalankan {nama}')
        X = fitur_set[c['fitur']]
        t0 = time.time()
        lab, model = c['fit'](X)
        waktu = time.time() - t0
        ari = stabilitas_ari(c['fit'], X, lab, n_iter=n_iter)
        labels[nama], models[nama] = lab, model
        rows.append({'Skenario': nama, 'Kode': nama.split(' · ')[0], 'Algoritma': c['algo'], 'Fitur': c['fitur'],
                     **evaluasi(X_eval, lab), 'ARI_stabilitas': ari, 'Waktu (detik)': waktu})
    if progres:
        progres(1.0, 'Selesai')
    return pd.DataFrame(rows), labels, models


def bandingkan(df_hasil, maks_noise=20.0):
    cmp = df_hasil.copy()
    cmp['Layak'] = (cmp['Jml_Klaster'] >= 2) & (cmp['Noise (%)'] <= maks_noise)
    rank = pd.DataFrame({'Rank_Silhouette': cmp['Silhouette'].rank(ascending=False),
                         'Rank_DBI': cmp['DBI'].rank(),
                         'Rank_CH': cmp['CH'].rank(ascending=False),
                         'Rank_ARI': cmp['ARI_stabilitas'].rank(ascending=False)})
    cmp = pd.concat([cmp, rank], axis=1)
    cmp['Rank_Rata2'] = rank.mean(axis=1).where(cmp['Layak'])
    cmp = cmp.sort_values(['Layak', 'Rank_Rata2'], ascending=[False, True]).reset_index(drop=True)
    cmp.insert(0, 'Peringkat', [str(i + 1) if l else '–' for i, l in enumerate(cmp['Layak'])])
    return cmp


# =====================================================================
# 4. Segmen, prediksi, data baru
# =====================================================================
def beri_nama_segmen(profil_latih, prof, labels):
    med = profil_latih[FITUR].median()
    nama = {-1: 'Noise'}
    for c in sorted(set(labels) - {-1}):
        m = prof.loc[labels == c, FITUR].median()
        nama[c] = (f"{'Baru' if m['Recency'] <= med['Recency'] else 'Lama'} · "
                   f"{'Sering' if m['Frequency'] >= med['Frequency'] else 'Jarang'} · "
                   f"{'Belanja besar' if m['Monetary'] >= med['Monetary'] else 'Belanja kecil'}")
    return nama


def ringkas_segmen(prof, labels):
    p = prof.assign(Cluster=labels)
    s = p.groupby('Cluster').agg(Jumlah=('CustomerID', 'count'), Median_Recency=('Recency', 'median'),
                                 Median_Frequency=('Frequency', 'median'), Median_Monetary=('Monetary', 'median'),
                                 Median_BasketDepth=('BasketDepth', 'median'), Total=('Monetary', 'sum'))
    s.insert(1, 'Persen_Pelanggan', 100 * s['Jumlah'] / len(p))
    s['Persen_Nilai'] = 100 * s['Total'] / s['Total'].sum()
    return s.drop(columns='Total')


class PrediktorSegmen:
    """K-Means/Bisecting: pusat klaster terdekat. Lainnya: mayoritas 15 tetangga terdekat;
    untuk FLASC/PLSCAN titik yang terlalu jauh diberi label noise (-1)."""

    def __init__(self, algo, fitur, model, X_train, labels_train):
        self.algo, self.fitur, self.kolom = algo, fitur, KOLOM_FITUR[fitur]
        self.model = model if algo in ALGO_DENGAN_K else None
        if self.model is None:
            ok = labels_train != -1
            self.knn = KNeighborsClassifier(n_neighbors=min(15, ok.sum())).fit(X_train[ok], labels_train[ok])
            self.nn = NearestNeighbors(n_neighbors=2).fit(X_train[ok])
            self.batas = np.percentile(self.nn.kneighbors(X_train[ok])[0][:, 1], 99)
            self.boleh_noise = algo in ('FLASC', 'PLSCAN')

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.model is not None:
            return self.model.predict(X)
        lab = self.knn.predict(X)
        if self.boleh_noise:
            lab = np.where(self.nn.kneighbors(X, n_neighbors=1)[0][:, 0] > self.batas, -1, lab)
        return lab


def buat_data_baru(profil, n, seed):
    rng = np.random.default_rng(seed)
    src = profil.iloc[rng.integers(0, len(profil), n)].reset_index(drop=True)
    return pd.DataFrame({
        'CustomerID': [f'BARU-{i + 1:04d}' for i in range(n)],
        'Recency': np.clip(src['Recency'] + rng.integers(-10, 11, n), 1, None).astype(int),
        'Frequency': np.maximum(1, np.round(src['Frequency'] * rng.lognormal(0, 0.15, n))).astype(int),
        'Monetary': (src['Monetary'] * rng.lognormal(0, 0.15, n)).round(2),
        'BasketDepth': np.maximum(1, src['BasketDepth'] * rng.lognormal(0, 0.1, n)).round(2)})


def validasi_data_baru(masuk):
    peta = {str(c).lower().replace(' ', '').replace('_', ''): c for c in masuk.columns}
    hilang = [f for f in FITUR if f.lower() not in peta]
    if hilang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {hilang}. Kolom yang ada: {list(masuk.columns)}")
    baru = pd.DataFrame({f: pd.to_numeric(masuk[peta[f.lower()]], errors='coerce') for f in FITUR})
    baru.insert(0, 'CustomerID', masuk[peta['customerid']].astype(str) if 'customerid' in peta
                else [f'BARU-{i + 1:04d}' for i in range(len(masuk))])
    baru['Baris_Excel'] = np.arange(len(baru)) + 2
    alasan = pd.Series('', index=baru.index)
    for f in FITUR:
        alasan[baru[f].isna()] += f'{f} kosong/bukan angka; '
    alasan[baru['Recency'] < 0] += 'Recency < 0; '
    alasan[baru['Frequency'] < 1] += 'Frequency < 1; '
    alasan[baru['Monetary'] <= 0] += 'Monetary ≤ 0; '
    alasan[baru['BasketDepth'] < 1] += 'BasketDepth < 1; '
    ditolak = baru[alasan != ''].assign(Alasan=alasan[alasan != ''].str.rstrip('; '))
    return baru[alasan == ''].reset_index(drop=True), ditolak[['Baris_Excel', 'CustomerID', 'Alasan']]


def excel_bytes(lembar):
    from openpyxl.styles import Alignment, Font, PatternFill
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as w:
        for nama, d in lembar.items():
            d.to_excel(w, sheet_name=nama, index=False)
            ws = w.sheets[nama]
            for cell in ws[1]:
                cell.font = Font(bold=True, color='FFFFFF')
                cell.fill = PatternFill('solid', fgColor='0E7C86')
                cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            for col in ws.columns:
                panjang = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(12, panjang + 2), 70)
            ws.freeze_panes = 'A2'
    return buf.getvalue()


def template_excel(profil, data):
    rentang = profil[FITUR].describe().loc[['min', '50%', 'max']].T
    petunjuk = pd.DataFrame({
        'Kolom': ['CustomerID'] + FITUR,
        'Arti': ['ID pelanggan (bebas, boleh dikosongkan)', 'Jumlah hari sejak belanja terakhir',
                 'Berapa kali pelanggan belanja (jumlah faktur)', 'Total uang yang dibelanjakan',
                 'Rata-rata jumlah jenis barang berbeda per faktur'],
        'Aturan isi': ['teks', 'angka bulat ≥ 0', 'angka bulat ≥ 1', 'angka > 0', 'angka ≥ 1'],
        'Rentang data latih (min / median / maks)': ['–'] + [
            f"{rentang.loc[f, 'min']:,.2f} / {rentang.loc[f, '50%']:,.2f} / {rentang.loc[f, 'max']:,.2f}" for f in FITUR]})
    cara = pd.DataFrame({'Cara pakai': [
        '1. Edit sheet "Data_Pelanggan": ubah angka, tambah baris, atau hapus baris.',
        '2. Jangan ubah nama kolom di baris paling atas.',
        '3. Baris yang isinya tidak valid akan dilewati dan dilaporkan.',
        '4. Simpan file, lalu upload di aplikasi (menu Segmentasi → Uji data baru).',
        '5. Nilai di luar rentang data latih tetap diproses, tetapi hasilnya kurang bisa dipercaya.']})
    return excel_bytes({'Data_Pelanggan': data, 'Petunjuk': petunjuk, 'Cara_Pakai': cara})


def pca_2d(X_eval, rs=42):
    return PCA(n_components=2, random_state=rs).fit(X_eval)


__all__ = [n for n in dir() if not n.startswith('_')] + ['silhouette_samples']
