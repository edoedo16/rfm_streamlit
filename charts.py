"""Grafik Plotly untuk aplikasi."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Palet kategori (urutan tetap). Slot 1–3 lolos uji semua-pasangan untuk scatter.
PALET = ['#008f99', '#f47230', '#6a4ce2', '#f2a600', '#ee7fac', '#008a17', '#257de0', '#ec4647']
NOISE = '#b8c0c5'
TEKS, TEKS2 = '#1f3b3d', '#5f7274'
GRID = '#e6ecec'
BRAND = '#0e7c86'
NETRAL = '#c9d2d5'
NETRAL_MUDA = '#e7ecee'
TEAL_RAMP = ['#e6f3f4', '#b5dcdf', '#7cc0c5', '#3f9ea6', '#0e7c86', '#0a5960']
KONFIG = {'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']}


def warna(c):
    return NOISE if c == -1 else PALET[int(c) % len(PALET)]


def gaya(fig, judul=None, tinggi=380, legend=True, **kw):
    fig.update_layout(
        title=dict(text=f'<b>{judul}</b>' if judul else None, font=dict(size=15, color=TEKS), x=0, xanchor='left'),
        height=tinggi, paper_bgcolor='white', plot_bgcolor='white', separators=',.',
        font=dict(family='Source Sans Pro, Segoe UI, sans-serif', size=13, color=TEKS),
        margin=dict(l=10, r=20, t=50 if judul else 15, b=10), showlegend=legend,
        legend=dict(orientation='h', yanchor='top', y=-0.16, xanchor='left', x=0, font=dict(size=12),
                    bgcolor='rgba(0,0,0,0)'),
        hoverlabel=dict(bgcolor='white', font_size=13, bordercolor=GRID), **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor='#b9c6c7', ticks='', title_font=dict(color=TEKS2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor='#b9c6c7', ticks='', title_font=dict(color=TEKS2))
    return fig


# ---------------------------------------------------------------- Dataset & preprocessing
def tren_bulanan(df_raw):
    s = df_raw.set_index('InvoiceDate').resample('MS')['InvoiceNo'].nunique()
    fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode='lines+markers', line=dict(color=BRAND, width=2),
                               marker=dict(size=8, color=BRAND, line=dict(color='white', width=2)),
                               fill='tozeroy', fillcolor='rgba(14,124,134,0.08)',
                               hovertemplate='%{x|%B %Y}<br><b>%{y:,} faktur</b><extra></extra>'))
    fig.update_xaxes(dtick='M2', tickformat='%b<br>%Y')
    return gaya(fig, 'Jumlah faktur per bulan', 330, legend=False)


def top_negara(df_raw, n=8):
    s = (df_raw['Country'].value_counts(normalize=True).head(n) * 100)[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation='h', marker_color=BRAND,
                           text=[f'{v:.1f}%'.replace('.', ',') for v in s.values], textposition='outside',
                           cliponaxis=False, hovertemplate='%{y}: %{x:.2f}%<extra></extra>'))
    fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, s.max() * 1.18])
    return gaya(fig, f'{n} negara teratas (% baris)', 330, legend=False)


def corong(log):
    fig = go.Figure(go.Funnel(y=log['Tahap'], x=log['Jumlah_Baris'], texttemplate='%{value:,.0f}<br>%{percentInitial:.1%}',
                              marker=dict(color=[NETRAL] + [BRAND] * (len(log) - 1)),
                              connector=dict(line=dict(color=GRID)),
                              hovertemplate='%{y}<br><b>%{x:,} baris</b><extra></extra>'))
    return gaya(fig, 'Sisa baris setelah tiap tahap', 360, legend=False)


def masalah(sebelum, sesudah):
    fig = go.Figure()
    for nama, s, c in [('Sebelum', sebelum, PALET[1]), ('Sesudah', sesudah, BRAND)]:
        fig.add_bar(y=s.index, x=s.values, name=nama, orientation='h', marker_color=c,
                    text=[f'{v:,}'.replace(',', '.') for v in s.values], textposition='outside', cliponaxis=False,
                    hovertemplate=f'{nama} · %{{y}}: %{{x:,}}<extra></extra>')
    fig.update_layout(barmode='group', bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(autorange='reversed')
    fig.update_xaxes(range=[0, sebelum.max() * 1.25 if sebelum.max() else 1])
    return gaya(fig, 'Baris bermasalah: sebelum vs sesudah', 360)


def histogram(data, judul, warna_=BRAND, tinggi=250):
    fig = go.Figure(go.Histogram(x=data, nbinsx=40, marker=dict(color=warna_, line=dict(color='white', width=1)),
                                 hovertemplate='%{x}<br>%{y:,} pelanggan<extra></extra>'))
    fig.update_yaxes(title='pelanggan')
    return gaya(fig, judul, tinggi, legend=False, bargap=0.02)


def korelasi(corr):
    skala = [[0, '#d1495b'], [0.5, '#eef1f1'], [1, '#257de0']]
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale=skala,
                               texttemplate='%{z:.2f}', textfont=dict(size=14),
                               hovertemplate='%{y} × %{x}: %{z:.2f}<extra></extra>', xgap=3, ygap=3,
                               colorbar=dict(thickness=12, outlinewidth=0)))
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(showgrid=False)
    return gaya(fig, 'Korelasi antar-fitur (setelah skala 0–1)', 380, legend=False)


# ---------------------------------------------------------------- Eksperimen
def metrik_k(df_k, k_pilih, metrik, judul):
    fig = go.Figure()
    for i, (s, g) in enumerate(df_k.groupby('Skenario', sort=False)):
        c = PALET[i % len(PALET)]
        fig.add_scatter(x=g['K'], y=g[metrik], mode='lines+markers', name=s, line=dict(color=c, width=2),
                        marker=dict(size=8, color=c, line=dict(color='white', width=1.5)),
                        hovertemplate=f'{s}<br>K=%{{x}} · {metrik}: %{{y:.4f}}<extra></extra>')
        kt = k_pilih.loc[k_pilih['Skenario'] == s, 'K']
        if len(kt):
            kt = int(kt.iloc[0])
            fig.add_scatter(x=[kt], y=g.loc[g['K'] == kt, metrik], mode='markers', showlegend=False,
                            marker=dict(symbol='star', size=20, color=c, line=dict(color=TEKS, width=1.2)),
                            hovertemplate=f'K terpilih {s}: {kt}<extra></extra>')
    fig.update_xaxes(title='Jumlah klaster (K)', dtick=1)
    fig.update_layout(legend=dict(y=-0.22))
    return gaya(fig, judul, 430, legend=True)


def silhouette(s, labels, judul, nama=None):
    fig = go.Figure()
    y0, jarak = 0, max(10, len(labels) // 80)
    for c in np.unique(labels):
        v = np.sort(s[labels == c])
        y = np.arange(y0, y0 + len(v))
        lbl = f'C{c}' + (f' · {nama[c]}' if nama and c in nama else '')
        fig.add_scatter(x=v, y=y, fill='tozerox', mode='lines', line=dict(color=warna(c), width=0.5),
                        fillcolor=warna(c), name=lbl, hoverinfo='skip')
        fig.add_annotation(x=0.02, y=y0 + len(v) / 2, text=f'<b>C{c}</b> ({len(v):,})'.replace(',', '.'),
                           showarrow=False, xanchor='left', font=dict(size=12, color='white'))
        y0 += len(v) + jarak
    fig.add_vline(x=float(s.mean()), line=dict(color=TEKS, dash='dash', width=1.5),
                  annotation_text=f'rata-rata {s.mean():.3f}'.replace('.', ','), annotation_position='top')
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_xaxes(title='nilai silhouette', range=[min(-0.2, float(s.min()) - 0.05), 1])
    return gaya(fig, judul, 360, legend=False)


def sebaran_pca(P, labels, nama, judul, tinggi=430, ukuran=5):
    fig = go.Figure()
    for c in sorted(set(labels), key=lambda v: (v != -1, v)):
        m = labels == c
        fig.add_scatter(x=P[m, 0], y=P[m, 1], mode='markers', name=f'{nama.get(c, f"C{c}")} ({m.sum():,})'.replace(',', '.'),
                          marker=dict(size=ukuran, color=warna(c), opacity=0.75 if c != -1 else 0.5),
                          hovertemplate=f'{nama.get(c, c)}<extra></extra>')
    fig.update_xaxes(showticklabels=False, title='PCA 1', showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, title='PCA 2', showgrid=False, zeroline=False)
    return gaya(fig, judul, tinggi)


def batang_metrik(cmp, metrik, judul, terbaik, fmt='.3f', batas=None):
    d = cmp.sort_values('Kode', ascending=False)
    warna_ = [BRAND if s == terbaik else (NETRAL if l else NETRAL_MUDA) for s, l in zip(d['Skenario'], d['Layak'])]
    teks = [('–' if pd.isna(v) else format(v, fmt).replace(',', '#').replace('.', ',').replace('#', '.'))
            for v in d[metrik]]
    fig = go.Figure(go.Bar(x=d[metrik], y=d['Skenario'], orientation='h', marker_color=warna_, text=teks,
                           textposition='outside', cliponaxis=False,
                           hovertemplate='%{y}<br>' + metrik + ': %{x}<extra></extra>'))
    if batas is not None:
        fig.add_vline(x=batas, line=dict(color='#d1495b', dash='dash'),
                      annotation_text=f'batas {batas:g}%', annotation_font_color='#d1495b')
    mx = np.nanmax(d[metrik].to_numpy(dtype=float)) if d[metrik].notna().any() else 1
    fig.update_xaxes(range=[0, max(mx, batas or 0) * 1.22])
    fig.update_yaxes(showgrid=False)
    return gaya(fig, judul, 60 + 34 * len(d), legend=False, bargap=0.35)


def heatmap_peringkat(cmp):
    d = cmp.set_index('Skenario')[['Rank_Silhouette', 'Rank_DBI', 'Rank_CH', 'Rank_ARI']]
    d.columns = ['Silhouette', 'DBI', 'CH', 'ARI']
    n = len(d)
    skala = [[i / (len(TEAL_RAMP) - 1), c] for i, c in enumerate(TEAL_RAMP[::-1])]
    fig = go.Figure(go.Heatmap(z=d.values, x=d.columns, y=d.index, colorscale=skala, zmin=1, zmax=max(n, 2),
                               text=d.values, texttemplate='%{text:.0f}', textfont=dict(size=13),
                               xgap=3, ygap=3, hovertemplate='%{y}<br>%{x}: peringkat %{z:.0f}<extra></extra>',
                               colorbar=dict(title='peringkat', thickness=12, outlinewidth=0)))
    fig.update_yaxes(autorange='reversed', showgrid=False)
    fig.update_xaxes(side='top', showgrid=False)
    return gaya(fig, 'Peringkat per metrik (1 = terbaik)', 70 + 36 * n, legend=False)


def rfm_vs_rfmb(df_hasil, metrik, judul):
    fig = go.Figure()
    for fs, c in [('RFM', PALET[0]), ('RFM-B', PALET[1])]:
        d = df_hasil[df_hasil['Fitur'] == fs]
        fig.add_bar(x=d['Algoritma'], y=d[metrik], name=fs, marker_color=c,
                    hovertemplate=f'{fs} · %{{x}}<br>{metrik}: %{{y:.4f}}<extra></extra>')
    fig.update_layout(barmode='group', bargap=0.35, bargroupgap=0.06)
    return gaya(fig, judul, 320)


# ---------------------------------------------------------------- Segmentasi
def komposisi(ring, nama):
    fig = go.Figure()
    for c, r in ring.iterrows():
        fig.add_bar(y=['Nilai belanja', 'Jumlah pelanggan'], x=[r['Persen_Nilai'], r['Persen_Pelanggan']],
                    name=f'C{c} · {nama.get(c, "")}', orientation='h', marker=dict(color=warna(c), line=dict(color='white', width=2)),
                    text=[f'{r["Persen_Nilai"]:.1f}%'.replace('.', ','), f'{r["Persen_Pelanggan"]:.1f}%'.replace('.', ',')],
                    textposition='inside', insidetextanchor='middle', textfont=dict(color='white', size=14),
                    hovertemplate=f'C{c} · %{{y}}: %{{x:.2f}}%<extra></extra>')
    fig.update_layout(barmode='stack')
    fig.update_xaxes(range=[0, 100], ticksuffix='%')
    fig.update_yaxes(showgrid=False)
    return gaya(fig, 'Porsi pelanggan vs porsi nilai belanja', 260)


def snake(df_scaled, labels, nama):
    nm = {'R': 'Recency', 'F': 'Frequency', 'M': 'Monetary', 'B': 'BasketDepth'}
    rata = df_scaled.rename(columns=nm).assign(Cluster=labels).groupby('Cluster').mean()
    fig = go.Figure()
    for c, row in rata.iterrows():
        fig.add_scatter(x=row.index, y=row.values, mode='lines+markers', name=f'C{c} · {nama.get(c, "")}',
                        line=dict(color=warna(c), width=2.5), marker=dict(size=10, line=dict(color='white', width=2)),
                        hovertemplate=f'C{c} · %{{x}}: %{{y:.3f}}<extra></extra>')
    fig.update_yaxes(range=[0, 1], title='rata-rata (skala 0–1)')
    return gaya(fig, 'Rata-rata fitur per segmen', 360)


def kotak(prof, labels, fitur, nama):
    fig = go.Figure()
    for c in sorted(set(labels)):
        m = labels == c
        fig.add_box(y=prof.loc[m, fitur], name=f'C{c}', marker=dict(color=warna(c), size=3), line=dict(width=1.5),
                    fillcolor=warna(c), opacity=0.85, boxpoints='outliers',
                    hovertemplate=f'C{c} · {nama.get(c, "")}<br>%{{y:,.2f}}<extra></extra>')
    if fitur != 'Recency':
        fig.update_yaxes(type='log')
    return gaya(fig, fitur + (' (skala log)' if fitur != 'Recency' else ' (hari)'), 300, legend=False)


def peta_3d(df_scaled, prof, labels, nama, judul, ukuran=2.5):
    fig = go.Figure()
    for c in sorted(set(labels), key=lambda v: (v != -1, v)):
        m = np.asarray(labels) == c
        p = prof.loc[m]
        fig.add_scatter3d(x=df_scaled.loc[m, 'R'], y=df_scaled.loc[m, 'F'], z=df_scaled.loc[m, 'M'], mode='markers',
                          name=f'C{c} · {nama.get(c, "")}' if c != -1 else 'Noise',
                          marker=dict(size=ukuran, color=warna(c), opacity=0.7),
                          customdata=np.c_[p['CustomerID'], p['Recency'], p['Frequency'], p['Monetary']],
                          hovertemplate='ID %{customdata[0]}<br>Recency %{customdata[1]} hari<br>'
                                        'Frequency %{customdata[2]}<br>Monetary %{customdata[3]:,.2f}<extra></extra>')
    ax = dict(backgroundcolor='white', gridcolor=GRID, range=[-0.05, 1.05])
    fig.update_layout(scene=dict(xaxis_title='Recency (0–1)', yaxis_title='Frequency (0–1)', zaxis_title='Monetary (0–1)',
                                 xaxis=ax, yaxis=ax, zaxis=ax))
    return gaya(fig, judul, 560)


def posisi_baru(P, P_baru, lab_baru, nama, judul='Posisi pelanggan baru di antara pelanggan lama'):
    lo, hi = P.min(axis=0), P.max(axis=0)
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    Pg = np.clip(P_baru, lo, hi)
    keluar = ((P_baru < lo) | (P_baru > hi)).any(axis=1)
    fig = go.Figure()
    fig.add_scatter(x=P[:, 0], y=P[:, 1], mode='markers', name='Pelanggan lama',
                      marker=dict(size=4, color='#dde3e4'), hoverinfo='skip')
    for c in sorted(set(lab_baru)):
        m = (lab_baru == c) & ~keluar
        fig.add_scatter(x=Pg[m, 0], y=Pg[m, 1], mode='markers', name=f'C{c} · {nama.get(c, "")} ({(lab_baru == c).sum()})',
                          marker=dict(size=8, color=warna(c), line=dict(color='white', width=1)),
                          hovertemplate=f'C{c}<extra></extra>')
    if keluar.any():
        fig.add_scatter(x=Pg[keluar, 0], y=Pg[keluar, 1], mode='markers', name=f'Nilai ekstrem, di tepi ({keluar.sum()})',
                        marker=dict(symbol='x', size=12, color=[warna(c) for c in lab_baru[keluar]],
                                    line=dict(color=TEKS, width=1)))
    fig.update_xaxes(range=[lo[0], hi[0]], showticklabels=False, showgrid=False, zeroline=False, title='PCA 1')
    fig.update_yaxes(range=[lo[1], hi[1]], showticklabels=False, showgrid=False, zeroline=False, title='PCA 2')
    return gaya(fig, judul, 440)


def proporsi(lab_latih, lab_baru, nama):
    a = pd.Series(lab_latih).value_counts(normalize=True) * 100
    b = pd.Series(lab_baru).value_counts(normalize=True) * 100
    idx = sorted(set(a.index) | set(b.index))
    x = [f'C{c}' for c in idx]
    fig = go.Figure()
    fig.add_bar(x=x, y=[a.get(c, 0) for c in idx], name='Data latih', marker_color=NETRAL,
                text=[f'{a.get(c, 0):.1f}%'.replace('.', ',') for c in idx], textposition='outside', cliponaxis=False)
    fig.add_bar(x=x, y=[b.get(c, 0) for c in idx], name='Data baru', marker_color=[warna(c) for c in idx],
                text=[f'{b.get(c, 0):.1f}%'.replace('.', ',') for c in idx], textposition='outside', cliponaxis=False)
    fig.update_layout(barmode='group', bargap=0.35, bargroupgap=0.06)
    fig.update_yaxes(ticksuffix='%', range=[0, max(a.max(), b.max()) * 1.2])
    return gaya(fig, 'Proporsi segmen: latih (abu-abu) vs baru (warna)', 400)


def satu_vs_segmen(xs, df_scaled, labels, nama):
    nm = {'R': 'Recency', 'F': 'Frequency', 'M': 'Monetary', 'B': 'BasketDepth'}
    rata = df_scaled.rename(columns=nm).assign(Cluster=labels).groupby('Cluster').mean()
    fig = go.Figure()
    for c, row in rata.iterrows():
        fig.add_scatter(x=row.index, y=row.values, mode='lines+markers', name=f'Rata-rata C{c}',
                        line=dict(color=warna(c), width=2, dash='dot'), marker=dict(size=8))
    v = xs.rename(columns=nm).iloc[0]
    fig.add_scatter(x=list(rata.columns), y=[v[k] for k in rata.columns], mode='lines+markers', name='Pelanggan ini',
                    line=dict(color=TEKS, width=3), marker=dict(symbol='star', size=16, color=TEKS))
    fig.update_yaxes(title='skala 0–1')
    return gaya(fig, 'Pelanggan ini vs rata-rata tiap segmen', 380)
