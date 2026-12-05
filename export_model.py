"""Latih model Aeris dan ekspor ke model.js untuk dipakai index.html.

Jalankan dari folder proyek:
    python export_model.py
    python export_model.py Dataset/nama_file_lain.xlsx

Dua set model dilatih dengan pembagian data yang sama:
  - "f6"  : 6 polutan per jam (sama dengan laporan).
  - "f8"  : 6 polutan per jam + rata-rata 24 jam PM2.5 dan PM10.
Label kategori_aqi berasal dari US AQI Open-Meteo, yang dihitung dari rata-rata
24 jam PM2.5/PM10. Karena itu fitur rata-rata 24 jam membantu model.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

SRC = sys.argv[1] if len(sys.argv) > 1 else 'Dataset/Dataset_Kualitas_Udara_Pekanbaru_Berlabel.xlsx'
df = pd.read_excel(SRC) if SRC.endswith(('.xlsx', '.xls')) else pd.read_csv(SRC)
df['waktu'] = pd.to_datetime(df['waktu'])
df = df.sort_values('waktu').reset_index(drop=True)

# ---------- fitur rata-rata bergerak (jendela (t-24 jam, t], sama dengan di web) ----------
s = df.set_index('waktu')
for c in ['pm2_5', 'pm10']:
    df[c + '_24'] = s[c].rolling('24h', min_periods=1).mean().round(3).values
for c in ['o3', 'co']:
    df[c + '_8'] = s[c].rolling('8h', min_periods=1).mean().round(3).values

F6 = ['pm10', 'pm2_5', 'co', 'no2', 'so2', 'o3']
F8 = F6 + ['pm2_5_24', 'pm10_24']

le = LabelEncoder()
y = le.fit_transform(df.kategori_aqi)
names = list(le.classes_)          # urutan alfabet: STS, Sedang, TS, TSKS
STS = names.index('Sangat Tidak Sehat')

# ---------- rumus US AQI (EPA, breakpoint PM2.5 2024) sebagai pembanding ----------
# Batas atas tiap rentang dibuat bersambung; sama persis dengan fungsi usAqi() di web.
BP = {
    'pm2_5': [(0, 9.0, 0, 50), (9.0, 35.4, 51, 100), (35.4, 55.4, 101, 150), (55.4, 125.4, 151, 200), (125.4, 225.4, 201, 300), (225.4, 325.4, 301, 500)],
    'pm10': [(0, 54, 0, 50), (54, 154, 51, 100), (154, 254, 101, 150), (254, 354, 151, 200), (354, 424, 201, 300), (424, 604, 301, 500)],
    'o3': [(0, 54, 0, 50), (54, 70, 51, 100), (70, 85, 101, 150), (85, 105, 151, 200), (105, 200, 201, 300)],       # ppb, 8 jam
    'co': [(0, 4.4, 0, 50), (4.4, 9.4, 51, 100), (9.4, 12.4, 101, 150), (12.4, 15.4, 151, 200), (15.4, 30.4, 201, 300)],  # ppm, 8 jam
    'no2': [(0, 53, 0, 50), (53, 100, 51, 100), (100, 360, 101, 150), (360, 649, 151, 200), (649, 1249, 201, 300)],  # ppb, 1 jam
    'so2': [(0, 35, 0, 50), (35, 75, 51, 100), (75, 185, 101, 150), (185, 304, 151, 200), (304, 604, 201, 300)],     # ppb, 1 jam
}
CONV = {'o3': 0.5094, 'co': 0.000873, 'no2': 0.5314, 'so2': 0.3816}  # µg/m³ -> ppb (CO -> ppm), 25 °C


def sub_index(c, bp):
    c = max(float(c), 0.0)
    for lo, hi, il, ih in bp:
        if c <= hi:
            return il + (ih - il) / (hi - lo) * (max(c, lo) - lo)
    return 500.0


def us_aqi(pm25, pm10, o3, co, no2, so2):
    # pembulatan setengah ke atas (sama dengan Math.round di JavaScript)
    return int(np.floor(0.5 + max(sub_index(pm25, BP['pm2_5']), sub_index(pm10, BP['pm10']), sub_index(o3 * CONV['o3'], BP['o3']),
                     sub_index(co * CONV['co'], BP['co']), sub_index(no2 * CONV['no2'], BP['no2']), sub_index(so2 * CONV['so2'], BP['so2']))))


def aqi_class(a):
    # Kelas di luar 4 kategori data (Baik/Berbahaya) dipetakan ke -1 agar dihitung salah.
    if a <= 50: return -1
    if a <= 100: return names.index('Sedang')
    if a <= 150: return names.index('Tidak Sehat Kelompok Sensitif')
    if a <= 200: return names.index('Tidak Sehat')
    if a <= 300: return STS
    return -1


df['aqi_jam'] = [us_aqi(r.pm2_5, r.pm10, r.o3, r.co, r.no2, r.so2) for r in df.itertuples()]
df['aqi_24'] = [us_aqi(r.pm2_5_24, r.pm10_24, r.o3_8, r.co_8, r.no2, r.so2) for r in df.itertuples()]
rule_jam = np.array([aqi_class(a) for a in df.aqi_jam])
rule_24 = np.array([aqi_class(a) for a in df.aqi_24])


# ---------- model ----------
def make(name):
    if name == 'KNN':
        return KNeighborsClassifier(n_neighbors=5, metric='euclidean', weights='distance')
    if name == 'SVM':
        return SVC(kernel='rbf', C=100, gamma='scale', class_weight='balanced')
    return GaussianNB(var_smoothing=1e-9)


MODS = ['KNN', 'SVM', 'Naive Bayes']


def metrics(yt, yp):
    present = sorted(set(yt))
    return dict(acc=float(accuracy_score(yt, yp)),
                f1=float(f1_score(yt, yp, labels=present, average='macro', zero_division=0)),
                rec=float(recall_score(yt, yp, labels=[STS], average=None, zero_division=0)[0]) if STS in present else None)


idx = np.arange(len(df))
itr, ite = train_test_split(idx, test_size=.2, stratify=y, random_state=42)
ntime = int(len(df) * .8)
SEEDS = [1, 7, 21, 42, 99]
r = lambda a, n: np.round(a, n).tolist()

sets, report = {}, {}
for key, F in [('f6', F6), ('f8', F8)]:
    X = df[F].values
    sc = StandardScaler().fit(X[itr])
    A, B = sc.transform(X[itr]), sc.transform(X[ite])
    fit = {n: make(n).fit(A, y[itr]) for n in MODS}
    P = {n: fit[n].predict(B) for n in MODS}
    svm, nb = fit['SVM'], fit['Naive Bayes']
    # kestabilan: 5 pembagian acak dengan seed berbeda (sama dengan notebook)
    cv = {n: dict(f1=[], rec=[]) for n in MODS}
    for seed in SEEDS:
        a, b = train_test_split(idx, test_size=.2, stratify=y, random_state=seed)
        s2 = StandardScaler().fit(X[a])
        for n in MODS:
            p = make(n).fit(s2.transform(X[a]), y[a]).predict(s2.transform(X[b]))
            m = metrics(y[b], p); cv[n]['f1'].append(m['f1']); cv[n]['rec'].append(m['rec'])
    # uji waktu
    s3 = StandardScaler().fit(X[:ntime])
    tm = {n: metrics(y[ntime:], make(n).fit(s3.transform(X[:ntime]), y[:ntime]).predict(s3.transform(X[ntime:]))) for n in MODS}
    sets[key] = dict(
        feat=F, mean=r(sc.mean_, 6), scale=r(sc.scale_, 6),
        train=dict(X=X[itr].tolist(), y=y[itr].tolist()),
        svm=dict(gamma=float(svm._gamma), sv=r(svm.support_vectors_, 6), dual=r(svm.dual_coef_, 6),
                 b=r(svm.intercept_, 6), nsv=svm.n_support_.tolist()),
        nb=dict(prior=r(nb.class_prior_, 8), theta=r(nb.theta_, 6), var=r(nb.var_, 8)),
        met={n: metrics(y[ite], P[n]) for n in MODS},
        cv={n: dict(f1=[float(np.mean(v['f1'])), float(np.std(v['f1']))], rec=[float(np.mean(v['rec'])), float(np.std(v['rec']))]) for n, v in cv.items()},
        time=tm,
        pred={n: P[n].tolist() for n in MODS},
    )
    report[key] = {n: (round(sets[key]['met'][n]['acc'], 4), round(sets[key]['met'][n]['f1'], 4), round(tm[n]['acc'], 4), round(tm[n]['f1'], 4)) for n in MODS}

rules = dict(
    jam=dict(met=metrics(y[ite], rule_jam[ite]), time=metrics(y[ntime:], rule_jam[ntime:]), pred=rule_jam[ite].tolist()),
    h24=dict(met=metrics(y[ite], rule_24[ite]), time=metrics(y[ntime:], rule_24[ntime:]), pred=rule_24[ite].tolist()),
)
maj = int(np.bincount(y[itr]).argmax())
baseline = metrics(y[ite], np.full(len(ite), maj))

# Data contoh = data uji (urut waktu), lengkap dengan rata-rata 24 jam dari deret penuh.
ite_sorted = np.sort(ite)
order = {v: i for i, v in enumerate(ite)}
perm = [order[v] for v in ite_sorted]
val = dict(
    t=df.waktu.iloc[ite_sorted].dt.strftime('%Y-%m-%d %H:%M').tolist(),
    X=df.loc[ite_sorted, F6].values.tolist(),
    X24=df.loc[ite_sorted, ['pm2_5_24', 'pm10_24']].values.tolist(),
    G8=df.loc[ite_sorted, ['o3_8', 'co_8']].values.tolist(),
    y=y[ite_sorted].tolist(),
    aqi=df.us_aqi.iloc[ite_sorted].tolist(),
)
for key in sets:
    sets[key]['pred'] = {n: [sets[key]['pred'][n][i] for i in perm] for n in MODS}
for key in rules:
    rules[key]['pred'] = [rules[key]['pred'][i] for i in perm]

# contoh input manual: baris uji yang paling dekat median tiap kelas
pre = []
Xte = df.loc[ite, F6]
for k, nm in enumerate(names):
    sub = Xte[y[ite] == k]
    i = ((sub - sub.median()).abs() / Xte.std()).sum(axis=1).idxmin()
    pre.append(dict(kelas=nm, v=[float(df.loc[i, f]) for f in F6], v24=[float(df.loc[i, 'pm2_5_24']), float(df.loc[i, 'pm10_24'])]))

out = dict(
    names=names, sets=sets, rules=rules, baseline=baseline, val=val, preset=pre,
    counts={n: int((y == k).sum()) for k, n in enumerate(names)},
    info=dict(rows=int(len(df)), start=df.waktu.min().strftime('%Y-%m-%d'), end=df.waktu.max().strftime('%Y-%m-%d'),
              test=int(len(ite)), timeTest=int(len(df) - ntime),
              timeHasSTS=bool((y[ntime:] == STS).any()),
              ruleMatchAll=float((rule_24 == y).mean())),
)
with open('model.js', 'w', encoding='utf-8') as f:
    f.write('// Dibuat otomatis oleh export_model.py. Jangan diedit manual.\nwindow.M = ')
    json.dump(out, f, separators=(',', ':'))
    f.write(';\n')

print('Akurasi/F1 acak | akurasi/F1 uji waktu')
for key, v in report.items():
    print(key, v)
print('rumus per jam', rules['jam']['met'], '\nrumus 24 jam', rules['h24']['met'])
print('baseline kelas terbanyak', baseline)
