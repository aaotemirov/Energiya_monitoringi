"""Ko'p manbali gibrid energiya ta'minoti manbalarining soatlik va kunlik ishlab chiqarishini
ko'p vazifali (multi-task) chuqur o'qitish modellarini parallel o'qitish orqali bashoratlash.

Ma'lumotlar (ochiq):
  UZ — NASA POWER: Navoiy, Toshkent, Nukus, 2015-2024, soatlik (UTC). Ishlab chiqarish fizik
       modellar bilan hisoblanadi: Navoiy PV 100 MWp, Toshkent PV 50 MWp, Nukus shamol 100 MW.

Rejimlar:
  R1 (tarixiy)  — faqat prognoz berilgan paytda ma'lum bo'lgan ma'lumot (t-24 gacha tarix +
                  oldindan hisoblanadigan kalendar va ochiq osmon radiatsiyasi).
  R2 (oracle)   — R1 + nishon vaqtidagi haqiqiy ob-havo (mukammal NWP prognozi — yuqori chegara).
"""
import glob
import os
import time

import numpy as np
import pandas as pd

from . import MALUMOTLAR_DIR, NATIJALAR_DIR

CHIQISH = os.path.join(NATIJALAR_DIR, '02_MTL')
MANBALAR = {'de': ['shamol_quruqlik', 'shamol_dengiz', 'quyosh'], 'uz': ['pv_navoiy', 'pv_toshkent', 'shamol_nukus']}
BOLINMA = {'de': ('2015-01-01', '2017-12-31', '2018-12-31', '2019-12-31'),
           'uz': ('2017-01-01', '2021-12-31', '2022-12-31', '2024-12-31')}
UZ_QUVVAT = {'pv_navoiy': 100.0, 'pv_toshkent': 50.0, 'shamol_nukus': 100.0}
UZ_NUQTA = {'Navoiy': (40.10, 65.38), 'Toshkent': (41.31, 69.28), 'Nukus': (42.46, 59.61)}


# --------------------------------------------------------------------------
# Quyosh geometriyasi (Spencer, 1971) va PV / shamol fizik modellari
# --------------------------------------------------------------------------
def quyosh_geometriyasi(vaqt_utc, kenglik, uzunlik):
    t = vaqt_utc + pd.Timedelta(minutes=30)                      # soatlik o'rtacha — soat o'rtasi
    g = 2 * np.pi / 365 * (t.dayofyear.values - 1 + (t.hour.values - 12) / 24)
    dekl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))                  # daqiqa
    quyosh_vaqti = t.hour.values * 60 + t.minute.values + eot + 4 * uzunlik
    omega = np.radians(quyosh_vaqti / 4 - 180)
    phi = np.radians(kenglik)
    cos_z = np.sin(phi) * np.sin(dekl) + np.cos(phi) * np.cos(dekl) * np.cos(omega)
    e0 = 1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g) + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g)
    return np.clip(cos_z, -1, 1), dekl, omega, e0


def pv_quvvat(ghi, dni, dhi, t_havo, vaqt_utc, kenglik, uzunlik, p_nom, nqht=45.0, gamma=-0.004, eta=0.86, albedo=0.2):
    """Qiyalik = kenglik, janubga qaragan qo'zg'almas PV. Izotrop osmon (Liu-Jordan) transpozitsiyasi,
    NOCT bo'yicha element harorati, quvvatning harorat koeffitsienti."""
    cos_z, dekl, omega, _ = quyosh_geometriyasi(vaqt_utc, kenglik, uzunlik)
    beta = np.radians(kenglik)
    phi = np.radians(kenglik)
    cos_th = np.sin(dekl) * np.sin(phi - beta) + np.cos(dekl) * np.cos(phi - beta) * np.cos(omega)
    poa = dni * np.clip(cos_th, 0, None) * (cos_z > 0) + dhi * (1 + np.cos(beta)) / 2 + ghi * albedo * (1 - np.cos(beta)) / 2
    poa = np.clip(poa, 0, 1400)
    tc = t_havo + (nqht - 20) / 800 * poa
    p = p_nom * poa / 1000 * (1 + gamma * (tc - 25)) * eta
    return np.clip(p, 0, p_nom)


def shamol_quvvat(ws10, ws50, t_havo, ps_kpa, p_nom, balandlik=100.0, v_in=3.0, v_r=12.5, v_out=25.0, eta=0.90):
    """Darajali qonun bilan 50 m dan 100 m ga ekstrapolyatsiya (vaqtga bog'liq siljish ko'rsatkichi),
    havo zichligi tuzatmasi (IEC 61400-12-1) va umumlashgan quvvat egri chizig'i."""
    alfa = np.clip(np.log(np.maximum(ws50, 0.1) / np.maximum(ws10, 0.1)) / np.log(5.0), 0.05, 0.45)
    v = ws50 * (balandlik / 50.0) ** alfa
    rho = ps_kpa * 1000 / (287.05 * (t_havo + 273.15))
    v = v * (rho / 1.225) ** (1 / 3)
    cf = np.where(v < v_in, 0.0, np.where(v < v_r, (v ** 3 - v_in ** 3) / (v_r ** 3 - v_in ** 3), 1.0))
    cf = np.where(v >= v_out, 0.0, cf)
    return p_nom * cf * eta


# --------------------------------------------------------------------------
# Ochiq ma'lumotlarni o'qish
# --------------------------------------------------------------------------
def _nasa(fayllar):
    qism = []
    for f in sorted(fayllar):
        with open(f, encoding='utf-8') as fh:
            skip = next(i for i, line in enumerate(fh) if 'END HEADER' in line) + 1
        qism.append(pd.read_csv(f, skiprows=skip))
    d = pd.concat(qism)
    d.index = pd.to_datetime(dict(year=d.YEAR, month=d.MO, day=d.DY, hour=d.HR))
    d = d.drop(columns=['YEAR', 'MO', 'DY', 'HR']).mask(lambda x: x <= -998)
    d = d[~d.index.duplicated()].sort_index()
    return d.interpolate(limit=6).ffill().bfill()


def ozbekiston():
    n = os.path.join(MALUMOTLAR_DIR, '16_NASA_POWER_Uzbekiston')
    df = pd.DataFrame()
    for nuqta in ('Navoiy', 'Toshkent', 'Nukus'):
        d = _nasa(glob.glob(os.path.join(n, f'{nuqta}_*.csv')))
        d.columns = [f'{c}_{nuqta}' for c in d.columns]
        df = d if df.empty else df.join(d, how='inner')
    df = df.loc['2015-01-01':'2024-12-31 23:00']
    for nuqta, (lat, lon) in UZ_NUQTA.items():
        cz, _, _, _ = quyosh_geometriyasi(df.index, lat, lon)
        df[f'cos_zenit_{nuqta}'] = cz
    g = lambda c, s: df[f'{c}_{s}'].values
    df['pv_navoiy'] = pv_quvvat(g('ALLSKY_SFC_SW_DWN', 'Navoiy'), g('ALLSKY_SFC_SW_DNI', 'Navoiy'), g('ALLSKY_SFC_SW_DIFF', 'Navoiy'),
                                g('T2M', 'Navoiy'), df.index, *UZ_NUQTA['Navoiy'], UZ_QUVVAT['pv_navoiy'])
    df['pv_toshkent'] = pv_quvvat(g('ALLSKY_SFC_SW_DWN', 'Toshkent'), g('ALLSKY_SFC_SW_DNI', 'Toshkent'),
                                  g('ALLSKY_SFC_SW_DIFF', 'Toshkent'), g('T2M', 'Toshkent'), df.index,
                                  *UZ_NUQTA['Toshkent'], UZ_QUVVAT['pv_toshkent'])
    df['shamol_nukus'] = shamol_quvvat(g('WS10M', 'Nukus'), g('WS50M', 'Nukus'), g('T2M', 'Nukus'), g('PS', 'Nukus'),
                                       UZ_QUVVAT['shamol_nukus'])
    for k, v in UZ_QUVVAT.items():
        df[f'quvvat_{k}'] = v
    df['ochiq_osmon'] = df[[c for c in df.columns if c.startswith('CLRSKY_SFC_SW_DWN')]].mean(axis=1)
    return df


def yukla(ds):
    f = os.path.join(CHIQISH, f'_{ds}_soatlik.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    os.makedirs(CHIQISH, exist_ok=True)
    df = ozbekiston()
    df.to_parquet(f)
    return df


# --------------------------------------------------------------------------
# Belgilar: soatlik (sutka oldin, h = 24 soat) va kunlik (keyingi kun, h = 1 kun)
# --------------------------------------------------------------------------
def _kalendar(idx, soatlik=True):
    d = pd.DataFrame(index=idx)
    if soatlik:
        d['soat_sin'], d['soat_cos'] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    d['kun_sin'], d['kun_cos'] = np.sin(2 * np.pi * idx.dayofyear / 365.25), np.cos(2 * np.pi * idx.dayofyear / 365.25)
    d['hafta_kuni'] = idx.dayofweek / 6.0
    return d


def ob_havo_ustunlari(df, ds):
    sk = set(MANBALAR[ds]) | {c for c in df.columns if c.startswith(('quvvat_', 'cos_zenit', 'ochiq_osmon'))}
    return [c for c in df.columns if c not in sk]


def tayyorla(ds, rezolyutsiya='soat', rejim='R1', oyna=None):
    """Ko'p nishonli tayyorlash. Nishonlar — quvvat koeffitsienti (CF = P / P_o'rnatilgan)."""
    df = yukla(ds)
    src = MANBALAR[ds]
    wcol = ob_havo_ustunlari(df, ds)
    if rezolyutsiya == 'kun':
        siljish = pd.Timedelta(hours=5 if ds == 'uz' else 1)        # mahalliy sutka (UZ: UTC+5, DE: CET)
        d = df.copy(); d.index = d.index + siljish
        agg = {c: 'sum' for c in src}
        agg.update({c: 'mean' for c in wcol + [c for c in df.columns if c.startswith('quvvat_')]})
        agg['ochiq_osmon'] = 'sum'
        for c in wcol:
            if c.startswith(('WS', 'rad_', 'ALLSKY', 'CLRSKY')):
                agg[c] = 'mean'
        d = d.resample('D').agg(agg)
        d = d[d.index.normalize() <= pd.Timestamp(BOLINMA[ds][3])]
        for c in src:                                                # kunlik CF = energiya / (24 * quvvat)
            d[f'quvvat_{c}'] = d[f'quvvat_{c}'] * 24
        df, h, oyna, lags = d, 1, oyna or 14, (1, 2, 7)
        known = _kalendar(df.index, False).assign(ochiq_osmon=df['ochiq_osmon'] / df['ochiq_osmon'].max())
    else:
        h, oyna, lags = 24, oyna or 24, (24, 25, 48, 168)
        cz = df[[c for c in df.columns if c.startswith('cos_zenit')]]
        known = _kalendar(df.index).join(cz).assign(ochiq_osmon=df['ochiq_osmon'] / df['ochiq_osmon'].max())
    cap = df[[f'quvvat_{c}' for c in src]].values
    Y = df[src].values / cap                                         # (T, K) quvvat koeffitsienti
    Wx = df[wcol]
    Wx = (Wx - Wx.mean()) / (Wx.std() + 1e-9)

    # Ketma-ketlik qatori j: oldindan ma'lum belgilar (j) + tarix (j-h) [+ R2: ob-havo (j)]
    tarix = np.column_stack([np.roll(Y, h, axis=0), np.roll(Wx.values, h, axis=0)])
    qism = [known.values, tarix]
    if rejim == 'R2':
        qism.append(Wx.values)
    S = np.column_stack(qism).astype(np.float32)
    T = len(df)
    start = h + max(oyna, max(lags))
    idx = np.arange(start, T)
    W = np.stack([S[i - oyna + 1:i + 1] for i in idx])
    # Jadval belgilari (LightGBM): oxirgi qator + qo'shimcha laglar + sirpanuvchi o'rtacha
    tab = [S[idx]]
    for L in lags:
        tab.append(np.roll(Y, L, axis=0)[idx])
    tab.append(np.stack([Y[i - h - oyna + 1:i - h + 1].mean(0) for i in idx]))
    X = np.column_stack(tab).astype(np.float32)
    vaqt = df.index[idx]
    a, b, c, e = (pd.Timestamp(x) for x in BOLINMA[ds])
    kun = vaqt.normalize()
    tr = (kun >= a) & (kun <= b)
    va = (kun > b) & (kun <= c)
    te = (kun > c) & (kun <= e)
    nom_tab = ([f'k:{x}' for x in known.columns] + [f'tarix:{x}' for x in src + list(wcol)]
               + ([f'ob_havo:{x}' for x in wcol] if rejim == 'R2' else [])
               + [f'lag{L}:{s}' for L in lags for s in src] + [f'orta:{s}' for s in src])
    return dict(W=W, X=X, Y=Y[idx].astype(np.float32), cap=cap[idx], vaqt=vaqt, tr=tr, va=va, te=te,
                manbalar=src, gorizont=h, belgi_nomlari=nom_tab, persist=(np.roll(Y, h, axis=0)[idx] * cap[idx]))


# --------------------------------------------------------------------------
# Modellar: STL (har manba alohida) va MTL (umumiy kodlovchi + K ta bosh)
# --------------------------------------------------------------------------
def _model(turi, shakl, K, arx='LSTM'):
    import keras
    from keras import layers as L
    inp = keras.Input(shape=shakl)
    rnn = L.LSTM if arx == 'LSTM' else L.GRU
    if turi == 'STL':
        x = L.Dropout(0.2)(rnn(64)(inp))
        out = L.Dense(1)(L.Dense(32, activation='relu')(x))
    else:                                                           # qattiq parametr almashinuvi (hard sharing)
        x = L.Dropout(0.2)(rnn(64)(inp))
        boshlar = [L.Dense(1, name=f'bosh_{k}')(L.Dense(32, activation='relu', name=f'yashirin_{k}')(x)) for k in range(K)]
        out = L.Concatenate()(boshlar)
    return keras.Model(inp, out)


def oqit(dat, turi='MTL', arx='LSTM', manba=None, seed=42, epochs=40, batch=256, lr=1e-3, warmup=0, dwa=False,
         erta=True, oqimlar=None):
    import keras
    from keras import ops
    keras.utils.set_random_seed(seed)
    t0 = time.perf_counter()
    W, Y = dat['W'], dat['Y']
    tr, va, te = dat['tr'], dat['va'], dat['te']
    f = W.shape[2]
    mu = W[tr].reshape(-1, f).mean(0); sd = W[tr].reshape(-1, f).std(0) + 1e-6
    Xn = ((W - mu) / sd).astype(np.float32)
    ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    Yn = ((Y - ym) / ys).astype(np.float32)
    K = Y.shape[1]
    if turi == 'STL':
        k = dat['manbalar'].index(manba)
        Yn, ym, ys, K = Yn[:, [k]], ym[[k]], ys[[k]], 1
    model = _model(turi, Xn.shape[1:], K, arx)
    vazn = keras.Variable(np.ones(K, dtype='float32'), trainable=False)

    def yoqotish(yt, yp):
        return ops.mean(ops.mean(ops.square(yt - yp), axis=0) * vazn)

    metr = []
    for k in range(K):
        def mk(yt, yp, k=k):
            return ops.mean(ops.square(yt[:, k] - yp[:, k]))
        mk.__name__ = f'mse_{k}'
        metr.append(mk)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=yoqotish, metrics=metr if dwa else [])
    cb = []
    if erta:
        cb.append(keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True))
    if warmup:
        cb.append(keras.callbacks.LearningRateScheduler(lambda e, cur: lr * min(1.0, (e + 1) / warmup)))
    if dwa and K > 1:                                               # Dynamic Weight Average (Liu va b., 2019)
        tarix = []

        class DWA(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                tarix.append([logs[f'mse_{k}'] for k in range(K)])
                if len(tarix) >= 2:
                    r = np.array(tarix[-1]) / (np.array(tarix[-2]) + 1e-9)
                    w = np.exp(r / 2.0)
                    vazn.assign((K * w / w.sum()).astype('float32'))
        cb.append(DWA())
    t1 = time.perf_counter()
    h = model.fit(Xn[tr], Yn[tr], validation_data=(Xn[va], Yn[va]), epochs=epochs, batch_size=batch,
                  shuffle=True, verbose=0, callbacks=cb)
    t2 = time.perf_counter()
    p = model.predict(Xn[te], verbose=0, batch_size=2048) * ys + ym
    t3 = time.perf_counter()
    params = int(model.count_params())
    keras.backend.clear_session()
    return dict(p=p.astype(np.float32), epoxa=len(h.history['loss']), t_oqitish=t2 - t1, t_epoxa=(t2 - t1) / len(h.history['loss']),
                t_inference=t3 - t2, t_jami=t3 - t0, parametrlar=params, val_loss=float(min(h.history['val_loss'])))


def lightgbm_oqit(dat, manba, seed=42, n_jobs=-1):
    from lightgbm import LGBMRegressor
    k = dat['manbalar'].index(manba)
    X, Y = dat['X'], dat['Y'][:, k]
    t0 = time.perf_counter()
    m = LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs, verbose=-1)
    import lightgbm
    m.fit(X[dat['tr']], Y[dat['tr']], eval_set=[(X[dat['va']], Y[dat['va']])],
          callbacks=[lightgbm.early_stopping(100, verbose=False)])
    t1 = time.perf_counter()
    p = m.predict(X[dat['te']])
    return dict(p=p.astype(np.float32), t_jami=time.perf_counter() - t0, t_oqitish=t1 - t0, model=m)


# --------------------------------------------------------------------------
# Parallel ishchilar (oqim byudjeti bilan)
# --------------------------------------------------------------------------
_KESH = {}


def ishchi_init(oqimlar):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
    if oqimlar:
        tf.config.threading.set_intra_op_parallelism_threads(oqimlar)
        tf.config.threading.set_inter_op_parallelism_threads(1)


def _dat(ds, rez, rejim):
    k = (ds, rez, rejim)
    if k not in _KESH:
        f = os.path.join(CHIQISH, f'_{ds}_{rez}_{rejim}.npz')
        d = np.load(f, allow_pickle=True)
        _KESH[k] = {x: d[x] for x in d.files}
        _KESH[k]['manbalar'] = list(_KESH[k]['manbalar'])
        _KESH[k]['vaqt'] = pd.DatetimeIndex(_KESH[k]['vaqt'])
    return _KESH[k]


def saqla_npz(ds, rez, rejim):
    os.makedirs(CHIQISH, exist_ok=True)
    d = tayyorla(ds, rez, rejim)
    f = os.path.join(CHIQISH, f'_{ds}_{rez}_{rejim}.npz')
    np.savez(f, **{k: (np.array(v, dtype=object) if k in ('manbalar', 'belgi_nomlari') else
                       (np.asarray(v).astype('datetime64[ns]') if k == 'vaqt' else v)) for k, v in d.items()})
    return d


def vazifa(spec):
    """spec: dict(ds, rez, rejim, turi, arx, manba, seed, epochs, batch, lr, warmup, dwa, erta)."""
    s = dict(spec)
    dat = _dat(s.pop('ds'), s.pop('rez'), s.pop('rejim'))
    t0 = time.time()
    if s.get('turi') == 'LGBM':
        r = lightgbm_oqit(dat, s['manba'], s.get('seed', 42), n_jobs=s.get('n_jobs', -1))
        r.pop('model')
    else:
        r = oqit(dat, turi=s['turi'], arx=s.get('arx', 'LSTM'), manba=s.get('manba'), seed=s.get('seed', 42),
                 epochs=s.get('epochs', 40), batch=s.get('batch', 256), lr=s.get('lr', 1e-3),
                 warmup=s.get('warmup', 0), dwa=s.get('dwa', False), erta=s.get('erta', True))
    r.update(spec)
    r['pid'], r['boshlash'], r['tugash'] = os.getpid(), t0, time.time()
    return r
