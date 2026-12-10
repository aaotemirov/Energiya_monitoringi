"""Uzbekistan-only experiments for the revised MTL article.

Data: NASA POWER hourly (UTC) at Navoi, Tashkent, Nukus, 2015-2024; virtual plants reconstructed with physical
models (PV Navoi 100 MWp, PV Tashkent 50 MWp, wind Nukus 100 MW).  Day-ahead NWP (Open-Meteo previous-runs,
lead 24 h) from 2024-02-16 for regime R3; PVGIS-ERA5 hourly PV for independent validation.

Fixes relative to tizim/mtl.py:
  * split is configurable (main: train 2015-2021, validation 2022, test 2023-2024; rolling folds);
  * weather standardisation uses training-period statistics only (no test leakage);
  * input groups can be switched on/off (ablation); window length configurable;
  * regimes R1 (issue-time data), R2 (observed target-time weather), R3 (real day-ahead NWP in the test rows),
    R4 (R2 + Gaussian noise with the NWP error statistics);
  * per-task training/validation losses, DWA weight history and best epoch are logged;
  * extra models: TCN, Transformer encoder, XGBoost, quantile MTL.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from . import MALUMOTLAR_DIR, NATIJALAR_DIR
from . import mtl

CHIQISH = os.path.join(NATIJALAR_DIR, '03_UZ')
SRC = ['pv_navoiy', 'pv_toshkent', 'shamol_nukus']
NUQTA = {'Navoiy': (40.10, 65.38), 'Toshkent': (41.31, 69.28), 'Nukus': (42.46, 59.61)}
SPLIT_MAIN = ('2015-01-01', '2021-12-31', '2022-12-31', '2024-12-31')
FOLDS = {'F1': ('2015-01-01', '2019-12-31', '2020-12-31', '2021-12-31'),
         'F2': ('2015-01-01', '2020-12-31', '2021-12-31', '2022-12-31'),
         'F3': SPLIT_MAIN}
GROUPS_ALL = ('calendar', 'solar', 'genhist', 'wxhist', 'wxtarget')
R3_START = '2024-02-16'


def soatlik():
    """Hourly Uzbek dataset (cached).  Same reconstruction as the previous version."""
    os.makedirs(CHIQISH, exist_ok=True)
    f = os.path.join(CHIQISH, '_uz_soatlik.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    old = os.path.join(mtl.CHIQISH, '_uz_soatlik.parquet')
    df = pd.read_parquet(old) if os.path.exists(old) else mtl.ozbekiston()
    df.to_parquet(f)
    return df


def weather_cols(df):
    return mtl.ob_havo_ustunlari(df, 'uz')


# --------------------------------------------------------------------------- raw data quality
def missing_stats():
    """Share of NASA POWER fill values (-999) per parameter and site, and gap lengths, before cleaning."""
    rows = []
    n = os.path.join(MALUMOTLAR_DIR, '16_NASA_POWER_Uzbekiston')
    for site in NUQTA:
        parts = []
        for fl in sorted(glob.glob(os.path.join(n, f'{site}_*.csv'))):
            with open(fl, encoding='utf-8') as fh:
                skip = next(i for i, line in enumerate(fh) if 'END HEADER' in line) + 1
            parts.append(pd.read_csv(fl, skiprows=skip))
        d = pd.concat(parts)
        d.index = pd.to_datetime(dict(year=d.YEAR, month=d.MO, day=d.DY, hour=d.HR))
        d = d.drop(columns=['YEAR', 'MO', 'DY', 'HR'])
        d = d[~d.index.duplicated()].sort_index().loc['2015-01-01':'2024-12-31 23:00']
        full = pd.date_range('2015-01-01', '2024-12-31 23:00', freq='h')
        d = d.reindex(full)
        for c in d.columns:
            miss = d[c].isna() | (d[c] <= -998)
            runs = (miss != miss.shift()).cumsum()[miss]
            lens = runs.value_counts().values if miss.any() else np.array([])
            rows.append(dict(site=site, parameter=c, hours=len(d), missing=int(miss.sum()),
                             missing_pct=float(miss.mean() * 100), gaps=int(len(lens)),
                             max_gap_h=int(lens.max()) if len(lens) else 0,
                             interpolated_le3h=int(lens[lens <= 3].sum()) if len(lens) else 0,
                             longer_gaps_h=int(lens[lens > 3].sum()) if len(lens) else 0))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- NWP (regime R3)
OM = {'ALLSKY_SFC_SW_DWN': 'shortwave_radiation', 'ALLSKY_SFC_SW_DNI': 'direct_normal_irradiance',
      'ALLSKY_SFC_SW_DIFF': 'diffuse_radiation', 'T2M': 'temperature_2m', 'RH2M': 'relative_humidity_2m',
      'PS': 'surface_pressure', 'WS10M': 'wind_speed_10m', 'WD50M': 'wind_direction_100m', 'PRECTOTCORR': 'precipitation'}


def nwp_frame(df, shift_h=None):
    """Day-ahead NWP mapped onto the NASA POWER weather columns of df (only overlapping columns are replaced).
    shift_h aligns Open-Meteo hour labels with NASA POWER labels (chosen by maximum correlation if None)."""
    out = {}
    lag_info = {}
    for site in NUQTA:
        r = json.load(open(os.path.join(MALUMOTLAR_DIR, '18_OpenMeteo_NWP_UZ', f'{site}_previous_day1_2023_2024.json')))
        o = pd.DataFrame(r['hourly']).set_index('time')
        o.index = pd.to_datetime(o.index)
        o.columns = [c.replace('_previous_day1', '') for c in o.columns]
        if shift_h is None:
            a = df[f'ALLSKY_SFC_SW_DWN_{site}'].loc['2024-03':'2024-11']
            best = max(range(-2, 3), key=lambda s: a.corr(o['shortwave_radiation'].shift(s).reindex(a.index)))
        else:
            best = shift_h
        lag_info[site] = best
        o = o.shift(best)
        for nasa, om in OM.items():
            col = f'{nasa}_{site}'
            if col in df.columns:
                v = o[om]
                if nasa == 'PS':
                    v = v / 10.0                                     # hPa -> kPa
                out[col] = v
        ws10, ws100 = o['wind_speed_10m'], o['wind_speed_100m']
        alpha = np.log(np.maximum(ws100, 0.1) / np.maximum(ws10, 0.1)) / np.log(10.0)
        if f'WS50M_{site}' in df.columns:
            out[f'WS50M_{site}'] = ws10 * 5.0 ** alpha                 # 50 m from the 10-100 m shear profile
    nw = pd.DataFrame(out).reindex(df.index)
    nw.loc[nw.index < pd.Timestamp(R3_START)] = np.nan              # all variables available from R3_START
    return nw, lag_info


# --------------------------------------------------------------------------- feature construction
def _calendar(idx, hourly=True):
    d = pd.DataFrame(index=idx)
    if hourly:
        d['hour_sin'], d['hour_cos'] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    d['doy_sin'], d['doy_cos'] = np.sin(2 * np.pi * idx.dayofyear / 365.25), np.cos(2 * np.pi * idx.dayofyear / 365.25)
    d['dow'] = idx.dayofweek / 6.0
    return d


def prepare(rez='soat', regime='R1', split=SPLIT_MAIN, window=None, groups=None, noise_sd=None, seed=0):
    """Multi-target windows.  regime: R1, R2, R3 (NWP in test rows), R4 (R2 + noise).  groups: subset of GROUPS_ALL."""
    df = soatlik().copy()
    wcol = weather_cols(df)
    if groups is None:
        groups = GROUPS_ALL if regime != 'R1' else GROUPS_ALL[:4]
    nwp = None
    if regime == 'R3':
        nwp, _ = nwp_frame(df)
    if rez == 'kun':
        d = df.copy(); d.index = d.index + pd.Timedelta(hours=5)                  # local day, UTC+5 (no DST)
        agg = {c: 'sum' for c in SRC}
        agg.update({c: 'mean' for c in wcol + [c for c in df.columns if c.startswith(('quvvat_', 'cos_zenit'))]})
        agg['ochiq_osmon'] = 'sum'
        if nwp is not None:
            nn = nwp.copy(); nn.index = nn.index + pd.Timedelta(hours=5)
            nwp = nn.resample('D').mean()
        d = d.resample('D').agg(agg)
        d = d[d.index.normalize() <= pd.Timestamp(split[3])]
        for c in SRC:
            d[f'quvvat_{c}'] = d[f'quvvat_{c}'] * 24
        df, h, window, lags = d, 1, window or 14, (1, 2, 7)
        known_solar = pd.DataFrame({'clear_sky': df['ochiq_osmon'] / df['ochiq_osmon'].max()}, index=df.index)
        cal = _calendar(df.index, False)
    else:
        h, window, lags = 24, window or 24, (24, 25, 48, 168)
        cz = df[[c for c in df.columns if c.startswith('cos_zenit')]]
        known_solar = cz.assign(clear_sky=df['ochiq_osmon'] / df['ochiq_osmon'].max())
        cal = _calendar(df.index)
    times = df.index
    day = times.normalize()
    a, b, c, e = (pd.Timestamp(x) for x in split)
    tr_rows = (day >= a) & (day <= b)
    cap = df[[f'quvvat_{s}' for s in SRC]].values
    Y = df[SRC].values / cap
    Wx = df[wcol]
    mu, sd = Wx[tr_rows].mean(), Wx[tr_rows].std() + 1e-9                         # training statistics only
    Wxs = ((Wx - mu) / sd).values
    Wtarget = Wxs.copy()
    if regime == 'R3' and nwp is not None:                            # NWP replaces observed target-time weather
        full = Wx.copy()
        nw = nwp.reindex(df.index)
        for col in nw.columns:
            m = nw[col].notna().values
            full.loc[m, col] = nw.loc[m, col].values
        Wtarget = ((full - mu) / sd).values
    if regime == 'R4':
        rng = np.random.default_rng(seed)
        nsd = np.asarray(noise_sd if noise_sd is not None else np.zeros(len(wcol)))
        Wtarget = Wxs + rng.normal(size=Wxs.shape) * (nsd / sd.values)
    parts, names = [], []
    if 'calendar' in groups:
        parts.append(cal.values); names += [f'cal:{x}' for x in cal.columns]
    if 'solar' in groups:
        parts.append(known_solar.values); names += [f'solar:{x}' for x in known_solar.columns]
    if 'genhist' in groups:
        parts.append(np.roll(Y, h, axis=0)); names += [f'genhist:{x}' for x in SRC]
    if 'wxhist' in groups:
        parts.append(np.roll(Wxs, h, axis=0)); names += [f'wxhist:{x}' for x in wcol]
    if 'wxtarget' in groups:
        parts.append(Wtarget); names += [f'wxtarget:{x}' for x in wcol]
    S = np.column_stack(parts).astype(np.float32)
    start = h + max(window, max(lags))
    idx = np.arange(start, len(df))
    W = np.stack([S[i - window + 1:i + 1] for i in idx])
    tab = [S[idx]]
    tnames = list(names)
    if 'genhist' in groups:
        for L in lags:
            tab.append(np.roll(Y, L, axis=0)[idx]); tnames += [f'genhist:lag{L}:{s}' for s in SRC]
        tab.append(np.stack([Y[i - h - window + 1:i - h + 1].mean(0) for i in idx])); tnames += [f'genhist:mean:{s}' for s in SRC]
    X = np.column_stack(tab).astype(np.float32)
    t = times[idx]
    dd = t.normalize()
    tr, va, te = (dd >= a) & (dd <= b), (dd > b) & (dd <= c), (dd > c) & (dd <= e)
    return dict(W=W, X=X, Y=Y[idx].astype(np.float32), cap=cap[idx], vaqt=t, tr=np.asarray(tr), va=np.asarray(va),
                te=np.asarray(te), manbalar=list(SRC), gorizont=h, belgi_nomlari=tnames,
                persist=(np.roll(Y, h, axis=0)[idx] * cap[idx]), window=window, groups=list(groups), regime=regime)


# --------------------------------------------------------------------------- models
def _arch(kind, shape, K, arx='GRU', units=64, dropout=0.2, quantiles=None):
    import keras
    from keras import layers as L
    inp = keras.Input(shape=shape)
    nout = len(quantiles) if quantiles else 1
    if kind in ('STL', 'MTL', 'QMTL'):
        rnn = L.LSTM if arx == 'LSTM' else L.GRU
        z = L.Dropout(dropout)(rnn(units)(inp))
    elif kind == 'TCN':                                              # dilated causal convolutions (multi-output)
        x = inp
        for dil in (1, 2, 4, 8):
            y = L.Conv1D(units, 3, padding='causal', dilation_rate=dil, activation='relu')(x)
            y = L.Dropout(dropout)(y)
            x = L.Add()([y, L.Conv1D(units, 1)(x) if x.shape[-1] != units else x])
        z = L.Lambda(lambda q: q[:, -1, :])(x)
    elif kind == 'TRF':                                              # Transformer encoder (multi-output)
        x = L.Dense(units)(inp)
        pos = keras.ops.arange(shape[0])
        x = x + L.Embedding(shape[0], units)(pos)
        for _ in range(2):
            a = L.MultiHeadAttention(num_heads=4, key_dim=units // 4, dropout=dropout)(x, x)
            x = L.LayerNormalization()(x + a)
            f = L.Dense(units * 2, activation='relu')(x)
            x = L.LayerNormalization()(x + L.Dense(units)(L.Dropout(dropout)(f)))
        z = L.GlobalAveragePooling1D()(x)
    else:
        raise ValueError(kind)
    if kind == 'STL':
        out = L.Dense(nout)(L.Dense(32, activation='relu')(z))
    else:
        heads = [L.Dense(nout, name=f'head_{k}')(L.Dense(32, activation='relu', name=f'hid_{k}')(z)) for k in range(K)]
        out = L.Concatenate()(heads)
    return keras.Model(inp, out)


def train(dat, kind='MTL', arx='GRU', manba=None, seed=42, epochs=40, batch=256, lr=1e-3, warmup=0, dwa=False,
          erta=True, units=64, dropout=0.2, quantiles=None, patience=5, return_model=False):
    """Deep model training; returns test forecasts (in CF units) and diagnostics."""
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
    if kind == 'STL':
        k = dat['manbalar'].index(manba)
        Yn, ym, ys, K = Yn[:, [k]], ym[[k]], ys[[k]], 1
    model = _arch(kind, Xn.shape[1:], K, arx, units, dropout, quantiles)
    w = keras.Variable(np.ones(K, dtype='float32'), trainable=False)
    q = np.array(quantiles or [0.5], dtype='float32')
    nq = len(q)

    if quantiles:
        def loss(yt, yp):                                            # pinball loss over quantiles and tasks
            yp = ops.reshape(yp, (-1, K, nq))
            e = ops.expand_dims(yt, -1) - yp
            return ops.mean(ops.maximum(q * e, (q - 1) * e))
    else:
        def loss(yt, yp):
            return ops.mean(ops.mean(ops.square(yt - yp), axis=0) * w)
    metrics = []
    if not quantiles:
        for k in range(K):
            def mk(yt, yp, k=k):
                return ops.mean(ops.square(yt[:, k] - yp[:, k]))
            mk.__name__ = f'mse_{k}'
            metrics.append(mk)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=metrics)
    cb = []
    if erta:
        cb.append(keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True))
    if warmup:
        cb.append(keras.callbacks.LearningRateScheduler(lambda e, cur: lr * min(1.0, (e + 1) / warmup)))
    wlog = []
    if dwa and K > 1:                                                # DWA, Liu et al. (2019): w_k = 1 for e <= 2
        hist = []

        class DWA(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                hist.append([logs[f'mse_{k}'] for k in range(K)])
                if len(hist) >= 2:
                    r = np.array(hist[-1]) / (np.array(hist[-2]) + 1e-9)
                    e = np.exp(r / 2.0)
                    w.assign((K * e / e.sum()).astype('float32'))
                wlog.append(np.array(w.numpy()).tolist())
        cb.append(DWA())
    t1 = time.perf_counter()
    h = model.fit(Xn[tr], Yn[tr], validation_data=(Xn[va], Yn[va]), epochs=epochs, batch_size=batch,
                  shuffle=True, verbose=0, callbacks=cb)
    t2 = time.perf_counter()
    raw = model.predict(Xn[te], verbose=0, batch_size=2048)
    t3 = time.perf_counter()
    if quantiles:
        raw = raw.reshape(-1, K, nq)
        p = raw * ys[None, :, None] + ym[None, :, None]
    else:
        p = raw * ys + ym
    vl = h.history['val_loss']
    res = dict(p=p.astype(np.float32), epoxa=len(h.history['loss']), best_epoch=int(np.argmin(vl)) + 1,
               t_oqitish=t2 - t1, t_epoxa=(t2 - t1) / len(h.history['loss']), t_inference=t3 - t2, t_jami=t3 - t0,
               parametrlar=int(model.count_params()), val_loss=float(min(vl)),
               history={k: [float(x) for x in v] for k, v in h.history.items()}, dwa_weights=wlog,
               out_of_bounds=int(((p < 0) | (p > 1)).sum()), n_pred=int(p.size))
    if return_model:
        res['_model'], res['_norm'] = model, (mu, sd, ym, ys)
    else:
        keras.backend.clear_session()
    return res


def predict_with(model, norm, W):
    mu, sd, ym, ys = norm
    return model.predict(((W - mu) / sd).astype(np.float32), verbose=0, batch_size=2048) * ys + ym


def gbm(dat, manba, kind='LGBM', seed=42, n_jobs=-1, return_model=False):
    k = dat['manbalar'].index(manba)
    X, Y = dat['X'], dat['Y'][:, k]
    t0 = time.perf_counter()
    if kind == 'LGBM':
        import lightgbm
        from lightgbm import LGBMRegressor
        m = LGBMRegressor(n_estimators=2000, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs, verbose=-1)
        m.fit(X[dat['tr']], Y[dat['tr']], eval_set=[(X[dat['va']], Y[dat['va']])],
              callbacks=[lightgbm.early_stopping(100, verbose=False)])
    else:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                         tree_method='hist', random_state=seed, n_jobs=n_jobs, early_stopping_rounds=100)
        m.fit(X[dat['tr']], Y[dat['tr']], eval_set=[(X[dat['va']], Y[dat['va']])], verbose=False)
    t1 = time.perf_counter()
    p = m.predict(X[dat['te']])
    r = dict(p=p.astype(np.float32), t_jami=time.perf_counter() - t0, t_oqitish=t1 - t0)
    if return_model:
        r['_model'] = m
    return r


def worker_init(threads):
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)


_CACHE = {}


def cached(key, **kw):
    if key not in _CACHE:
        _CACHE[key] = prepare(**kw)
    return _CACHE[key]


def job(spec):
    """Generic job for process pools: spec has data keys (rez, regime, split_name, window) and model keys."""
    s = dict(spec)
    rez, regime = s.pop('rez'), s.pop('regime', 'R1')
    split_name = s.pop('split', 'F3')
    window = s.pop('window', None)
    dat = cached((rez, regime, split_name, window), rez=rez, regime=regime, split=FOLDS[split_name], window=window)
    t0 = time.time()
    kind = s.pop('kind')
    if kind in ('LGBM', 'XGB'):
        r = gbm(dat, s['manba'], kind, s.get('seed', 42), n_jobs=s.get('n_jobs', -1))
    else:
        allowed = {'arx', 'manba', 'seed', 'epochs', 'batch', 'lr', 'warmup', 'dwa', 'erta', 'units', 'dropout',
                   'quantiles', 'patience'}
        r = train(dat, kind=kind, **{k: v for k, v in s.items() if k in allowed})
    r.update(spec)
    r['pid'], r['start'], r['end'] = os.getpid(), t0, time.time()
    return r


def cost_estimate(spec, n_train, window, n_feat):
    """Analytic cost proxy for LPT ordering: recurrent FLOPs per epoch x epochs.
    gates = 4 (LSTM) or 3 (GRU); per step ~ gates * u * (u + F); STL trains one encoder per job."""
    u = spec.get('units', 64)
    g = 4 if spec.get('arx', 'GRU') == 'LSTM' else 3
    return g * u * (u + n_feat) * window * n_train * spec.get('epochs', 40)
