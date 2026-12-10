"""Uzbekistan-only experiments for the revised article (resumable; results saved after every model).

  python tajriba_uz.py all          # every stage in order
  python tajriba_uz.py A|R|D|AB|Q|RO|HS|C|S|M

  A   main accuracy, R1, hourly + daily: MTL-GRU, MTL-LSTM, MTL-LSTM-DWA, STL-GRU, STL-LSTM, TCN, Transformer (5 seeds),
      LightGBM, XGBoost
  R   weather regimes: MTL-GRU and LightGBM trained on R2, evaluated with observed (R2), day-ahead NWP (R3) and
      noisy (R4) target-time weather
  D   permutation importance (LightGBM) in R1 and R2
  AB  input-group ablation (MTL-GRU): calendar / +generation history / +weather history (R1 and R2 reused)
  Q   quantile MTL-GRU (q = 0.05, 0.5, 0.95)
  RO  rolling-origin folds F1 (test 2021) and F2 (test 2022)
  HS  hyper-parameter and window sensitivity (MTL-GRU, one seed)
  C   mini-batch size and learning-rate scaling (MTL-GRU)
  S   scheduling: FIFO vs LPT vs LPT + thread budget, P = 1..4 (fixed epochs)
  M   missing-data statistics
"""
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings('ignore')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
try:
    import tensorflow  # noqa: F401  (must be imported before scipy/statsmodels on this machine)
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tizim import uz  # noqa: E402

OUT = uz.CHIQISH
SEEDS = (42, 7, 123, 2024, 99)
SRC = uz.SRC
os.makedirs(OUT, exist_ok=True)


def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)


def store(fname, results):
    clean = [{k: v for k, v in r.items() if not k.startswith('_')} for r in results]
    pickle.dump(clean, open(os.path.join(OUT, fname), 'wb'))


def load(fname):
    f = os.path.join(OUT, fname)
    return pickle.load(open(f, 'rb')) if os.path.exists(f) else []


def key(r):
    return tuple(sorted((k, str(v)) for k, v in r.items() if k in ('stage', 'rez', 'regime', 'split', 'window', 'kind', 'arx',
                                                                    'manba', 'seed', 'dwa', 'units', 'dropout', 'lr',
                                                                    'batch', 'warmup', 'groups', 'tag')))


def run_specs(fname, specs):
    res = load(fname)
    done = {key(r) for r in res}
    todo = [s for s in specs if key(s) not in done]
    log(f'{fname}: {len(todo)} to run (of {len(specs)})')
    for s in todo:
        r = uz.job(dict(s))
        res.append(r)
        store(fname, res)
        log(f"  {s.get('rez')} {s.get('regime', 'R1')} {s.get('split', 'F3')} {s['kind']:4s} {s.get('arx', ''):4s} "
            f"{str(s.get('manba') or 'all'):13s} seed={s.get('seed')} {r['t_jami']:7.1f}s ep={r.get('epoxa', '-')}")
    return res


# ----------------------------------------------------------------------------- A
def A_specs(rezs=('soat', 'kun'), split='F3', seeds=SEEDS, extra=True):
    v = []
    for rez in rezs:
        for s in seeds:
            for arx in ('GRU', 'LSTM'):
                v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind='MTL', arx=arx, manba=None, seed=s))
                for m in SRC:
                    v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind='STL', arx=arx, manba=m, seed=s))
            if extra:
                v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind='MTL', arx='LSTM', manba=None, seed=s, dwa=True))
                v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind='TCN', manba=None, seed=s))
                v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind='TRF', manba=None, seed=s))
        for m in SRC:
            for k in ('LGBM', 'XGB'):
                v.append(dict(stage='A', rez=rez, regime='R1', split=split, kind=k, manba=m, seed=42))
    return v


# ----------------------------------------------------------------------------- R (regimes)
def stage_R():
    fname = 'R_regimes.pkl'
    res = load(fname)
    if res:
        log('R: done'); return res
    nw_err = {}
    df = uz.soatlik()
    nwp, lags = uz.nwp_frame(df)
    wcol = uz.weather_cols(df)
    period = nwp.dropna(how='all').index
    for c in wcol:                                                   # NWP error SD per variable (for R4)
        nw_err[c] = float((nwp.loc[period, c] - df.loc[period, c]).std()) if c in nwp.columns else 0.0
    sd_vec = np.array([nw_err[c] for c in wcol])
    out = []
    for rez in ('soat', 'kun'):
        d2 = uz.prepare(rez=rez, regime='R2')
        d3 = uz.prepare(rez=rez, regime='R3')
        sd_use = sd_vec if rez == 'soat' else sd_vec / np.sqrt(24)   # daily means average out part of the error
        d4 = uz.prepare(rez=rez, regime='R4', noise_sd=sd_use, seed=1)
        r = uz.train(d2, kind='MTL', arx='GRU', seed=42, return_model=True)
        m, norm = r.pop('_model'), r.pop('_norm')
        te = d2['te']
        p3 = uz.predict_with(m, norm, d3['W'][te]); p4 = uz.predict_with(m, norm, d4['W'][te])
        out.append(dict(rez=rez, model='MTL-GRU', p_R2=r['p'], p_R3=p3.astype(np.float32), p_R4=p4.astype(np.float32),
                        epoxa=r['epoxa'], t_jami=r['t_jami']))
        import keras
        keras.backend.clear_session()
        P = {'p_R2': [], 'p_R3': [], 'p_R4': []}
        for mn in SRC:
            g = uz.gbm(d2, mn, 'LGBM', return_model=True)
            mm = g['_model']; k = SRC.index(mn)
            P['p_R2'].append(g['p']); P['p_R3'].append(mm.predict(d3['X'][te])); P['p_R4'].append(mm.predict(d4['X'][te]))
        out.append(dict(rez=rez, model='LightGBM', **{kk: np.column_stack(vv).astype(np.float32) for kk, vv in P.items()}))
        log(f'  R {rez}: done')
        store(fname, out)
    pickle.dump(dict(nwp_err_sd=nw_err, lag=lags), open(os.path.join(OUT, 'R_nwp_info.pkl'), 'wb'))
    return out


# ----------------------------------------------------------------------------- D (importance)
def stage_D():
    f = os.path.join(OUT, 'D_importance.csv')
    if os.path.exists(f):
        log('D: done'); return
    from sklearn.inspection import permutation_importance
    rows = []
    for rez in ('soat', 'kun'):
        for regime in ('R1', 'R2'):
            d = uz.prepare(rez=rez, regime=regime)
            names = d['belgi_nomlari']
            for mn in SRC:
                g = uz.gbm(d, mn, 'LGBM', return_model=True)
                k = SRC.index(mn)
                Xt, yt = d['X'][d['te']], d['Y'][d['te'], k]
                idx = np.random.default_rng(0).choice(len(Xt), min(4000, len(Xt)), replace=False)
                pi = permutation_importance(g['_model'], Xt[idx], yt[idx], n_repeats=3, random_state=0,
                                            scoring='neg_mean_squared_error', n_jobs=1)
                for j, n in enumerate(names):
                    rows.append(dict(rez=rez, regime=regime, manba=mn, feature=n, perm=pi.importances_mean[j]))
            log(f'  D {rez} {regime}: done')
    pd.DataFrame(rows).to_csv(f, index=False, encoding='utf-8-sig')


# ----------------------------------------------------------------------------- AB (ablation)
def stage_AB():
    fname = 'AB_ablation.pkl'
    res = load(fname)
    sets = {'A1': ('calendar',), 'A2': ('calendar', 'genhist'), 'A3': ('calendar', 'genhist', 'wxhist')}
    done = {(r['rez'], r['tag']) for r in res}
    for rez in ('soat', 'kun'):
        for tag, g in sets.items():
            if (rez, tag) in done:
                continue
            d = uz.prepare(rez=rez, regime='R1', groups=g)
            r = uz.train(d, kind='MTL', arx='GRU', seed=42)
            r.update(rez=rez, tag=tag, groups=list(g))
            lg = {}
            for mn in SRC:
                gg = uz.gbm(d, mn, 'LGBM')
                lg[mn] = gg['p']
            r['p_lgbm'] = np.column_stack([lg[m] for m in SRC])
            res.append(r); store(fname, res)
            log(f'  AB {rez} {tag}: ep={r["epoxa"]}')
    return res


# ----------------------------------------------------------------------------- Q (quantiles)
def stage_Q():
    specs = []
    for rez in ('soat', 'kun'):
        specs.append(dict(stage='Q', rez=rez, regime='R1', kind='QMTL', arx='GRU', manba=None, seed=42,
                          quantiles=[0.05, 0.5, 0.95]))
    return run_specs('Q_quantile.pkl', specs)


# ----------------------------------------------------------------------------- RO (rolling origin)
def stage_RO():
    specs = []
    for fold in ('F1', 'F2'):
        for rez in ('soat', 'kun'):
            specs.append(dict(stage='RO', rez=rez, regime='R1', split=fold, kind='MTL', arx='GRU', manba=None, seed=42))
            for m in SRC:
                specs.append(dict(stage='RO', rez=rez, regime='R1', split=fold, kind='STL', arx='GRU', manba=m, seed=42))
                specs.append(dict(stage='RO', rez=rez, regime='R1', split=fold, kind='LGBM', manba=m, seed=42))
    return run_specs('RO_rolling.pkl', specs)


# ----------------------------------------------------------------------------- HS (sensitivity)
def stage_HS():
    specs = []
    base = dict(stage='HS', regime='R1', kind='MTL', arx='GRU', manba=None, seed=42)
    for rez in ('soat', 'kun'):
        for u in (32, 128):
            specs.append(dict(base, rez=rez, units=u, tag=f'units={u}'))
        for dr in (0.0, 0.4):
            specs.append(dict(base, rez=rez, dropout=dr, tag=f'dropout={dr}'))
        for lr in (1e-4, 3e-3):
            specs.append(dict(base, rez=rez, lr=lr, tag=f'lr={lr}', epochs=80 if lr < 1e-3 else 40))
    for w in (48, 72, 168):
        specs.append(dict(base, rez='soat', window=w, tag=f'window={w}'))
    for w in (7, 21, 30):
        specs.append(dict(base, rez='kun', window=w, tag=f'window={w}'))
    return run_specs('HS_sensitivity.pkl', specs)


# ----------------------------------------------------------------------------- C (batch scaling)
def stage_C():
    specs = []
    for B in (256, 512, 1024):
        for rule in ('fixed', 'linear'):
            lr = 1e-3 if rule == 'fixed' else 1e-3 * B / 256
            specs.append(dict(stage='C', rez='soat', regime='R1', kind='MTL', arx='GRU', manba=None, seed=42, batch=B, lr=lr,
                              warmup=0 if rule == 'fixed' else 3, epochs=60, tag=rule))
    return run_specs('C_batch.pkl', specs)


# ----------------------------------------------------------------------------- S (scheduling)
SCHED_EPOCHS = 2


def sched_jobs():
    j = []
    for arx in ('GRU', 'LSTM'):
        j.append(dict(rez='soat', regime='R1', kind='MTL', arx=arx, manba=None, seed=42, epochs=SCHED_EPOCHS, erta=False))
        for m in SRC:
            j.append(dict(rez='soat', regime='R1', kind='STL', arx=arx, manba=m, seed=42, epochs=SCHED_EPOCHS, erta=False))
    return j


def stage_S():
    f = os.path.join(OUT, 'S_scheduling.csv')
    rows = pd.read_csv(f).to_dict('records') if os.path.exists(f) else []
    done = {(r['policy'], r['P']) for r in rows}
    jobs = sched_jobs()
    d = uz.prepare(rez='soat', regime='R1')
    n_train, window, n_feat = int(d['tr'].sum()), d['window'], d['W'].shape[2]
    del d
    for j in jobs:
        j['cost'] = uz.cost_estimate(j, n_train, window, n_feat) * (1 if j['kind'] == 'MTL' else 1)
    cores = os.cpu_count() or 8
    configs = [('sequential', 1)] + [(pol, P) for P in (2, 3, 4) for pol in ('FIFO-naive', 'LPT-naive', 'LPT-budget')]
    for pol, P in configs:
        if (pol, P) in done:
            continue
        order = list(jobs) if pol.startswith('FIFO') or pol == 'sequential' else sorted(jobs, key=lambda x: -x['cost'])
        threads = max(1, cores // P) if pol.endswith('budget') else 0
        with ProcessPoolExecutor(max_workers=P, initializer=uz.worker_init, initargs=(threads,)) as ex:
            list(ex.map(uz.job, [dict(rez='kun', regime='R1', kind='MTL', arx='GRU', manba=None, seed=1, epochs=1, erta=False)] * P))
            t1 = time.time()
            res = list(ex.map(uz.job, [{k: v for k, v in jj.items() if k != 'cost'} for jj in order]))
            t2 = time.time()
        per_job = {f"{r['kind']}-{r['arx']}-{r.get('manba') or 'all'}": r['t_jami'] for r in res}
        rows.append(dict(policy=pol, P=P, threads=threads or 'default', makespan=t2 - t1, work=sum(r['t_jami'] for r in res),
                         mean_epoch=np.mean([r['t_epoxa'] for r in res]), jobs=str(per_job)))
        pd.DataFrame(rows).to_csv(f, index=False, encoding='utf-8-sig')
        log(f'  S {pol:11s} P={P} makespan={t2 - t1:7.1f}s')
    est = pd.DataFrame([dict(job=f"{j['kind']}-{j['arx']}-{j.get('manba') or 'all'}", cost=j['cost']) for j in jobs])
    est.to_csv(os.path.join(OUT, 'S_cost_estimates.csv'), index=False, encoding='utf-8-sig')


def stage_M():
    uz.missing_stats().to_csv(os.path.join(OUT, 'M_missing.csv'), index=False, encoding='utf-8-sig')
    log('M: done')


STAGES = {'M': stage_M, 'A': lambda: run_specs('A_main.pkl', A_specs()), 'R': stage_R, 'D': stage_D, 'AB': stage_AB,
          'Q': stage_Q, 'RO': stage_RO, 'HS': stage_HS, 'C': stage_C, 'S': stage_S}

if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    order = list(STAGES) if arg == 'all' else arg.split(',')
    for st in order:
        log(f'=== stage {st}')
        STAGES[st]()
        uz._CACHE.clear()
    log('ALL DONE ' + arg)
