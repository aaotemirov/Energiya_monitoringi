"""Evaluation of the Uzbekistan experiments -> CSV tables in natijalar/03_UZ/E_*.csv and E_*.pkl.

Metrics in MW (hourly) or MWh/day (daily); nRMSE relative to installed capacity; skill vs persistence.
Seeded deep models: mean, SD and 95 % t-interval over seeds; ensemble = mean of the seed forecasts.
DM test: squared-error loss, Newey-West (Bartlett) long-run variance with h-1 lags, HLN small-sample correction,
Student-t reference; Holm correction within each comparison family.
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings('ignore')
try:
    import tensorflow  # noqa: F401
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from tizim import uz  # noqa: E402

OUT = uz.CHIQISH
SRC = uz.SRC
NAME = {'pv_navoiy': 'PV Navoi', 'pv_toshkent': 'PV Tashkent', 'shamol_nukus': 'Wind Nukus', 'total': 'Total'}
_DATA = {}


def data(rez, regime='R1', split='F3', window=None, groups=None):
    k = (rez, regime, split, window, tuple(groups) if groups else None)
    if k not in _DATA:
        _DATA[k] = uz.prepare(rez=rez, regime=regime, split=uz.FOLDS[split], window=window, groups=groups)
        _DATA[k] = {x: _DATA[k][x] for x in ('Y', 'cap', 'te', 'vaqt', 'persist', 'tr', 'va')}
    return _DATA[k]


def load(f):
    p = os.path.join(OUT, f)
    return pickle.load(open(p, 'rb')) if os.path.exists(p) else []


def to_units(rez):
    return 1.0                                                     # hourly MW; daily MWh/day (sum of hourly MW)


def met(y, p, cap):
    e = y - p
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return dict(RMSE=rmse, MAE=float(np.mean(np.abs(e))), nRMSE=rmse / float(np.mean(cap)) * 100,
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), MBE=float(np.mean(p - y)))


def nw_dm(e1, e2, h):
    """Diebold-Mariano with Newey-West variance (lags h-1) and HLN correction. Negative -> model 1 better."""
    d = e1 ** 2 - e2 ** 2
    T = len(d); dm = d.mean(); dc = d - dm
    var = np.sum(dc * dc) / T
    for k in range(1, h):
        w = 1 - k / h
        var += 2 * w * np.sum(dc[k:] * dc[:-k]) / T
    stat = dm / np.sqrt(var / T) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=T - 1))


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (n - i) * p[j])); adj[j] = run
    return adj


def forecasts_main(res, rez, split='F3'):
    """dict model -> dict seed -> (T,3) MW forecasts (clipped to [0, capacity])."""
    d = data(rez, split=split)
    te, cap = d['te'], d['cap'][d['te']]
    out = {}
    rr = [r for r in res if r['rez'] == rez and r.get('split', 'F3') == split]
    tmp = {}
    for r in rr:
        kind = r['kind']
        if kind in ('LGBM', 'XGB'):
            nm = {'LGBM': 'LightGBM', 'XGB': 'XGBoost'}[kind]
            tmp.setdefault(nm, {}).setdefault(r['seed'], {})[r['manba']] = r['p']
        elif kind == 'STL':
            tmp.setdefault(f"STL-{r['arx']}", {}).setdefault(r['seed'], {})[r['manba']] = r['p'].ravel()
        else:
            nm = {'MTL': f"MTL-{r.get('arx')}", 'TCN': 'TCN', 'TRF': 'Transformer'}[kind] + ('-DWA' if r.get('dwa') else '')
            tmp.setdefault(nm, {})[r['seed']] = {m: r['p'][:, i] for i, m in enumerate(SRC)}
    for nm, seeds in tmp.items():
        full = {s: np.column_stack([v[m] for m in SRC]) for s, v in seeds.items() if len(v) == len(SRC)}
        if full:
            out[nm] = {s: np.clip(a, 0, 1) * cap for s, a in full.items()}
    out['Persistence'] = {0: d['persist'][te]}
    return out, d['Y'][te] * cap, cap


def eval_main(res, rez, split='F3'):
    F, Y, cap = forecasts_main(res, rez, split)
    rows = []
    for nm, seeds in F.items():
        ens = np.mean(list(seeds.values()), axis=0)
        for i, m in enumerate(SRC + ['total']):
            yy = Y[:, i] if m != 'total' else Y.sum(1)
            cc = cap[:, i] if m != 'total' else cap.sum(1)
            per = [met(yy, a[:, i] if m != 'total' else a.sum(1), cc) for a in seeds.values()]
            ee = met(yy, ens[:, i] if m != 'total' else ens.sum(1), cc)
            n = len(per)
            row = dict(rez=rez, split=split, model=nm, source=m, n_seeds=n)
            for key in ('RMSE', 'MAE', 'nRMSE', 'R2', 'MBE'):
                v = np.array([x[key] for x in per])
                row[key] = v.mean(); row[key + '_sd'] = v.std(ddof=1) if n > 1 else 0.0
                row[key + '_ci'] = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
                row[key + '_ens'] = ee[key]
            rows.append(row)
    df = pd.DataFrame(rows)
    pers = df[df.model == 'Persistence'].set_index('source')['RMSE']
    df['Skill'] = [(1 - r.RMSE / pers[r.source]) * 100 for r in df.itertuples()]
    df['Skill_ens'] = [(1 - r.RMSE_ens / pers[r.source]) * 100 for r in df.itertuples()]
    return df, F, Y, cap


def eval_dm(F, Y, rez):
    h = 24 if rez == 'soat' else 1
    ens = {nm: np.mean(list(s.values()), axis=0) for nm, s in F.items()}
    pairs = [('MTL-GRU', 'STL-GRU'), ('MTL-LSTM', 'STL-LSTM'), ('MTL-LSTM', 'MTL-LSTM-DWA'), ('MTL-GRU', 'LightGBM'),
             ('MTL-GRU', 'XGBoost'), ('MTL-GRU', 'TCN'), ('MTL-GRU', 'Transformer'), ('MTL-GRU', 'Persistence')]
    rows = []
    for a, b in pairs:
        if a not in ens or b not in ens:
            continue
        for i, m in enumerate(SRC + ['total']):
            yy = Y[:, i] if m != 'total' else Y.sum(1)
            pa = ens[a][:, i] if m != 'total' else ens[a].sum(1)
            pb = ens[b][:, i] if m != 'total' else ens[b].sum(1)
            if np.allclose(pa, pb):
                rows.append(dict(rez=rez, pair=f'{a} vs {b}', source=m, DM=np.nan, p=np.nan, identical=True)); continue
            s, p = nw_dm(yy - pa, yy - pb, h)
            rows.append(dict(rez=rez, pair=f'{a} vs {b}', source=m, DM=s, p=p, identical=False))
    df = pd.DataFrame(rows)
    df['p_holm'] = np.nan
    for pr, g in df.groupby('pair'):
        ok = g.p.notna()
        df.loc[g.index[ok], 'p_holm'] = holm(g.p[ok].values)
    fam = df.pair.isin(['MTL-GRU vs STL-GRU', 'MTL-LSTM vs STL-LSTM']) & df.p.notna()
    df.loc[fam, 'p_holm_family_MTLvsSTL'] = holm(df.loc[fam, 'p'].values)
    return df


def eval_regimes():
    res = load('R_regimes.pkl')
    rows = []
    for r in res:
        rez = r['rez']
        d = data(rez)
        te = d['te']; t = d['vaqt'][te]
        mask = np.asarray(t >= pd.Timestamp(uz.R3_START) + pd.Timedelta(days=1))
        cap = d['cap'][te][mask]; Y = (d['Y'][te] * d['cap'][te])[mask]
        main = load('A_main.pkl')
        F, _, _ = forecasts_main(main, rez)
        cand = {'R1': None, 'R2': r['p_R2'], 'R3': r['p_R3'], 'R4': r['p_R4']}
        if r['model'] == 'MTL-GRU':
            cand['R1'] = F['MTL-GRU'][42] / d['cap'][te] if 'MTL-GRU' in F and 42 in F['MTL-GRU'] else None
        else:
            cand['R1'] = F['LightGBM'][42] / d['cap'][te] if 'LightGBM' in F else None
        for reg, p in cand.items():
            if p is None:
                continue
            pp = np.clip(np.asarray(p), 0, 1)[mask] * cap
            for i, m in enumerate(SRC + ['total']):
                yy = Y[:, i] if m != 'total' else Y.sum(1)
                pq = pp[:, i] if m != 'total' else pp.sum(1)
                cc = cap[:, i] if m != 'total' else cap.sum(1)
                rows.append(dict(rez=rez, model=r['model'], regime=reg, source=m, period=f'{uz.R3_START}..2024-12-31', **met(yy, pq, cc)))
    return pd.DataFrame(rows)


def eval_ablation():
    res = load('AB_ablation.pkl')
    main = load('A_main.pkl')
    reg = load('R_regimes.pkl')
    rows = []
    for rez in ('soat', 'kun'):
        d = data(rez); te = d['te']; cap = d['cap'][te]; Y = d['Y'][te] * cap
        sets = [(r['tag'], np.clip(r['p'], 0, 1), np.clip(r['p_lgbm'], 0, 1)) for r in res if r['rez'] == rez]
        F, _, _ = forecasts_main(main, rez)
        if 'MTL-GRU' in F and 42 in F['MTL-GRU'] and 'LightGBM' in F:
            sets.append(('A4', F['MTL-GRU'][42] / cap, F['LightGBM'][42] / cap))
        rr = [r for r in reg if r['rez'] == rez]
        if len(rr) == 2:
            mg = next(r for r in rr if r['model'] == 'MTL-GRU'); lg = next(r for r in rr if r['model'] == 'LightGBM')
            sets.append(('A5', np.clip(mg['p_R2'], 0, 1), np.clip(lg['p_R2'], 0, 1)))
        for tag, pm, pl in sets:
            for nm, p in (('MTL-GRU', pm), ('LightGBM', pl)):
                pmw = p * cap
                rows.append(dict(rez=rez, set=tag, model=nm, **met(Y.sum(1), pmw.sum(1), cap.sum(1)),
                                 **{f'nRMSE_{m}': met(Y[:, i], pmw[:, i], cap[:, i])['nRMSE'] for i, m in enumerate(SRC)}))
    return pd.DataFrame(rows).sort_values(['rez', 'model', 'set'])


def eval_quantiles(F_by_rez):
    res = load('Q_quantile.pkl')
    rows = []
    for r in res:
        rez = r['rez']; d = data(rez); te = d['te']; cap = d['cap'][te]; Y = d['Y'][te] * cap
        q = np.clip(r['p'], 0, 1) * cap[:, :, None]                    # (T, K, 3)
        lo, md, hi = q[..., 0], q[..., 1], q[..., 2]
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        a = 0.10
        for i, m in enumerate(SRC):
            y = Y[:, i]
            cover = np.mean((y >= lo[:, i]) & (y <= hi[:, i])) * 100
            width = np.mean(hi[:, i] - lo[:, i]) / np.mean(cap[:, i]) * 100
            wink = np.mean((hi[:, i] - lo[:, i]) + 2 / a * (lo[:, i] - y) * (y < lo[:, i]) + 2 / a * (y - hi[:, i]) * (y > hi[:, i]))
            pin = np.mean([np.mean(np.maximum(t * (y - qq), (t - 1) * (y - qq))) for t, qq in
                           ((0.05, lo[:, i]), (0.5, md[:, i]), (0.95, hi[:, i]))])
            rows.append(dict(rez=rez, method='Quantile MTL-GRU', source=m, PICP=cover, PINAW=width, Winkler=wink,
                             pinball=pin, nRMSE_median=met(y, md[:, i], cap[:, i])['nRMSE']))
        F = F_by_rez.get(rez)
        if F and 'MTL-GRU' in F and len(F['MTL-GRU']) > 1:            # seed-ensemble spread interval
            arr = np.stack(list(F['MTL-GRU'].values()))
            mu, sd = arr.mean(0), arr.std(0, ddof=1)
            for i, m in enumerate(SRC):
                y = Y[:, i]; l = np.clip(mu[:, i] - 1.645 * sd[:, i], 0, None); u = mu[:, i] + 1.645 * sd[:, i]
                cover = np.mean((y >= l) & (y <= u)) * 100
                rows.append(dict(rez=rez, method='Seed-ensemble spread', source=m, PICP=cover,
                                 PINAW=np.mean(u - l) / np.mean(cap[:, i]) * 100,
                                 Winkler=np.mean((u - l) + 2 / a * (l - y) * (y < l) + 2 / a * (y - u) * (y > u))))
    return pd.DataFrame(rows)


def eval_rolling():
    rows = []
    ro = load('RO_rolling.pkl'); main = load('A_main.pkl')
    for split, res in (('F1', ro), ('F2', ro), ('F3', [r for r in main if r['seed'] == 42 or r['kind'] in ('LGBM', 'XGB')])):
        for rez in ('soat', 'kun'):
            rr = [r for r in res if r.get('split', 'F3') == split and r['rez'] == rez and r['kind'] in ('MTL', 'STL', 'LGBM')
                  and r.get('arx', 'GRU') == 'GRU' and not r.get('dwa')]
            if not rr:
                continue
            df, _, _, _ = eval_main(rr, rez, split)
            df = df[df.model.isin(['MTL-GRU', 'STL-GRU', 'LightGBM', 'Persistence'])]
            rows.append(df[['rez', 'split', 'model', 'source', 'RMSE', 'nRMSE', 'R2', 'Skill']])
    return pd.concat(rows) if rows else pd.DataFrame()


def eval_cost():
    main = load('A_main.pkl')
    rows = []
    for rez in ('soat', 'kun'):
        for nm, sel in (('STL-GRU (3 models)', lambda r: r['kind'] == 'STL' and r['arx'] == 'GRU'),
                        ('MTL-GRU (1 model)', lambda r: r['kind'] == 'MTL' and r['arx'] == 'GRU' and not r.get('dwa')),
                        ('STL-LSTM (3 models)', lambda r: r['kind'] == 'STL' and r['arx'] == 'LSTM'),
                        ('MTL-LSTM (1 model)', lambda r: r['kind'] == 'MTL' and r['arx'] == 'LSTM' and not r.get('dwa')),
                        ('TCN (1 model)', lambda r: r['kind'] == 'TCN'), ('Transformer (1 model)', lambda r: r['kind'] == 'TRF')):
            rr = [r for r in main if r['rez'] == rez and sel(r)]
            if not rr:
                continue
            seeds = sorted({r['seed'] for r in rr})
            per_seed_time = [sum(r['t_oqitish'] for r in rr if r['seed'] == s) for s in seeds]
            per_seed_par = [sum(r['parametrlar'] for r in rr if r['seed'] == s) for s in seeds]
            rows.append(dict(rez=rez, approach=nm, params=int(np.mean(per_seed_par)), train_s=np.mean(per_seed_time),
                             train_s_sd=np.std(per_seed_time, ddof=1) if len(seeds) > 1 else 0,
                             epochs=np.mean([r['epoxa'] for r in rr]), best_epoch=np.mean([r.get('best_epoch', np.nan) for r in rr]),
                             s_per_epoch=np.mean([r['t_epoxa'] for r in rr]), infer_s=np.mean([r['t_inference'] for r in rr]) *
                             (3 if nm.startswith('STL') else 1), n_seeds=len(seeds)))
    return pd.DataFrame(rows)


def eval_sched():
    f = os.path.join(OUT, 'S_scheduling.csv')
    if not os.path.exists(f):
        return pd.DataFrame(), None
    s = pd.read_csv(f)
    t1 = float(s[s.policy == 'sequential'].makespan.iloc[0])
    s['S'] = t1 / s.makespan; s['E'] = s.S / s.P
    best = s[s.policy == 'LPT-budget'].set_index('P').S.to_dict(); best[1] = 1.0
    P = np.array(sorted(best)); S = np.array([best[p] for p in P])
    grid = np.linspace(0, 1, 10001)
    sse = [np.sum((S - 1 / ((1 - f) + f / P)) ** 2) for f in grid]
    f_hat = float(grid[int(np.argmin(sse))])
    return s, f_hat


def residual_stats(F, Y, cap, rez):
    ens = np.mean(list(F['MTL-GRU'].values()), axis=0) if 'MTL-GRU' in F else None
    if ens is None:
        return {}
    d = data(rez); t = d['vaqt'][d['te']]
    E = Y - ens
    corr = np.corrcoef(E.T)
    var_sum = float(np.var(E.sum(1))); sum_var = float(np.sum(np.var(E, axis=0)))
    out = dict(err_corr=corr, var_total=var_sum, sum_var=sum_var)
    if rez == 'soat':
        loc = t + pd.Timedelta(hours=5)
        out['rmse_by_hour'] = pd.Series(np.sqrt((E.sum(1)) ** 2)).groupby(loc.hour).apply(lambda x: np.sqrt(np.mean(x ** 2))).values
    out['rmse_by_month'] = pd.DataFrame(E, index=t).groupby(t.month).apply(lambda g: np.sqrt((g ** 2).mean())).values
    return out


if __name__ == '__main__':
    main = load('A_main.pkl')
    allm, alldm, Fs, extra = [], [], {}, {}
    for rez in ('soat', 'kun'):
        if not any(r['rez'] == rez for r in main):
            continue
        df, F, Y, cap = eval_main(main, rez)
        allm.append(df); Fs[rez] = F
        alldm.append(eval_dm(F, Y, rez))
        extra[rez] = dict(residual=residual_stats(F, Y, cap, rez),
                          oob={nm: None for nm in F})
    if allm:
        pd.concat(allm).to_csv(os.path.join(OUT, 'E_main.csv'), index=False, encoding='utf-8-sig')
        pd.concat(alldm).to_csv(os.path.join(OUT, 'E_dm.csv'), index=False, encoding='utf-8-sig')
    oob = pd.DataFrame([dict(rez=r['rez'], kind=r['kind'], arx=r.get('arx'), seed=r['seed'], oob=r.get('out_of_bounds'),
                             n=r.get('n_pred')) for r in main if 'out_of_bounds' in r])
    oob.to_csv(os.path.join(OUT, 'E_bounds.csv'), index=False, encoding='utf-8-sig')
    for nm, fn in (('E_regimes.csv', eval_regimes), ('E_ablation.csv', eval_ablation), ('E_rolling.csv', eval_rolling),
                   ('E_cost.csv', eval_cost)):
        try:
            fn().to_csv(os.path.join(OUT, nm), index=False, encoding='utf-8-sig')
        except Exception as e:
            print('skip', nm, repr(e)[:200])
    try:
        eval_quantiles(Fs).to_csv(os.path.join(OUT, 'E_intervals.csv'), index=False, encoding='utf-8-sig')
    except Exception as e:
        print('skip intervals', repr(e)[:200])
    s, f_hat = eval_sched()
    if len(s):
        s.to_csv(os.path.join(OUT, 'E_sched.csv'), index=False, encoding='utf-8-sig')
    pickle.dump(dict(F=Fs, extra=extra, amdahl_f=f_hat), open(os.path.join(OUT, 'E_forecasts.pkl'), 'wb'))
    print('evaluation done; amdahl f =', f_hat)
