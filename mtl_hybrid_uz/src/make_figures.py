"""Result figures 3-12 of the revised article (one style, 300 dpi PNG + vector PDF) -> natijalar/03_UZ/figures."""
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
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tizim import uz  # noqa: E402

OUT = os.path.join(uz.CHIQISH, 'figures')
D = uz.CHIQISH
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Palatino Linotype', 'Book Antiqua', 'DejaVu Serif'],
                     'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.grid': True, 'grid.alpha': 0.25,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
SRC = uz.SRC
NAME = {'pv_navoiy': 'PV Navoi', 'pv_toshkent': 'PV Tashkent', 'shamol_nukus': 'Wind Nukus'}
COL = {'pv_navoiy': '#e8a317', 'pv_toshkent': '#d1495b', 'shamol_nukus': '#2b6cb0', 'total': '#333333'}
CAP = {'pv_navoiy': 100.0, 'pv_toshkent': 50.0, 'shamol_nukus': 100.0}


def save(name):
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(OUT, f'{name}.{ext}'))
    plt.close()


def fig3_profiles():
    df = uz.soatlik()
    loc = df.copy(); loc.index = loc.index + pd.Timedelta(hours=5)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    prof = loc[SRC].groupby(loc.index.hour).mean()
    for s in SRC:
        axs[0].plot(prof.index, prof[s] / CAP[s] * 100, color=COL[s], lw=1.5, label=NAME[s])
    axs[0].set_xlabel('Local hour (UTC+5)'); axs[0].set_ylabel('Mean capacity factor, %')
    axs[0].set_title('(a) Mean diurnal profile, 2015–2024'); axs[0].legend(frameon=False, loc='upper left')
    mon = loc[SRC].resample('MS').sum() / 1000.0
    bottom = np.zeros(len(mon))
    for s in SRC:
        axs[1].bar(mon.index, mon[s], width=25, bottom=bottom, color=COL[s], label=NAME[s], lw=0)
        bottom += mon[s].values
    axs[1].set_ylabel('Monthly energy, GWh'); axs[1].set_title('(b) Monthly energy by source')
    axs[1].legend(frameon=False, loc='upper left', ncol=3, fontsize=6.8, handlelength=1.2, columnspacing=0.8)
    axs[1].set_ylim(0, bottom.max() * 1.22)
    save('fig3_profiles')


def fig4_correlation():
    df = uz.soatlik()
    cf = pd.DataFrame({NAME[s]: df[s] / CAP[s] for s in SRC})
    daily = cf.copy(); daily.index = daily.index + pd.Timedelta(hours=5); daily = daily.resample('D').mean()
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, d, ttl in ((axs[0], cf, '(a) Hourly values'), (axs[1], daily, '(b) Daily means')):
        M = d.corr().values
        im = ax.imshow(M, vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(d.columns, rotation=25); ax.set_yticklabels(d.columns)
        ax.grid(False); ax.set_title(ttl)
        for a in range(3):
            for b in range(3):
                ax.text(b, a, f'{M[a, b]:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(M[a, b]) > 0.6 else 'black')
    fig.colorbar(im, ax=axs, shrink=0.8, label='Pearson r')
    save('fig4_correlation')


def fig5_validation():
    s = pd.read_parquet(os.path.join(D, 'V_pvgis_series.parquet'))
    v = pd.read_csv(os.path.join(D, 'V_validation.csv'))
    import matplotlib.dates as mdates
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={'width_ratios': [1, 1, 1.5]})
    for ax, site, lab in ((axs[0], 'Navoiy', 'Navoi'), (axs[1], 'Toshkent', 'Tashkent')):
        a = s[site].dropna()
        ax.hexbin(a['pvgis'] * 100, a['model'] * 100, gridsize=35, mincnt=1, bins='log', cmap='viridis')
        ax.plot([0, 100], [0, 100], 'k--', lw=0.8)
        r = v[(v.source == f'PV {site}') & (v.resolution == 'hourly')].iloc[0]
        ax.set_title(f"({'a' if site == 'Navoiy' else 'b'}) PV {lab}, hourly (r = {r.r:.3f})")
        ax.set_xlabel('PVGIS-ERA5 CF, %'); ax.set_ylabel('Reconstruction CF, %')
    for site, c, lab in (('Navoiy', COL['pv_navoiy'], 'Navoi'), ('Toshkent', COL['pv_toshkent'], 'Tashkent')):
        m = s[site].resample('MS').mean() * 100
        axs[2].plot(m.index, m['model'], color=c, lw=1.2, label=f'{lab} – reconstruction')
        axs[2].plot(m.index, m['pvgis'], color=c, lw=1.0, ls='--', label=f'{lab} – PVGIS-ERA5')
    axs[2].set_title('(c) Monthly mean CF'); axs[2].set_ylabel('CF, %')
    axs[2].xaxis.set_major_locator(mdates.YearLocator(2)); axs[2].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axs[2].legend(frameon=False, fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    plt.tight_layout(); save('fig5_validation')


def fig6_importance():
    d = pd.read_csv(os.path.join(D, 'D_importance.csv'))

    def group(f):
        if f.startswith('cal:'): return 'Calendar'
        if f.startswith('solar:'): return 'Solar geometry'
        if f.startswith('genhist'): return 'Generation history'
        kind = 'history' if f.startswith('wxhist') else 'target time'
        v = f.split(':')[1]
        if v.startswith(('ALLSKY', 'CLRSKY')): t = 'Irradiance'
        elif v.startswith('WS10'): t = 'Wind 10 m'
        elif v.startswith('WS50'): t = 'Wind 50 m'
        elif v.startswith('WD'): t = 'Wind direction'
        elif v.startswith('T2M'): t = 'Temperature'
        elif v.startswith('PS'): t = 'Pressure'
        else: t = 'Humidity, precip.'
        return f'{t} ({kind})'
    d['group'] = d.feature.map(group)
    d['perm'] = d.perm.clip(lower=0)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, reg in zip(axs, ('R1', 'R2')):
        x = d[(d.rez == 'soat') & (d.regime == reg)].groupby(['manba', 'group']).perm.sum().unstack(0).fillna(0)
        x = x / x.sum() * 100
        x = x.reindex(sorted(x.index, key=lambda k: -x.loc[k].max()))
        x = x[x.max(axis=1) >= 1]
        y = np.arange(len(x))
        for i, s in enumerate(SRC):
            if s in x.columns:
                ax.barh(y + (i - 1) * 0.27, x[s], height=0.27, color=COL[s], label=NAME[s])
        ax.set_yticks(y); ax.set_yticklabels(x.index, fontsize=7.5); ax.invert_yaxis()
        ax.set_xlabel('Share of permutation importance, %')
        ax.set_title(f'({"a" if reg == "R1" else "b"}) Hourly, regime {reg}')
    axs[0].legend(frameon=False, loc='lower right')
    plt.tight_layout(); save('fig6_importance')


def _main_forecasts():
    e = pickle.load(open(os.path.join(D, 'E_forecasts.pkl'), 'rb'))
    return e


def fig7_hourly():
    e = _main_forecasts(); F = e['F']['soat']
    d = uz.prepare(rez='soat'); te = d['te']; t = d['vaqt'][te]; Y = d['Y'][te] * d['cap'][te]
    ens = {nm: np.mean(list(F[nm].values()), axis=0) for nm in ('MTL-GRU', 'STL-GRU', 'Persistence') if nm in F}
    weeks = [('2023-07-10', 'Summer week (July 2023)'), ('2024-01-15', 'Winter week (January 2024)')]
    fig, axs = plt.subplots(4, 2, figsize=(7.4, 7.0), sharex='col')
    for c, (start, ttl) in enumerate(weeks):
        m = (t >= pd.Timestamp(start)) & (t < pd.Timestamp(start) + pd.Timedelta(days=7))
        for r, s in enumerate(SRC + ['total']):
            ax = axs[r, c]
            yy = Y[m].sum(1) if s == 'total' else Y[m][:, SRC.index(s)]
            ax.plot(t[m], yy, color='black', lw=1.1, label='Observed')
            for nm, st in (('MTL-GRU', dict(color='#c0392b', lw=1.0)), ('STL-GRU', dict(color='#2b6cb0', lw=0.9, ls='--')),
                           ('Persistence', dict(color='grey', lw=0.8, ls=':'))):
                if nm in ens:
                    p = ens[nm][m].sum(1) if s == 'total' else ens[nm][m][:, SRC.index(s)]
                    ax.plot(t[m], p, label=f'{nm} ensemble' if nm != 'Persistence' else nm, **st)
            ax.set_ylabel(('Total' if s == 'total' else NAME[s]) + ', MW', fontsize=7.5)
            if r == 0:
                ax.set_title(f'({"ab"[c]}) {ttl}')
        axs[3, c].tick_params(axis='x', rotation=30)
    axs[0, 0].legend(frameon=False, ncol=2, fontsize=6.5, loc='upper left')
    plt.tight_layout(); save('fig7_hourly')


def fig8_daily():
    e = _main_forecasts(); F = e['F']['kun']
    d = uz.prepare(rez='kun'); te = d['te']; t = d['vaqt'][te]; Y = d['Y'][te] * d['cap'][te]
    ens = {nm: np.mean(list(F[nm].values()), axis=0) for nm in ('MTL-GRU', 'LightGBM', 'STL-GRU') if nm in F}
    m = t >= t[-1] - pd.Timedelta(days=119)
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 4.6), sharex=True)
    for ax, s in zip(axs.ravel(), SRC + ['total']):
        yy = Y[m].sum(1) if s == 'total' else Y[m][:, SRC.index(s)]
        ax.plot(t[m], yy, color='black', lw=1.1, label='Observed')
        for nm, st in (('MTL-GRU', dict(color='#c0392b', lw=1.0)), ('LightGBM', dict(color='#27ae60', lw=0.9, ls='--'))):
            if nm in ens:
                p = ens[nm][m].sum(1) if s == 'total' else ens[nm][m][:, SRC.index(s)]
                ax.plot(t[m], p, label=nm + (' ensemble' if nm.startswith('MTL') else ''), **st)
        ax.set_title('Total' if s == 'total' else NAME[s]); ax.set_ylabel('MWh/day'); ax.tick_params(axis='x', rotation=30)
    axs[0, 0].legend(frameon=False, fontsize=7)
    plt.tight_layout(); save('fig8_daily')


def fig9_dynamics():
    res = pickle.load(open(os.path.join(D, 'A_main.pkl'), 'rb'))
    g = next(r for r in res if r['rez'] == 'soat' and r['kind'] == 'MTL' and r['arx'] == 'GRU' and r['seed'] == 42)
    dw = next((r for r in res if r['rez'] == 'soat' and r.get('dwa') and r['seed'] == 42), None)
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    h = g['history']
    for k, s in enumerate(SRC):
        axs[0].plot(range(1, len(h[f'mse_{k}']) + 1), h[f'mse_{k}'], color=COL[s], label=NAME[s])
        axs[1].plot(range(1, len(h[f'val_mse_{k}']) + 1), h[f'val_mse_{k}'], color=COL[s], label=NAME[s])
    for ax in axs[:2]:
        ax.axvline(g['best_epoch'], color='k', ls=':', lw=0.8)
        ax.set_xlabel('Epoch'); ax.set_ylabel('MSE (standardised)')
    axs[0].set_title('(a) Training loss per task'); axs[1].set_title('(b) Validation loss per task')
    axs[0].legend(frameon=False)
    if dw and dw['dwa_weights']:
        w = np.array(dw['dwa_weights'])
        for k, s in enumerate(SRC):
            axs[2].plot(range(1, len(w) + 1), w[:, k], marker='o', ms=3, color=COL[s], label=NAME[s])
        axs[2].axvline(dw['best_epoch'], color='k', ls=':', lw=0.8)
    axs[2].set_title('(c) DWA task weights'); axs[2].set_xlabel('Epoch'); axs[2].set_ylabel('w_k')
    plt.tight_layout(); save('fig9_dynamics')


def fig10_intervals():
    q = pickle.load(open(os.path.join(D, 'Q_quantile.pkl'), 'rb'))
    r = next(x for x in q if x['rez'] == 'soat')
    d = uz.prepare(rez='soat'); te = d['te']; t = d['vaqt'][te]; cap = d['cap'][te]; Y = d['Y'][te] * cap
    P = np.clip(r['p'], 0, 1) * cap[:, :, None]
    m = (t >= pd.Timestamp('2024-04-08')) & (t < pd.Timestamp('2024-04-15'))
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
    for k, s in enumerate(SRC):
        ax = axs[k]
        lo, md, hi = np.minimum(P[m, k, 0], P[m, k, 2]), P[m, k, 1], np.maximum(P[m, k, 0], P[m, k, 2])
        ax.fill_between(t[m], lo, hi, color=COL[s], alpha=0.25, label='90% interval')
        ax.plot(t[m], md, color=COL[s], lw=1.0, label='median')
        ax.plot(t[m], Y[m, k], color='black', lw=0.9, label='observed')
        ax.set_ylabel(f'{NAME[s]}, MW', fontsize=7.5)
    axs[0].legend(frameon=False, ncol=3, fontsize=7); axs[0].set_title('Quantile MTL-GRU, day-ahead hourly forecasts, April 2024')
    axs[2].tick_params(axis='x', rotation=30)
    plt.tight_layout(); save('fig10_intervals')


def fig11_scheduling():
    s = pd.read_csv(os.path.join(D, 'E_sched.csv'))
    e = _main_forecasts(); f_hat = e.get('amdahl_f')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    pols = [('FIFO-naive', '#95a5a6', 'FIFO, default threads'), ('LPT-naive', '#5dade2', 'LPT, default threads'),
            ('LPT-budget', '#c0392b', 'LPT + thread budget')]
    seq = float(s[s.policy == 'sequential'].makespan.iloc[0])
    for i, (p, c, lab) in enumerate(pols):
        x = s[s.policy == p].sort_values('P')
        axs[0].bar(x.P + (i - 1) * 0.25, x.makespan, width=0.25, color=c, label=lab)
    axs[0].axhline(seq, color='black', ls='--', lw=0.9, label='sequential (P = 1)')
    axs[0].set_xlabel('Processes P'); axs[0].set_ylabel('Makespan, s'); axs[0].set_xticks([2, 3, 4])
    axs[0].set_title('(a) Wall-clock time of 8 training jobs'); axs[0].legend(frameon=False, fontsize=6.5)
    for p, c, lab in pols:
        x = s[s.policy == p].sort_values('P')
        axs[1].plot([1] + list(x.P), [1] + list(x.S), marker='o', color=c, label=lab)
    if f_hat is not None:
        P = np.linspace(1, 4, 50)
        axs[1].plot(P, 1 / ((1 - f_hat) + f_hat / P), 'k--', lw=0.9, label=f'Amdahl fit, f = {f_hat:.2f}')
    axs[1].plot([1, 4], [1, 4], color='grey', lw=0.6, ls=':', label='ideal')
    axs[1].set_xlabel('Processes P'); axs[1].set_ylabel('Speed-up S_P'); axs[1].set_title('(b) Speed-up')
    axs[1].legend(frameon=False, fontsize=6.5)
    plt.tight_layout(); save('fig11_scheduling')


def fig12_residuals():
    e = _main_forecasts(); F = e['F']['soat']
    d = uz.prepare(rez='soat'); te = d['te']; t = d['vaqt'][te]; Y = d['Y'][te] * d['cap'][te]
    ens = np.mean(list(F['MTL-GRU'].values()), axis=0)
    y, p = Y.sum(1), ens.sum(1); r = y - p
    loc = t + pd.Timedelta(hours=5)
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.3))
    axs[0].hexbin(y, p, gridsize=35, mincnt=1, bins='log', cmap='viridis'); axs[0].plot([0, 240], [0, 240], 'k--', lw=0.8)
    axs[0].set_xlabel('Observed total, MW'); axs[0].set_ylabel('Forecast, MW'); axs[0].set_title('(a) Scatter')
    hr = pd.Series(r ** 2).groupby(loc.hour).mean() ** 0.5
    axs[1].bar(hr.index, hr.values, color='#2b6cb0'); axs[1].set_xlabel('Local hour'); axs[1].set_ylabel('RMSE, MW')
    axs[1].set_title('(b) By hour')
    mo = pd.Series(r ** 2).groupby(t.month).mean() ** 0.5
    axs[2].bar(mo.index, mo.values, color='#c0392b'); axs[2].set_xlabel('Month'); axs[2].set_title('(c) By month')
    ac = [1.0] + [np.corrcoef(r[:-k], r[k:])[0, 1] for k in range(1, 73)]
    axs[3].bar(range(73), ac, color='grey', width=0.8); axs[3].axhline(0, color='k', lw=0.6)
    axs[3].set_xlabel('Lag, h'); axs[3].set_title('(d) Residual ACF')
    plt.tight_layout(); save('fig12_residuals')


if __name__ == '__main__':
    which = sys.argv[1:] or ['3', '4', '5', '6', '7', '8', '9', '10', '11', '12']
    fn = {'3': fig3_profiles, '4': fig4_correlation, '5': fig5_validation, '6': fig6_importance, '7': fig7_hourly,
          '8': fig8_daily, '9': fig9_dynamics, '10': fig10_intervals, '11': fig11_scheduling, '12': fig12_residuals}
    for w in which:
        try:
            fn[w](); print('fig', w, 'ok')
        except Exception as ex:
            print('fig', w, 'SKIP', repr(ex)[:200])
