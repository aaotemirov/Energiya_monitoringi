"""Independent validation and sensitivity of the physical PV and wind models used to reconstruct the Uzbek plants.

  V2  reconstructed Uzbek PV (NASA POWER + model) vs PVGIS-ERA5 hourly PV for the same site, tilt and losses
      (2015-2023)
  V3  sensitivity of the reconstructed annual capacity factors to the model parameters
Outputs: natijalar/03_UZ/V_validation.csv, V_sensitivity.csv, V_pvgis_series.parquet (for figures)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tizim import MALUMOTLAR_DIR, mtl, uz  # noqa: E402

OUT = uz.CHIQISH


def metrics(obs, mod):
    m = obs.notna() & mod.notna()
    o, p = obs[m].values, mod[m].values
    e = p - o
    return dict(n=int(m.sum()), r=float(np.corrcoef(o, p)[0, 1]), RMSE_cf_pct=float(np.sqrt(np.mean(e ** 2)) * 100),
                MBE_cf_pct=float(e.mean() * 100), CF_obs_pct=float(o.mean() * 100), CF_mod_pct=float(p.mean() * 100))


def v2_pvgis(df):
    rows, series = [], {}
    for site, col, cap in (('Navoiy', 'pv_navoiy', 100.0), ('Toshkent', 'pv_toshkent', 50.0)):
        r = json.load(open(os.path.join(MALUMOTLAR_DIR, '19_PVGIS_UZ', f'{site}_PVGIS_ERA5_2015_2023.json')))
        g = pd.DataFrame(r['outputs']['hourly'])
        g.index = pd.to_datetime(g['time'], format='%Y%m%d:%H%M').dt.floor('h')
        pg = (g['P'] / 1000.0).clip(0, 1)                               # W per 1 kWp -> CF
        mod = (df[col] / cap).loc['2015-01-01':'2023-12-31 23:00']
        pg = pg.reindex(mod.index)
        series[site] = pd.DataFrame({'model': mod, 'pvgis': pg})
        for res, f in (('hourly', lambda s: s), ('daily', lambda s: s.resample('D').mean()),
                       ('monthly', lambda s: s.resample('MS').mean())):
            rows.append(dict(check='V2 Uzbekistan: reconstruction vs PVGIS-ERA5 (independent radiation and model)',
                             source=f'PV {site}', resolution=res, **metrics(f(pg), f(mod))))
    return rows, series


def v3_sensitivity(df):
    rows = []
    g = lambda c, s: df[f'{c}_{s}'].values
    base = {}
    for site, (lat, lon) in (('Navoiy', uz.NUQTA['Navoiy']), ('Toshkent', uz.NUQTA['Toshkent'])):
        args = (g('ALLSKY_SFC_SW_DWN', site), g('ALLSKY_SFC_SW_DNI', site), g('ALLSKY_SFC_SW_DIFF', site), g('T2M', site),
                df.index, lat, lon, 1.0)
        base[site] = mtl.pv_quvvat(*args).mean() * 100
        for par, vals in (('albedo', (0.15, 0.30)), ('nqht', (42.0, 48.0)), ('gamma', (-0.0035, -0.0045)), ('eta', (0.82, 0.90))):
            for v in vals:
                cf = mtl.pv_quvvat(*args, **{par: v}).mean() * 100
                rows.append(dict(source=f'PV {site}', parameter=par, value=v, CF_pct=cf, CF_base_pct=base[site],
                                 change_pct=(cf / base[site] - 1) * 100))
    wargs = (g('WS10M', 'Nukus'), g('WS50M', 'Nukus'), g('T2M', 'Nukus'), g('PS', 'Nukus'), 1.0)
    b = mtl.shamol_quvvat(*wargs).mean() * 100
    for par, vals in (('balandlik', (80.0, 120.0)), ('v_r', (11.5, 13.5)), ('eta', (0.85, 0.95)), ('v_in', (2.5, 3.5))):
        for v in vals:
            cf = mtl.shamol_quvvat(*wargs, **{par: v}).mean() * 100
            rows.append(dict(source='Wind Nukus', parameter=par, value=v, CF_pct=cf, CF_base_pct=b, change_pct=(cf / b - 1) * 100))
    return rows


if __name__ == '__main__':
    df = uz.soatlik()
    r2, s2 = v2_pvgis(df)
    pd.DataFrame(r2).to_csv(os.path.join(OUT, 'V_validation.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(v3_sensitivity(df)).to_csv(os.path.join(OUT, 'V_sensitivity.csv'), index=False, encoding='utf-8-sig')
    pd.concat({k: v for k, v in s2.items()}, axis=1).to_parquet(os.path.join(OUT, 'V_pvgis_series.parquet'))
    print(pd.DataFrame(r2).round(3).to_string())
