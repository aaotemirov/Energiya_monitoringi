"""Download all raw inputs into data/raw (run once).

  NASA POWER hourly (UTC), 2015-2024, Navoi / Tashkent / Nukus           -> data/raw/16_NASA_POWER_Uzbekiston/
  Open-Meteo previous-runs day-ahead NWP (lead 24 h), 2023-2024           -> data/raw/18_OpenMeteo_NWP_UZ/
  PVGIS-ERA5 hourly PV (1 kWp, 14 % loss, tilt = latitude), 2015-2023     -> data/raw/19_PVGIS_UZ/
"""
import json
import os
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'raw')
SITES = {'Navoiy': (40.10, 65.38), 'Toshkent': (41.31, 69.28), 'Nukus': (42.46, 59.61)}
PARAMS = 'ALLSKY_SFC_SW_DWN,CLRSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DNI,ALLSKY_SFC_SW_DIFF,T2M,RH2M,PS,WS10M,WS50M,WD50M,PRECTOTCORR'
NWP = ['shortwave_radiation', 'direct_normal_irradiance', 'diffuse_radiation', 'temperature_2m', 'relative_humidity_2m',
       'surface_pressure', 'wind_speed_10m', 'wind_speed_100m', 'wind_direction_100m', 'precipitation']


def fetch(url, path, binary=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for k in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'research-client'}), timeout=300).read()
            open(path, 'wb').write(data)
            return
        except Exception:
            time.sleep(10 * (k + 1))
    raise RuntimeError(url)


if __name__ == '__main__':
    for s, (la, lo) in SITES.items():
        for y in range(2015, 2025):
            u = (f'https://power.larc.nasa.gov/api/temporal/hourly/point?parameters={PARAMS}&community=RE&longitude={lo}'
                 f'&latitude={la}&start={y}0101&end={y}1231&format=CSV&time-standard=UTC')
            fetch(u, os.path.join(ROOT, '16_NASA_POWER_Uzbekiston', f'{s}_{y}.csv'))
        hv = ','.join(f'{v}_previous_day1' for v in NWP)
        fetch(f'https://previous-runs-api.open-meteo.com/v1/forecast?latitude={la}&longitude={lo}&start_date=2023-01-01'
              f'&end_date=2024-12-31&hourly={hv}&wind_speed_unit=ms&timezone=GMT',
              os.path.join(ROOT, '18_OpenMeteo_NWP_UZ', f'{s}_previous_day1_2023_2024.json'))
        if s != 'Nukus':
            fetch(f'https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?lat={la}&lon={lo}&startyear=2015&endyear=2023&pvcalculation=1'
                  f'&peakpower=1&loss=14&angle={round(la)}&aspect=0&outputformat=json&raddatabase=PVGIS-ERA5',
                  os.path.join(ROOT, '19_PVGIS_UZ', f'{s}_PVGIS_ERA5_2015_2023.json'))
    print('done')
