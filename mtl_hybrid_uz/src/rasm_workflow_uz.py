"""Figure 1: overall research workflow (Uzbekistan-only revision) -> natijalar/03_UZ/figures/fig1_workflow.png."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'natijalar', '03_UZ', 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Palatino Linotype', 'Book Antiqua', 'DejaVu Serif'],
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})

STAGES = [
    ('Stage 1\nData acquisition', '#fff4e5',
     'NASA POWER hourly (Navoi, Tashkent, Nukus, 2015–2024); day-ahead NWP (Open-Meteo, 2024);\n'
     'validation reference: PVGIS-ERA5 hourly PV for Navoi and Tashkent (2015–2023)'),
    ('Stage 2\nPreprocessing', '#fff4e5',
     'UTC alignment, quality check (0% missing), capacity-factor normalisation,\n'
     'daily energy by local-day summation (UTC+5)'),
    ('Stage 3\nPhysical modelling\nand validation', '#fff4e5',
     'PV: solar position, isotropic POA irradiance, NOCT; wind: shear, air density, power curve;\n'
     'check against PVGIS-ERA5; parameter sensitivity'),
    ('Stage 4\nInputs and regimes', '#e8f0fe',
     'calendar, solar geometry, generation and weather history up to t − h;\n'
     'R1 issue-time data, R2 observed weather, R3 real day-ahead NWP, R4 noisy weather'),
    ('Stage 5\nForecasting models', '#dcedc8',
     'MTL-LSTM/GRU (shared encoder, 3 heads), MTL-DWA, quantile MTL; STL per source;\n'
     'baselines: LightGBM, XGBoost, TCN, Transformer, persistence; 5 seeds'),
    ('Stage 6\nParallel training', '#f3e5f5',
     'P worker processes, thread budget n = C/P (rounded down), LPT vs FIFO queue, P = 1–4;\n'
     'large-batch training with linear learning-rate scaling and warm-up'),
    ('Stage 7\nEvaluation', '#eceff1',
     'RMSE, MAE, nRMSE, R², skill; Diebold–Mariano (Newey–West, HLN) with Holm correction;\n'
     'rolling origin, prediction intervals (PICP, Winkler), training and inference cost'),
]


def main():
    n = len(STAGES)
    h, gap = 0.82, 0.30
    H = n * h + (n - 1) * gap
    fig, ax = plt.subplots(figsize=(7.6, 6.8))
    ax.set_xlim(0, 10.2); ax.set_ylim(-0.05, H + 0.05); ax.axis('off')
    for i, (name, fc, det) in enumerate(STAGES):
        y = H - (i + 1) * h - i * gap
        ax.add_patch(FancyBboxPatch((0.05, y), 2.25, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc=fc, ec='#444', lw=0.9))
        ax.text(1.175, y + h / 2, name, ha='center', va='center', fontsize=8.0, fontweight='bold')
        ax.add_patch(FancyBboxPatch((2.6, y), 7.55, h, boxstyle='round,pad=0.02,rounding_size=0.06', fc='white', ec='#888', lw=0.7))
        ax.text(2.72, y + h / 2, det, ha='left', va='center', fontsize=6.6, linespacing=1.45)
        ax.add_patch(FancyArrowPatch((2.3, y + h / 2), (2.6, y + h / 2), arrowstyle='-', lw=0.7, color='#888'))
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((1.175, y - 0.02), (1.175, y - gap + 0.02), arrowstyle='-|>', mutation_scale=10,
                                         lw=0.9, color='#444'))
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(OUT, f'fig1_workflow.{ext}'))
    plt.close()


if __name__ == '__main__':
    main()
    print(os.path.join(OUT, 'fig1_workflow.png'))
