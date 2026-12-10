"""Figure 2 (English): structure of the multi-task LSTM/GRU forecasting system, redrawn after the authors' layout.
Output: natijalar/02_MTL/figures_en/fig1_architecture_en2.png"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'natijalar', '03_UZ', 'figures')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Palatino Linotype', 'Book Antiqua', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
NAVY = '#1f3b6e'


def box(ax, x, y, w, h, fc, ec, lw=1.3, r=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=11, lw=1.0, color='#222', **kw))


def sun(ax, x, y, s=0.17):
    for k in range(8):
        t = k * np.pi / 4
        ax.plot([x + 1.35 * s * np.cos(t), x + 1.8 * s * np.cos(t)], [y + 1.35 * s * np.sin(t), y + 1.8 * s * np.sin(t)],
                color='#f4a300', lw=1.2)
    ax.add_patch(Circle((x, y), s, fc='#ffc83d', ec='#f4a300', lw=1))


def panel(ax, x, y, w=0.55, h=0.32):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w + 0.1, y + h), (x + 0.1, y + h)], fc='#2f6fd6', ec='#123', lw=0.8))
    for i in range(1, 4):
        ax.plot([x + i * w / 4, x + i * w / 4 + 0.1], [y, y + h], color='white', lw=0.5)
    ax.plot([x + 0.05, x + w + 0.05], [y + h / 2, y + h / 2], color='white', lw=0.5)


def turbine(ax, x, y, s=0.55, c='#2b5ea7'):
    ax.plot([x, x], [y, y + s], color=c, lw=1.6)
    for t in (90, 210, 330):
        r = np.deg2rad(t)
        ax.plot([x, x + 0.33 * s * np.cos(r)], [y + s, y + s + 0.33 * s * np.sin(r)], color=c, lw=1.4)
    ax.add_patch(Circle((x, y + s), 0.035, fc=c, ec=c))


def database(ax, x, y, w=0.5, h=0.55, c='#2b6cb0'):
    for k in range(3):
        yy = y + k * h / 3
        ax.add_patch(Rectangle((x, yy), w, h / 3 - 0.03, fc='#4f8ad8', ec=c, lw=0.8))
    ax.add_patch(matplotlib.patches.Ellipse((x + w / 2, y + h - 0.03), w, 0.14, fc='#79a9e6', ec=c, lw=0.8))


def main():
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.set_xlim(0, 17); ax.set_ylim(0, 9.6); ax.axis('off')

    # title
    box(ax, 0.1, 9.0, 16.8, 0.5, NAVY, NAVY, r=0.15)
    ax.text(8.5, 9.25, 'Multi-task LSTM/GRU-based renewable energy forecasting system', color='white', ha='center',
            va='center', fontsize=14, fontweight='bold')

    # inputs (left)
    box(ax, 0.1, 7.35, 3.9, 1.3, '#e8f1fc', '#2b5ea7')
    database(ax, 0.4, 7.7)
    ax.text(1.25, 8.0, 'NASA POWER\n(Navoi, Tashkent,\nNukus) + NWP', fontsize=10.5, fontweight='bold', va='center')
    box(ax, 0.1, 5.5, 3.9, 1.5, '#eaf6e2', '#5a9a3c')
    sun(ax, 0.75, 6.6); panel(ax, 0.35, 5.8); turbine(ax, 1.55, 5.75)
    ax.text(2.05, 6.25, 'PV + wind\nphysical\nmodels', fontsize=10.5, fontweight='bold', va='center')
    box(ax, 0.1, 3.75, 3.9, 1.4, '#fff1e3', '#e8892b')
    ax.add_patch(Rectangle((0.35, 4.0), 0.6, 0.6, fc='white', ec='#2b5ea7', lw=1))
    ax.add_patch(Rectangle((0.35, 4.48), 0.6, 0.12, fc='#2b5ea7', ec='#2b5ea7'))
    for i in range(3):
        for j in range(2):
            ax.add_patch(Rectangle((0.42 + i * 0.17, 4.08 + j * 0.17), 0.1, 0.1, fc='#6aa0e6', ec='none'))
    sun(ax, 1.35, 4.45, 0.1)
    ax.text(1.62, 4.45, 'Input features\n(calendar, geometry,\nhistory, weather)', fontsize=9.5,
            fontweight='bold', va='center')
    for y in (8.0, 6.25, 4.45):
        ax.plot([4.0, 4.3], [y, y], color='#222', lw=1)
    ax.plot([4.3, 4.3], [4.45, 8.0], color='#222', lw=1)
    arrow(ax, (4.3, 6.25), (4.65, 6.25))

    # input window
    box(ax, 4.65, 4.9, 2.4, 2.9, '#e6eefc', '#2b5ea7')
    ax.text(5.85, 7.35, 'Input window', fontsize=11.5, fontweight='bold', ha='center')
    ax.text(5.85, 6.75, r'$X \in \mathbb{R}^{L \times F}$', fontsize=13, ha='center')
    xs = np.linspace(4.95, 6.75, 8); ys = 5.35 + np.array([0, 0.25, 0.15, 0.4, 0.3, 0.55, 0.5, 0.8])
    ax.plot(xs, ys, color='#2b5ea7', lw=1.2, marker='o', ms=3.5, mfc='white')
    ax.plot([4.9, 4.9, 6.85], [6.3, 5.15, 5.15], color='#222', lw=0.8)
    arrow(ax, (7.05, 6.25), (7.45, 6.25))

    # shared encoder
    box(ax, 7.45, 4.6, 3.5, 3.4, '#eaf6e2', '#5a9a3c')
    ax.text(9.2, 7.5, 'Shared encoder', fontsize=12, fontweight='bold', ha='center')
    ax.text(9.2, 7.05, 'LSTM / GRU', fontsize=11.5, fontweight='bold', ha='center')
    for i, (lab, x) in enumerate(((r'$h_1$', 7.75), (r'$h_2$', 8.55), (r'$h_L$', 10.05))):
        box(ax, x, 6.05, 0.6, 0.5, '#efe3f7', '#8e5bb5', r=0.08)
        ax.text(x + 0.3, 6.3, lab, ha='center', va='center', fontsize=12)
    ax.text(9.6, 6.3, '· · ·', ha='center', va='center', fontsize=13)
    box(ax, 8.2, 4.95, 2.0, 0.6, '#efe3f7', '#8e5bb5', r=0.1)
    ax.text(9.2, 5.25, 'LSTM/GRU', ha='center', va='center', fontsize=11, fontweight='bold')
    for x in (8.05, 8.85, 10.35):
        arrow(ax, (min(max(x, 8.4), 10.0), 5.55), (x, 6.05))
    arrow(ax, (7.6, 5.25), (8.2, 5.25)); arrow(ax, (10.2, 5.25), (10.8, 5.25))

    # heads
    heads = [(8.05, '#fff4d6', '#e0a800', 'Head 1', 'PV Navoi'), (6.3, '#e6eefc', '#2b5ea7', 'Head 2', 'PV Tashkent'),
             (4.5, '#f3e6fa', '#8e5bb5', 'Head 3', 'Wind Nukus')]
    for y, fc, ec, h, sub in heads:
        box(ax, 11.6, y - 0.5, 3.2, 1.0, fc, ec)
        ax.text(13.55, y + 0.12, h, fontsize=12, fontweight='bold', ha='center', va='center')
        ax.text(13.55, y - 0.25, sub, fontsize=9, ha='center', va='center')
        arrow(ax, (10.95, 6.3), (11.6, y))
        arrow(ax, (14.8, y), (15.4, y))
    sun(ax, 12.1, 8.3, 0.11); panel(ax, 11.85, 7.7, 0.45, 0.28)
    sun(ax, 12.1, 6.55, 0.11); panel(ax, 11.85, 5.95, 0.45, 0.28)
    turbine(ax, 12.15, 4.15, 0.5)
    for (y, _, _, _, _), k in zip(heads, (1, 2, 3)):
        box(ax, 15.4, y - 0.42, 1.4, 0.84, '#e6eefc', '#2b5ea7', r=0.1)
        ax.text(16.1, y, rf'$\hat{{y}}_{k}$', fontsize=15, ha='center', va='center')

    # parallel training
    box(ax, 4.65, 2.75, 8.3, 1.05, '#f3e6fa', '#8e5bb5')
    for k in range(3):
        box(ax, 5.05, 2.85 + k * 0.3, 0.75, 0.25, '#7b68d6', '#3d2e8c', lw=0.8, r=0.05)
        ax.add_patch(Circle((5.65, 2.975 + k * 0.3), 0.04, fc='#7ee07e'))
    ax.text(8.6, 3.43, 'Parallel training', fontsize=13, fontweight='bold', ha='center', va='center')
    ax.text(8.6, 3.03, 'P processes × thread budget, LPT queue', fontsize=9, ha='center', va='center')
    ax.plot([2.0, 2.0, 4.65], [3.75, 3.27, 3.27], color='#222', lw=1)
    arrow(ax, (12.95, 3.27), (13.55, 3.27))
    box(ax, 13.55, 2.8, 2.6, 0.95, '#e6eefc', '#2b5ea7', r=0.1)
    ax.text(14.85, 3.27, r'$\Sigma_k\,\hat{y}_k$' + ' (total)', fontsize=12, ha='center', va='center')

    # bottom panels
    def tag(x, y, w, t):
        box(ax, x, y, w, 0.42, NAVY, NAVY, r=0.08)
        ax.text(x + w / 2, y + 0.21, t, color='white', fontsize=11, fontweight='bold', ha='center', va='center')
    box(ax, 0.1, 0.1, 7.9, 2.35, 'white', '#2b5ea7')
    tag(0.35, 2.05, 1.9, 'Workflow')
    steps = ['Data', 'Pre-\nprocess', 'Features', 'MTL\nmodel', 'Training', 'Evalu-\nation']
    cols = ['#dbe8fb', '#dbe8fb', '#e2f3d8', '#efe3f7', '#fde2e2', '#dbe8fb']
    for i, (s_, c) in enumerate(zip(steps, cols)):
        x = 0.85 + i * 1.3
        ax.add_patch(Circle((x, 1.05), 0.5, fc=c, ec='#7a9cc6', lw=0.8))
        ax.text(x, 1.05, s_, fontsize=8, ha='center', va='center')
        if i < 5:
            arrow(ax, (x + 0.52, 1.05), (x + 0.78, 1.05))
    box(ax, 8.25, 0.1, 3.9, 2.35, 'white', '#2b5ea7')
    tag(8.5, 2.05, 1.9, 'Regimes')
    for i, (lab, t, fc, ec) in enumerate((('R1', 'issue-time data', '#dbe8fb', '#5b8fd6'),
                                          ('R2', 'observed weather (bound)', '#e2f3d8', '#5a9a3c'),
                                          ('R3', 'real day-ahead NWP', '#fff4d6', '#e0a800'),
                                          ('R4', 'weather + NWP-sized noise', '#f3e6fa', '#8e5bb5'))):
        y = 1.48 - i * 0.43
        box(ax, 8.45, y, 3.5, 0.36, fc, ec, r=0.06)
        ax.text(8.6, y + 0.18, lab, fontsize=10, fontweight='bold', va='center')
        ax.text(9.15, y + 0.18, t, fontsize=8.5, va='center')
    box(ax, 12.4, 0.1, 4.5, 2.35, 'white', '#2b5ea7')
    tag(12.65, 2.05, 1.9, 'Evaluation')
    for i, h in enumerate((0.25, 0.4, 0.55, 0.7)):
        ax.add_patch(Rectangle((12.7 + i * 0.17, 1.1), 0.12, h, fc='#2b6cb0'))
    ax.text(13.6, 1.4, r'RMSE, MAE, nRMSE, $R^2$', fontsize=10.5, va='center')
    for r_, c in ((0.3, '#e03131'), (0.2, 'white'), (0.1, '#e03131')):
        ax.add_patch(Circle((13.05, 0.6), r_, fc=c, ec='#e03131', lw=0.8))
    ax.text(13.6, 0.6, 'Diebold–Mariano (HLN),\nspeed-up, Amdahl fraction', fontsize=10, va='center')

    plt.savefig(os.path.join(OUT, 'fig2_architecture.png')); plt.savefig(os.path.join(OUT, 'fig2_architecture.pdf')); plt.close()


if __name__ == '__main__':
    main()
    print(os.path.join(OUT, 'fig2_architecture.png'))
