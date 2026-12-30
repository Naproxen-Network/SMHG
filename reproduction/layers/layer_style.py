"""Common style and axis formatting for SI Figs. S13–S49."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, FuncFormatter, AutoMinorLocator
import numpy as np
ORDER = ['SocioPatterns_School', 'BBC_Pandemic', 'Web_of_Life', 'IWDB_Food_Web',
         'HCP_Brain', 'NeuroData_Connectome', 'London_Transport', 'European_Air',
         'HS', 'IMDB', 'MAG-10']
TEAL, AMBER = '#009B9F', '#EF9900'
WIDTH, SIDE, LEFT, RIGHT, HEADER, BOTTOM, PITCH = 22., 3.8, 1.1, 1.15, 1.75, .95, 5.3
GAP = (WIDTH - LEFT - RIGHT - 4 * SIDE) / 3
ROWS = 3


ANNOT = font_manager.FontProperties(family="DejaVu Sans", weight="bold")
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 18, 'mathtext.fontset': 'stix', 'axes.labelsize': 21,
    'xtick.labelsize': 16, 'ytick.labelsize': 16,
    'axes.linewidth': 1.2, 'xtick.major.width': 1.1, 'ytick.major.width': 1.1,
    'xtick.minor.width': .7, 'ytick.minor.width': .7,
    'xtick.major.size': 4.5, 'ytick.major.size': 4.5,
    'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'axes.labelpad': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white', 'legend.frameon': False,
})


def fmt(value, pos=None):
    if abs(value) < 1e-10:
        return '0'
    if abs(value) >= 1000:
        return f'{value:,.0f}'
    return f'{value:.3g}'


def axis(fig, x, y, height):
    a = fig.add_axes([x / WIDTH, y / height, SIDE / WIDTH, SIDE / height])
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.yaxis.set_major_locator(MaxNLocator(5))
    for v in [a.xaxis, a.yaxis]:
        v.set_major_formatter(FuncFormatter(fmt))
        v.set_minor_locator(AutoMinorLocator(2))
    return a


def pair_text(a, la, lb):
    label = f'{la} / {lb}'
    if len(label) > 28:
        label = f'{la}\n/ {lb}'
    a.text(.04, .96, label, transform=a.transAxes, fontproperties=ANNOT,
           fontsize=19, ha='left', va='top', linespacing=1.05,
           bbox=dict(facecolor='white', edgecolor='none', alpha=.88, pad=2.))
