"""Shared plotting style of the frequency-oracle study figures (Seaborn, colour-blind palette).

One place for everything a figure of the study must agree on:

  apply()            sns.set_theme(style='whitegrid', context='paper', palette='colorblind') + the rc values
  METHODS            method -> label, colour, marker, line style, filled, line width: the SAME method has the same
                     colour, marker and line style in every figure, whatever the dataset, protocol, attack or sweep
  series(names)      the entries of METHODS in plot order
  line(ax, ...)      one curve with a marker at every evaluated point; values beyond a symmetric limit are drawn at
                     the edge with their value written next to them
  panel_grid(...)    a figure whose panels all have the same size, with room for title, note and an outside legend
  finish(...)        shared legend below the panels, 300 DPI PNG
  DRAWN              (figure, method, colour, marker, line style, points) of every curve drawn in this process:
                     the manifest the colour and coverage checks read

A new figure script imports this module, calls apply(), takes its series from METHODS and saves with finish();
it then follows the conventions without further work. A new method is added to METHODS once.
"""
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

PALETTE = [matplotlib.colors.to_hex(c) for c in sns.color_palette('colorblind', 10)]
BLUE, ORANGE, GREEN, VERMILLION, PURPLE, TAN, PINK, GREY, YELLOW, SKY = PALETTE
DARK_RED = matplotlib.colors.to_hex(sns.color_palette('dark', 10)[3])        # the ten above are all taken
BLACK = '#000000'
INK, INK_SECONDARY = '#1a1a1a', '#4d4d4d'
DPI = 300

# sizes (points / inches), the same in every figure
FONT = {'title': 10.5, 'note': 7.6, 'label': 8.6, 'tick': 7.6, 'legend': 8.0, 'annot': 6.4}
LW, LW_REF, MS = 1.7, 1.2, 4.6
PANEL_W, PANEL_H = 3.15, 1.62              # one panel
GAP_W, GAP_H = 0.22, 0.30                  # between panels
LEFT, RIGHT = 0.78, 0.18                   # margins

# method -> style. Our models: solid line + filled marker = MSE threshold; dashed + open marker = fixed threshold.
# Blue = the study's detector (pooled beta, MSE threshold). Baselines: MLP dark red, FIAD orange, Diffstats green.
# References: no removal grey, perfect removal black. ring: a larger open marker on top of the other curves, so a curve
# that coincides with another one leaves both visible.
METHODS = {
    'Pooled beta + MSE threshold':   dict(label='Ours: pooled β, MSE threshold', color=BLUE, marker='o', ls='-', filled=True),
    'Pooled beta + fixed threshold': dict(label='Pooled β, fixed threshold', color=SKY, marker='o', ls='--', filled=False),
    'Fixed beta + MSE threshold':    dict(label='Trained at β = 0.05 only, MSE threshold', color=VERMILLION, marker='^', ls='-', filled=True),
    'Fixed beta + fixed threshold':  dict(label='Trained at β = 0.05 only, fixed threshold', color=TAN, marker='^', ls='--', filled=False),
    'Fixed eps + MSE threshold':     dict(label='Trained at ε = 1 only, MSE threshold', color=PURPLE, marker='D', ls='-', filled=True),
    'Fixed eps + fixed threshold':   dict(label='Trained at ε = 1 only, fixed threshold', color=PINK, marker='D', ls='--', filled=False),
    'MLP':                           dict(label='MLP', color=DARK_RED, marker='o', ls='-.', filled=False, lw=1.1, ring=True),
    'FIAD':                          dict(label='FIAD', color=ORANGE, marker='v', ls=(0, (5, 1.6)), filled=False),
    'Diffstats':                     dict(label='Diffstats', color=GREEN, marker='s', ls=(0, (1, 1.3)), filled=False),
    'No removal':                    dict(label='No removal (no defence)', color=GREY, marker='x', ls='-', filled=True, ref=True, lw=2.6),
    'Perfect removal':               dict(label='Perfect removal', color=BLACK, marker='', ls=(0, (1, 2.2)), filled=True, ref=True),
}
OURS = 'Pooled beta + MSE threshold'
MODEL_METHODS = [m for m, s in METHODS.items() if m not in ('MLP', 'FIAD', 'Diffstats') and not s.get('ref')]
BASELINES = ['MLP', 'FIAD', 'Diffstats']
REFERENCES = ['No removal', 'Perfect removal']

PROTOCOL_ORDER = ['OUE', 'HST_User', 'OLH_User', 'OLH_Server', 'HST_Server']
PROTOCOL_LABEL = {'OUE': 'OUE', 'OLH_Server': 'OLH-Server', 'HST_Server': 'HST-Server', 'HST_User': 'HST-User',
                  'OLH_User': 'OLH-User', 'RAPPOR': 'Bloom-filter RAPPOR'}
DATASET_ORDER = ['zipf', 'emoji', 'fire']
DATASET_LABEL = {'zipf': 'Zipf', 'emoji': 'Emoji', 'fire': 'Fire'}
ATTACK_ORDER = ['mga-a', 'apa']
ATTACK_LABEL = {'mga-a': 'MGA-A', 'apa': 'APA'}
PARAM_LABEL = {'epsilon': r'privacy budget $\varepsilon$', 'attacker_ratio': r'test fake-user share $\beta$',
               'splits': r"targets per fake user $r'$", 'target_set_size': r'target items $r$'}
PARAM_SYMBOL = {'epsilon': 'ε', 'attacker_ratio': 'β', 'splits': 'r′', 'target_set_size': 'r'}

DRAWN = []          # one dict per curve drawn (figure path filled in by finish)


def apply():
    sns.set_theme(style='whitegrid', context='paper', palette='colorblind', rc={
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'grid.color': '#e3e3e3', 'grid.linewidth': 0.6, 'axes.edgecolor': '#b5b5b5', 'axes.linewidth': 0.7,
        'axes.labelsize': FONT['label'], 'xtick.labelsize': FONT['tick'], 'ytick.labelsize': FONT['tick'],
        'legend.fontsize': FONT['legend'], 'legend.frameon': False, 'font.family': ['DejaVu Sans'],
        'axes.labelcolor': INK, 'xtick.color': INK_SECONDARY, 'ytick.color': INK_SECONDARY, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': LW, 'lines.markersize': MS,
        'savefig.dpi': DPI, 'mathtext.default': 'regular'})


def method(name):
    return METHODS[name]


def series(names):
    """(method, style) in the given order; unknown names raise, so a figure cannot invent a colour."""
    return [(n, METHODS[n]) for n in names]


def line(ax, x, y, name, lim=None, label=None, floor=None, color=None, record=True):
    """The curve of method `name`: a marker at every evaluated point. lim: symmetric limit, values beyond it are
    drawn at the edge with an arrow marker and their value. floor: (log axes) values <= 0 are drawn at `floor` with
    an open marker and '0' written next to them. color/label override only for curves that are not methods
    (one line per test beta)."""
    st = METHODS.get(name, {})
    c = color or st.get('color', BLACK)
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    ref = st.get('ref', False)
    mk = st.get('marker', 'o')
    kw = dict(color=c, ls=st.get('ls', '-'), lw=st.get('lw', LW_REF if ref else LW), marker=mk or None,
              ms=MS * (0.85 if ref else 1.65 if st.get('ring') else 1.0),
              mfc='none' if st.get('ring') else c if st.get('filled', True) else 'white', mec=c, mew=1.1,
              zorder=5 if st.get('ring') else 2 if ref else (4 if st.get('filled', True) else 3), label=label or st.get('label', name))
    yy = y.copy()
    if floor is not None:
        yy = np.where(np.isfinite(y) & (y <= 0), floor, y)
    if lim is not None:
        yy = np.clip(yy, -lim, lim)
    ax.plot(x, yy, **kw)
    if lim is not None:
        stack = ax.__dict__.setdefault('_edge_notes', {})      # values already written at this x and edge of the panel
        for xi, yi in zip(x, y):
            if np.isfinite(yi) and abs(yi) > lim:
                up = yi > 0
                ax.plot([xi], [np.sign(yi) * lim], marker='^' if up else 'v', ms=MS + 2.2, color=c, zorder=6, ls='none')
                seen = stack.setdefault((round(float(xi), 6), up), [])
                if f'{yi:+.1f}' in seen:                       # coinciding curves: the value is written once
                    continue
                k = len(seen)
                seen.append(f'{yi:+.1f}')
                # written upright along the edge, towards the inside of the panel; a second value at the same point
                # goes further in, so neighbouring points (0.05 / 0.06) and coinciding curves stay readable
                ax.annotate(f'{yi:+.1f}'.replace('-', '−'), (xi, np.sign(yi) * lim), textcoords='offset points',
                            xytext=(0, (-7 - 21 * k) if up else (6 + 21 * k)), ha='center', va='top' if up else 'bottom',
                            rotation=90, fontsize=FONT['annot'], color=c, zorder=7,
                            bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.8))
    if floor is not None:
        for xi, yi in zip(x, y):
            if np.isfinite(yi) and yi <= 0:
                ax.annotate('0', (xi, floor), textcoords='offset points', xytext=(0, 5), ha='center',
                            fontsize=FONT['annot'], color=c)
    if record:
        DRAWN.append(dict(ax=ax, method=name, label=kw['label'], color=matplotlib.colors.to_hex(c), marker=mk,
                          linestyle=str(st.get('ls', '-')), points=int(np.isfinite(y).sum())))


def legend_ncol(w):
    return max(1, int(w // 3.2))


def fit_lines(text, chars, width, size, weight='normal'):
    """`text` wrapped at `chars` characters, or at fewer when a line would be wider than `width` inches."""
    font = FontProperties(family=plt.rcParams['font.family'], weight=weight, size=size)
    while True:
        lines = textwrap.wrap(text, chars)
        if chars <= 20 or all(TextPath((0, 0), line, prop=font).get_extents().x1 / 72 <= width for line in lines):
            return lines
        chars -= 1


def panel_grid(nrows, ncols, title, note, n_legend=6, sharey='row', gap_w=GAP_W):
    """A figure of nrows x ncols panels of the fixed panel size, with the title and the wrapped note above and
    room below for a legend of `n_legend` entries. gap_w: horizontal gap in inches (wider when every panel has its
    own y axis label). Returns fig, axes (2-D)."""
    apply()
    w = LEFT + ncols * PANEL_W + (ncols - 1) * gap_w + RIGHT
    legend_rows = int(np.ceil(n_legend / legend_ncol(w)))
    room = w - LEFT * 0.25 - 0.1
    title_lines = fit_lines(title, int(w * 11.5), room, FONT['title'], 'bold')
    note_lines = fit_lines(note, int(w * 16.5), room, FONT['note']) if note else []
    top = 0.16 + 0.19 * len(title_lines) + 0.135 * len(note_lines) + 0.16
    bottom = 0.46 + 0.19 * legend_rows + 0.12
    h = top + nrows * PANEL_H + (nrows - 1) * GAP_H + bottom
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), sharey=sharey, squeeze=False)
    fig.subplots_adjust(left=LEFT / w, right=1 - RIGHT / w, top=1 - top / h, bottom=bottom / h,
                        wspace=gap_w / PANEL_W, hspace=GAP_H / PANEL_H)
    fig.text(LEFT / w * 0.25, 1 - 0.12 / h, '\n'.join(title_lines), fontsize=FONT['title'], fontweight='bold',
             va='top', ha='left', color=INK)
    if note_lines:
        fig.text(LEFT / w * 0.25, 1 - (0.16 + 0.19 * len(title_lines) + 0.03) / h, '\n'.join(note_lines),
                 fontsize=FONT['note'], va='top', ha='left', color=INK_SECONDARY, linespacing=1.25)
    fig._legend_rows = legend_rows
    return fig, axes


def data_ticks(ax, values, min_gap=0.07):
    """A tick at every evaluated value; a label only where it does not collide with its neighbour (0.05 / 0.06)."""
    ticks = sorted(set(float(v) for v in values))
    if not ticks:
        return
    ax.set_xticks(ticks)
    if len(ticks) < 2:
        ax.set_xticklabels([f'{t:g}' for t in ticks])
        return
    pos = (np.asarray(ticks) - ticks[0]) / (ticks[-1] - ticks[0])
    keep = [0]
    for i in range(1, len(ticks)):
        if pos[i] - pos[keep[-1]] >= min_gap:
            keep.append(i)
        elif i == len(ticks) - 1:
            keep[-1] = i
    ax.set_xticklabels([f'{t:g}' if i in keep else '' for i, t in enumerate(ticks)])
    pad = 0.045 * (ticks[-1] - ticks[0])
    ax.set_xlim(ticks[0] - pad, ticks[-1] + pad)


def legend_entries(axes):
    """Unique (handle, label) over the axes, in METHODS order first, then anything else in drawing order."""
    found = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            found.setdefault(l, h)
    order = [s['label'] for s in METHODS.values() if s['label'] in found]
    order += [l for l in found if l not in order]
    return [found[l] for l in order], order


def finish(fig, axes, path, ncol=None):
    """Shared legend below the panels (outside the plot area) and the 300 DPI PNG; the curves drawn on these axes
    are filed under `path` in DRAWN."""
    handles, labels = legend_entries(axes)
    w, h = fig.get_size_inches()
    if handles:
        ncol = ncol or min(len(labels), legend_ncol(w))
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.06 / h), ncol=ncol,
                   fontsize=FONT['legend'], frameon=False, handlelength=2.6, columnspacing=1.6)
    own = set(np.ravel(axes).tolist())
    for rec in DRAWN:
        if rec.get('ax') in own:
            rec['figure'] = path
            rec.pop('ax')
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def manifest():
    """DRAWN as rows (figure, method, label, color, marker, linestyle, points); curves of the same method in the
    several panels of a figure collapse to one row with the largest number of points."""
    rows = {}
    for r in DRAWN:
        if 'figure' not in r:
            continue
        k = (r['figure'], r['method'])
        if k not in rows or r['points'] > rows[k]['points']:
            rows[k] = {x: r[x] for x in ('figure', 'method', 'label', 'color', 'marker', 'linestyle', 'points')}
    return list(rows.values())
