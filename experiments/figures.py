"""Draw the Olmo 3 and Mem0 figures in the current paper, using archived observations."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures'
R = ROOT / 'results/v2'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'tools/cache/matplotlib'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

INK, GREY, GRID, LIGHT = '#222222', '#474747', '#DFDFDF', '#EAEAEA'
MEMORY = LinearSegmentedColormap.from_list('recall', [
    '#F6F3F8', '#E4DBEE', '#BDABD3', '#876BA8', '#624386', '#3E255D'], N=601)

plt.rcParams.update({
    'font.size': 9, 'font.family': 'STIXGeneral', 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.spines.bottom': False,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.axisbelow': True,
    'xtick.color': GREY, 'ytick.color': GREY,
    'xtick.major.size': 0, 'ytick.major.size': 0,
    'axes.titlesize': 10.7, 'axes.titleweight': 'normal',
    'grid.linewidth': 0.48, 'grid.color': GRID,
})


def rows(path):
    with (R/path).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def label_color(color):
    """Select the higher-contrast ink using relative luminance."""
    rgb = np.asarray(to_rgb(color))
    lum = np.where(rgb <= 0.04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    return 'white' if lum @ [0.2126, 0.7152, 0.0722] < .179 else 'black'


def pilot():
    # Use a dedicated filename so regenerating the historical v1 paper cannot
    # replace the first panel in the current paper.
    instruct, think = '#333333', '#2756A4'
    fig, axes = plt.subplots(1, 2, figsize=(6.12, 1.63), sharey=True)
    fig.subplots_adjust(left=.092, right=.997, bottom=.169, top=.685, wspace=.095)
    for ax, folder, title in zip(axes, ('', 'equation'),
                                 ('(a) Original prompt', '(b) Equation requested')):
        data = []
        for tag in ('instruct', 'think'):
            path = R.parent/'s10'/folder/(tag+'.jsonl')
            data.append([json.loads(s) for s in path.read_text().splitlines()])
        assert [len(records) for records in data] == [12, 12]
        ax.set(xlim=(.42, 12.58), xticks=range(1, 13), yscale='log', ylim=(3, 7400))
        ax.set_yticks([5, 50, 500, 5000], ['5', '50', '500', '5,000'])
        ax.minorticks_off()
        ax.tick_params(labelsize=9, pad=3.0)
        ax.grid(axis='y')
        ax.tick_params(length=2, width=.55)
        for spine in ax.spines.values():
            spine.set(visible=True, linewidth=.6, edgecolor=INK)
        ax.set_title(title, pad=3.5)
        for k, (a, b) in enumerate(zip(*data), 1):
            assert a['item'] == b['item'] == k and a['user_prompt'] == b['user_prompt']
            ax.plot([k, k], [a['tokens_predicted'], b['tokens_predicted']],
                    lw=.8, color='#B1B1B1', zorder=1)
            for r, color, marker in [(a, instruct, 'o'), (b, think, 's')]:
                ax.plot(k, r['tokens_predicted'], ls='none', marker=marker, ms=4.6,
                        mfc=color if r['correct'] else 'white', mec=color, mew=1.15, zorder=2)
    def key(marker, color, fill=True):
        return Line2D([], [], ls='none', marker=marker, ms=5, mec=color,
                      mew=1.05, mfc=color if fill else 'white')
    fig.legend([key('o', instruct), key('s', think), key('o', INK, False)],
               ['Instruct', 'Think', 'Incorrect or missing'], loc='upper right',
               ncol=3, frameon=False, handlelength=1, handletextpad=.28, columnspacing=1.35,
               fontsize=9, borderaxespad=0, bbox_to_anchor=(.985, .985))
    fig.text(.011, .903, 'Tokens (log scale)', fontsize=9)
    save(fig, 'olmo-tokens')


def units():
    rose, green = '#D98990', '#8EB685'
    rose_ink, green_ink = '#8C343E', '#346140'
    data = rows('s10/units/scores.csv')
    dollars, cents = [{int(r['item']): r for r in data if r['mode'] == 'equation_'+unit}
                      for unit in ('dollars', 'cents')]
    assert len(dollars) == len(cents) == 192
    labels = rows('s10/units/error_review.csv')
    assert {(r['mode'], r['item']) for r in labels} == {
        (r['mode'], r['item']) for r in data if r['correct'] == 'False'}
    changes = np.sort([int(cents[k]['generated_tokens'])-int(dollars[k]['generated_tokens'])
                       for k in dollars])
    fig = plt.figure(figsize=(6.27, 1.86))
    ax = fig.add_axes([.075, .248, .388, .568])
    ax.set_title('(a) Change in generated tokens', pad=9.5)
    ax.axhline(0, color=GREY, lw=.65, zorder=3)
    for values, color, edge in ((np.minimum(changes, 0), green, green_ink),
                                (np.maximum(changes, 0), rose, rose_ink)):
        ax.stairs(values, np.arange(.5, 193), fill=True, facecolor=color,
                  edgecolor=edge, linewidth=.5)
    ax.set_xticks([1, 48, 96, 144, 192])
    ax.set_yticks([-400, -200, 0, 200])
    ax.set(xlim=(.5, 192.5), ylim=(-410, 210))
    ax.set_xlabel('Items ranked by change', fontsize=9.2, labelpad=2.8)
    ax.tick_params(labelsize=9, pad=3)
    ax.grid(axis='y')
    for spine in ax.spines.values():
        spine.set(visible=True, linewidth=.6, edgecolor=INK)
    ax.tick_params(length=2, width=.55)
    ax.text(.05, .79, f'{sum(changes < 0)} decreases', color=green_ink,
            transform=ax.transAxes, fontsize=8.7, weight='bold')
    ax.text(.95, .115, f'{sum(changes > 0)} increases', color=rose_ink,
            transform=ax.transAxes, fontsize=8.7, ha='right', weight='bold')

    ax = fig.add_axes([.534, .225, .46, .591])
    ax.set_title('(b) First error in the solution', pad=9.5)
    types = [('monetary_input', 'Money amount'), ('arithmetic', 'Arithmetic'),
             ('relation', 'Price relation')]
    ax.plot([0, 0], [-2.52, .22], color=GREY, lw=.55)
    for y, (kind, label) in enumerate(types):
        for j, (tag, color) in enumerate(zip(['equation_dollars', 'equation_cents'], [rose, green])):
            n = sum(r['mode'] == tag and r['posthoc_first_uncorrected_error'] == kind
                    for r in labels)
            pos = -y-.31*j
            ax.barh(pos, n, color=color, height=.254, edgecolor=GREY, linewidth=.55)
            ax.text(n+.20, pos, str(n), va='center', color=INK, fontsize=9.1)
        ax.text(-.4, -y-.155, label, ha='right', va='center', fontsize=9.1)
    ax.set(xlim=(-10.2, 10.35), ylim=(-2.58, .26))
    ax.axis('off')
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec=GREY, lw=.55, label=l)
                        for c, l in [(rose, 'Dollar input'), (green, 'Cent input')]],
               loc='lower center', ncol=2, frameon=False, handletextpad=.45,
               columnspacing=1.6, handlelength=1.12, handleheight=.83,
               fontsize=9, bbox_to_anchor=(.767, .051), borderaxespad=0)
    save(fig, 'unit-effects')



def memory():
    info = json.loads((R/'s24/summary.json').read_text())['results']
    stages = ['initial', 'parallel', 'revision', 'distractor', 'repeat',
              'withdraw', 'untouched', 'reinstate']
    ticks = ['Initial', 'Second', 'Change', 'Email', 'Repeat', 'Clear', 'Other', 'Reset']
    modes = ['none', 'history', 'raw', 'native', 'append', 'current', 'guard', 'field']
    titles = ['No evidence', 'Full history', 'Raw', 'Native', 'Append', 'Current', 'Guard', 'Field']
    fig = plt.figure(figsize=(6.27, 2.34))
    ax = fig.add_axes([.142, .05, .669, .82])
    ax.set(xlim=(0, 8), ylim=(8, 0))
    ax.axis('off')
    for j, t in enumerate(ticks):
        ax.text(j+.5, -.58, t, ha='center', va='center', fontsize=9.15, weight='bold')
    ax.text(8.57, -.58, 'Total', ha='center', va='center', fontsize=9.15, weight='bold')
    for i, (k, name) in enumerate(zip(modes, titles)):
        stats = info[k]
        assert sum(stats['by_stage'].values()) == stats['correct']
        ax.text(-.18, i+.5, name, ha='right', va='center', fontsize=9.15)
        ax.text(8.57, i+.5, str(stats['correct']), ha='center', va='center',
                weight='bold', fontsize=9.25)
        for j, s in enumerate(stages):
            n = stats['by_stage'][s]
            assert 0 <= n <= 12
            color = MEMORY(n/12)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color, lw=0))
            ax.text(j+.5, i+.5, str(n), ha='center', va='center',
                    color=label_color(color), fontsize=9.25)
    for k in range(1, 8):
        ax.axvline(k, color='white', lw=1)
        ax.axhline(k, color='white', lw=1)
    ax.add_patch(Rectangle((0, 0), 8, 8, edgecolor=INK, facecolor='none',
                           lw=.55, clip_on=False, zorder=3))
    ax.plot([-1.66, 9.1], [6, 6], color=INK, lw=.8, clip_on=False, zorder=4)
    # Draw the ramp as vector bands to keep all text and geometry in PDF space.
    cb = fig.add_axes([.914, .05, .0185, .82])
    cb.set(xlim=(0, 1), ylim=(0, 100), xticks=[], yticks=[0, 25, 50, 75, 100])
    cb.yaxis.tick_right()
    cb.tick_params(axis='y', labelsize=8.7, length=2, pad=2, width=.5, colors=INK)
    cb.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
    for idx in range(200):
        cb.add_patch(Rectangle((0, idx/2), 1, 1.35, facecolor=MEMORY(idx/199), lw=0,
                               antialiased=False))
    for spine in cb.spines.values():
        spine.set(visible=True, linewidth=.5, edgecolor=INK)
    save(fig, 'mem0-stages')


if __name__ == '__main__':
    pilot()
    units()
    memory()
