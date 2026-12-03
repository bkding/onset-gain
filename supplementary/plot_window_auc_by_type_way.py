import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reach_or_cue.config import FEATURE_SETS
from reach_or_cue.online import sign_flip_p

# Feature set labels.
LABELS = {'EMG': 'EMG', 'EEG': 'EEG', 'EEG+EMG': 'Fusion'}

# Series types: label, color, marker, x offset.
GROUPS = {'weight': ('Weight series (1–3 s gaps)', '#2a78d6', 'o', -0.17),
          'surface/mixed': ('Surface / mixed series (~10 s gaps)', '#eb6834', 's', 0.17)}

# Rest definitions, one per panel.
PANELS = (('all', 'All inter-trial rest'), ('matched', 'Matched rest: 1 s before the LED'))

# Colors.
INK     = '#0b0b0b'
INK_2   = '#52514e'
PAIR    = '#c9c8c3'
GRID    = '#e4e3df'
SURFACE = '#fcfcfb'


def main():
    folds = {'all': pd.read_csv(sys.argv[1]), 'matched': pd.read_csv(sys.argv[2])}
    out   = Path(sys.argv[3])
    tests = []
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    for ax, (key, title) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        subj = (folds[key].groupby(['participant', 'series_type', 'features'])['auc'].mean()
                .unstack('series_type'))
        n    = subj.index.get_level_values('participant').nunique()
        for i, fset in enumerate(FEATURE_SETS):
            s = subj.xs(fset, level='features')

            # Participant pairs and group means.
            for _, row in s.iterrows():
                ax.plot([i + GROUPS['weight'][3], i + GROUPS['surface/mixed'][3]],
                        [row['weight'], row['surface/mixed']], color=PAIR, lw=0.8, zorder=1)
            for stype, (name, color, marker, dx) in GROUPS.items():
                ax.scatter(np.full(len(s), i + dx), s[stype], s=22, color=color, marker=marker,
                           edgecolor='none', alpha=0.8, zorder=3,
                           label=name if (key, i) == (PANELS[0][0], 0) else None)
                ax.plot([i + dx - 0.11, i + dx + 0.11], [s[stype].mean()] * 2, color=color,
                        lw=2.4, zorder=4)

            # Paired difference, long minus weight.
            d = (s['surface/mixed'] - s['weight']).to_numpy()
            p = sign_flip_p(d)
            tests.append({'rest': key, 'features': fset, 'n': len(d),
                          'weight': s['weight'].mean(), 'surface_mixed': s['surface/mixed'].mean(),
                          'diff': d.mean(), 'n_positive': int((d > 0).sum()), 'p_two_sided': p})
            ax.text(i, 1.005, f'Δ {d.mean():+.3f}\n{int((d > 0).sum())}/{len(d)}, p = {p:.3g}',
                    color=INK_2, fontsize=7.5, ha='center', va='bottom')

        # Reference line and axes.
        ax.axhline(0.5, color=INK_2, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set_xticks(range(len(FEATURE_SETS)), [LABELS[f] for f in FEATURE_SETS], color=INK)
        ax.set_xlim(-0.5, len(FEATURE_SETS) - 0.5)
        ax.set_ylim(0.38, 1.08)
        ax.set_yticks(np.arange(0.4, 1.01, 0.1))
        ax.set_title(f'{title} (n = {n})', color=INK, fontsize=10, loc='left', pad=24)
        ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].set_ylabel('Window AUC, participant mean', color=INK_2)

    # Legend and note.
    fig.legend(loc='upper center', ncol=2, frameon=False, fontsize=9, labelcolor=INK_2,
               bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.02, 'Each dot is one participant, mean over held-out dev series of that '
             'type; lines join the same participant; bar = mean over participants. '
             'Δ = surface/mixed − weight, exact sign-flip test.', ha='center', color=INK_2,
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor=SURFACE)

    tests = pd.DataFrame(tests)
    tests.to_csv(out.with_suffix('.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(tests.to_string(index=False))


if __name__ == '__main__':
    main()
