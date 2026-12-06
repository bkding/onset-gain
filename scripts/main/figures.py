import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

# Datasets and panel titles.
DATASETS = ('way', 'thapa', 'kueper')
NAMES    = {'way': 'WAY-EEG-GAL (cued)', 'thapa': 'Thapa (tone-paced)',
            'kueper': 'Kueper (self-paced)'}

# Colours per entity, shared by all figures.
COL = {'Timing': '#191919', 'EEG': '#257de0', 'EMG': '#f47230', 'Timing + EEG': '#00b894',
       'EEGNet': '#6a4ce2', 'Injected': '#ec4647', 'EEG over timing and EMG': '#008a17',
       'Random': '#9c9c9c', 'Cue': '#b8860b', 'EOG': '#8c564b', 'EEG and EMG': '#d1495b'}

# Hit-window ends of the detection curve, s.
ENDS = {'end-0.20': -0.2, 'end-0.10': -0.1, 'end+0.00': 0.0, 'end+0.15': 0.15, 'end+0.30': 0.3,
        'end+0.50': 0.5, 'end+1.00': 1.0}
RATE = 1.0 # false alarms per min

# Injected amplitude shown in the gain figure, uV.
SHOWN_AMP = 2


def main():
    parser = argparse.ArgumentParser(description='Main figures of the paper from the tables of '
                                                 'tables.py.')
    parser.add_argument('tables', help='output folder of tables.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    tab = Path(args.tables)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    read = lambda name, **kw: (pd.read_csv(tab / f'{name}.csv', **kw)
                               if (tab / f'{name}.csv').exists() else None)
    inj  = read('injection', dtype={'key': str})
    figs = {'gain':      gain(read('gain', dtype={'key': str}), inj),
            'detection': detection(read('detection'))}
    if read('window_auc') is not None:
        figs['window_auc'] = window_auc(read('window_auc'))
    if read('deconvolution') is not None:
        figs['deconvolution'] = deconvolution(read('deconvolution'))
    for name, fig in figs.items():
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        fig.savefig(out / f'{name}.png', dpi=220, bbox_inches='tight')
        plt.close(fig)


def window_auc(auc):
    panels = {'way':    [('matched', 'Cue (LED on)', 'Cue'), ('matched', 'EMG', 'EMG'),
                         ('matched', 'EEG', 'EEG'), ('matched', 'EEG+EMG', 'EEG and EMG')],
              'thapa':  [(rest, model, c) for rest in ('pre', 'post', 'all')
                         for model, c in (('Cue (tone on)', 'Cue'), ('EEG', 'EEG'),
                                          ('EOG', 'EOG'))],
              'kueper': [('all', 'Time since last movement', 'Cue'), ('all', 'EEG', 'EEG')]}
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True,
                             gridspec_kw={'width_ratios': (5, 10, 3)})
    for ax, ds in zip(axes, DATASETS):
        rows = panels[ds] + [('risk set', 'Time (timing model folds)', 'Timing')]
        for i, (rest, model, c) in enumerate(rows):
            r = auc[(auc['dataset'] == ds) & (auc['rest'] == rest) & (auc['model'] == model)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(i, r['auc'], yerr=[[r['auc'] - r['ci_low']], [r['ci_high'] - r['auc']]],
                        fmt='o', color=COL[c], markersize=4, capsize=2, linewidth=1.0)
        shown  = ('pre', 'post', 'all') if ds == 'thapa' else ()
        labels = [_short(model) + (f'\n{rest}' if rest in shown else '')
                  for rest, model, _ in rows]
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(labels, fontsize=6, rotation=90)
        ax.axhline(0.5, color='#bbbbbb', linewidth=0.8, linestyle=':')
        ax.set_ylim(0.4, 1.0)
        ax.set_title(NAMES[ds], fontsize=7.5)
        ax.tick_params(labelsize=7)
        _style(ax)
    axes[0].set_ylabel('window AUC (held-out runs)', fontsize=7.5)
    fig.tight_layout()
    return fig


def gain(g, inj):
    sets = [ds for ds in DATASETS if ds in set(g['dataset'])]
    fig, axes = plt.subplots(1, len(sets), figsize=(1.9 * len(sets), 2.3), sharey=True,
                             squeeze=False)
    axes = axes[0]
    g = g.assign(u=pd.to_numeric(g['key'], errors='coerce'))
    if inj is not None:
        inj = inj.assign(u=pd.to_numeric(inj['key'], errors='coerce'))
    for ax, ds in zip(axes, sets):
        d = g[g['dataset'] == ds]
        ax.axvspan(0.0, 1.05, color='#f2f2f2', zorder=0)
        ax.axhline(0, color=COL['Timing'], linewidth=1.0, zorder=1)
        series = [('EEG over timing', 'EEG', 'o', 'EEG (linear) over timing')]
        if ds == 'way':
            series += [('EMG over timing', 'EMG', 's', 'EMG over timing (positive control)'),
                       ('EEG over timing and EMG', 'EEG over timing and EMG', '^',
                        'EEG over timing + EMG')]
        for q, c, mk, label in series:
            s = d[d['quantity'] == q].dropna(subset=['u']).sort_values('u')
            ax.fill_between(s['u'], s['ci_low'], s['ci_high'], color=COL[c], alpha=0.18,
                            linewidth=0)
            ax.plot(s['u'], s['mean'], color=COL[c], linewidth=1.6, marker=mk, markersize=3.5,
                    label=label)
        s = d[d['quantity'] == 'EEGNet over timing'].sort_values('u')
        ax.errorbar(s['u'] + 0.03, s['mean'], yerr=[s['mean'] - s['ci_low'],
                                                     s['ci_high'] - s['mean']],
                    fmt='D', color=COL['EEGNet'], markersize=4, capsize=2, linewidth=1.0,
                    label='EEGNet over timing')
        s = (inj[(inj['dataset'] == ds) & (inj['amp'] == SHOWN_AMP)].sort_values('u')
             if inj is not None else [])
        if len(s):
            ax.errorbar(s['u'] - 0.03, s['dI_injected'],
                        yerr=[s['dI_injected'] - s['injected_ci_low'],
                              s['injected_ci_high'] - s['dI_injected']],
                        fmt='v', color=COL['Injected'], markersize=4, capsize=2, linewidth=1.0,
                        label=f'EEG + injected {SHOWN_AMP} µV potential')
        t0 = d[(d['quantity'] == 'Timing') & (d['key'] == '+0.00')]['mean'].iloc[0]
        ax.set_yscale('symlog', linthresh=0.3, linscale=1.0)
        ax.set_ylim(-0.5, 8)
        ax.set_yticks([-0.3, 0, 0.1, 0.3, 1, 3])
        ax.set_yticklabels(['-0.3', '0', '0.1', '0.3', '1', '3'])
        ax.set_xlim(-1.08, 1.05)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_title(f'{NAMES[ds]}\ntiming alone at u = 0: {t0:.1f} bits', fontsize=7)
        ax.set_xlabel('lead time u (s)', fontsize=7.5)
        ax.tick_params(labelsize=7)
        _style(ax)
    axes[0].set_ylabel('ΔI over timing baseline\n(bits/trial, symlog)', fontsize=7.5)
    axes[0].text(0.35, -0.45, 'after onset', fontsize=6.5, color='#666666')
    _legend(fig, axes)
    return fig


def detection(cells):
    sets = [ds for ds in DATASETS if ds in set(cells['dataset'])]
    fig, axes = plt.subplots(1, len(sets), figsize=(1.9 * len(sets), 2.3), sharey=True,
                             squeeze=False)
    axes = axes[0]
    for ax, ds in zip(axes, sets):
        d = cells[(cells['dataset'] == ds) & (cells['rate'] == RATE) & cells['window'].isin(ENDS)]
        d = d.assign(x=d['window'].map(ENDS)).sort_values('x')
        dets = [('Time', 'Timing', 'timing'), ('EEG', 'EEG', 'EEG (linear)'),
                ('Time+EEG', 'Timing + EEG', 'timing + EEG'), ('EEGNet', 'EEGNet', 'EEGNet')]
        if ds == 'way':
            dets.append(('EMG', 'EMG', 'EMG (linear)'))
        for name, c, label in dets:
            s = d[d['detector'] == name]
            ax.fill_between(s['x'], s['ci_low'], s['ci_high'], color=COL[c], alpha=0.15,
                            linewidth=0)
            ax.plot(s['x'], s['detect'], color=COL[c], linewidth=1.6, marker='o', markersize=3,
                    label=label)
        s = d[d['detector'] == 'Time']
        ax.plot(s['x'], s['random'], color=COL['Random'], linewidth=1.2, linestyle='--',
                label='rate-matched random (for timing)')
        ax.axvline(0, color='#bbbbbb', linewidth=0.8, linestyle=':')
        ax.set_ylim(0, 100)
        ax.set_xticks([-0.2, 0, 0.5, 1.0])
        ax.set_xticklabels(['-0.2', '0', '0.5', '1'])
        ax.set_title(NAMES[ds], fontsize=8)
        ax.set_xlabel('hit-window end e (s)', fontsize=7.5)
        ax.tick_params(labelsize=7)
        _style(ax)
    axes[0].set_ylabel(f'onsets detected (%)\nat ≤{RATE:g} false alarm/min', fontsize=7.5)
    _legend(fig, axes)
    return fig


def deconvolution(dec):
    parts = [('d_led', 'cue'), ('d_hand_pre', 'before onset'), ('d_hand_post', 'after onset')]
    dec = dec[dec['subset'] == 'all']
    fig, axes = plt.subplots(1, 2, figsize=(4.2, 2.2), sharey=True)
    for ax, ds in zip(axes, ('way', 'thapa')):
        d = dec[dec['dataset'] == ds].set_index('quantity')
        for i, (q, label) in enumerate(parts):
            r = d.loc[q]
            ax.bar(i, 100 * r['mean'], color=COL['EEG'], alpha=0.8, width=0.6)
            ax.text(i, 100 * r['mean'], f"{int(r['n_positive'])}/{int(r['n'])}", ha='center',
                    va='bottom', fontsize=6)
        ax.set_xticks(range(len(parts)))
        ax.set_xticklabels([label for _, label in parts], fontsize=7)
        ax.set_title(NAMES[ds], fontsize=8)
        ax.tick_params(labelsize=7)
        _style(ax)
    axes[0].set_ylabel('unique variance of the EEG score (%)', fontsize=7.5)
    fig.tight_layout()
    return fig


def _short(model):
    return {'Cue (LED on)': 'cue', 'Cue (tone on)': 'cue', 'EEG+EMG': 'EEG + EMG',
            'Time since last movement': 'time since\nlast move',
            'Time (timing model folds)': 'timing\nmodel'}.get(model, model)


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e6e6e6', linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(fig, axes):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=6.6, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.13, 1, 1))


if __name__ == '__main__':
    main()
