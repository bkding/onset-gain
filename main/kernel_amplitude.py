import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reach_or_cue.online import sign_flip_p

# Baseline-corrected onset kernel (display baseline as in the deconvolution scripts).
BASE      = 0.25         # s, first part of the kernel window
AMP_SPAN  = (-0.2, 0.15) # s, mean amplitude around onset
CHANNELS  = ('Cz', 'C3', 'C4', 'Oz')


def main():
    parser = argparse.ArgumentParser(description='Onset and cue kernel amplitudes from the '
                                                 'deconvolution, without and with ICA.')
    parser.add_argument('--way', required=True, help='deconvolution_way folder, no ICA')
    parser.add_argument('--way-ica', required=True, help='deconvolution_way folder, ICA')
    parser.add_argument('--thapa', required=True, help='deconvolution_thapa folder, no ICA')
    parser.add_argument('--thapa-ica', required=True, help='deconvolution_thapa folder, ICA')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Deconvolution folders: (dataset, variant) -> (folder, participants).
    runs = {('WAY', 'no ICA'):   (args.way, range(1, 13)),
            ('WAY', 'ICA'):      (args.way_ica, range(1, 13)),
            ('Thapa', 'no ICA'): (args.thapa, range(1, 24)),
            ('Thapa', 'ICA'):    (args.thapa_ica, range(1, 24))}
    rows = []
    for (ds, variant), (folder, pids) in runs.items():
        folder = Path(folder)
        for pid in pids:
            f = folder / f'kernels_P{pid}.npz'
            if not f.exists():
                continue
            k = np.load(f)
            for ch in CHANNELS:
                for event in ('hand_start', 'led'):
                    lag = k[f'lag|{event}|50']
                    y   = k[f'{ch}|{event}']
                    y   = y - y[lag < lag[0] + BASE].mean()
                    sel = (lag >= AMP_SPAN[0]) & (lag <= AMP_SPAN[1]) if event == 'hand_start' \
                        else (lag >= 0.1) & (lag <= 0.5)
                    rows.append({'dataset': ds, 'variant': variant, 'pid': pid, 'channel': ch,
                                 'event': event, 'amp': y[sel].mean(), 'min': y.min()})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'kernel_amplitude.csv', index=False)
    wide = df.pivot_table(index=['dataset', 'channel', 'event', 'pid'], columns='variant',
                          values='amp').dropna()
    res = []
    for (ds, ch, ev), g in wide.groupby(level=['dataset', 'channel', 'event']):
        d = (g['ICA'] - g['no ICA']).to_numpy()
        res.append({'dataset': ds, 'channel': ch, 'event': ev, 'n': len(d),
                    'no_ica': g['no ICA'].mean(), 'ica': g['ICA'].mean(),
                    'ratio': g['ICA'].mean() / g['no ICA'].mean(), 'diff': d.mean(),
                    'p_two_sided': sign_flip_p(d) if len(d) <= 16 else _flip(d)})
    res = pd.DataFrame(res)
    res.to_csv(out / 'kernel_amplitude_summary.csv', index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(res.to_string(index=False))


def _flip(d, n=200000, seed=0):
    rng   = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(n, len(d)))
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))


if __name__ == '__main__':
    main()
