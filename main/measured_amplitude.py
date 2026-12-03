import argparse
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

from reach_or_cue.features import F_MRCP, causal_filter
from reach_or_cue.ica import clean, load_cleaner
from reach_or_cue.inject import centered_weights, template_weights, waveform
from reach_or_cue.slots import LOADERS

# Kernel measures, same for injected and measured kernels.
KERNEL   = (-1.5, 1.0)   # s, window for the peak
AMP_SPAN = (-0.2, 0.15)  # s, mean amplitude
BASES    = {'kernel_first_0.25s': (-1.5, -1.25), 'pre_-2.0_-1.5': (-2.0, -1.5)}
CHANNEL  = 'Cz'


def main():
    parser = argparse.ArgumentParser(description='Measured onset potential at Cz in microvolts, '
                                                 'next to the injected template, through the same '
                                                 'cleaning and filter.')
    parser.add_argument('--thapa-data', required=True)
    parser.add_argument('--thapa-events', required=True, help='Thapa onsets folder')
    parser.add_argument('--thapa-ica', required=True)
    parser.add_argument('--kueper-data', required=True)
    parser.add_argument('--kueper-events', required=True, help='Kueper split.csv')
    parser.add_argument('--kueper-ica', required=True)
    parser.add_argument('--kernels', required=True,
                        help='kernel_amplitude.csv from kernel_amplitude.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = {'thapa':  (args.thapa_data, args.thapa_events, args.thapa_ica, range(1, 24)),
             'kueper': (args.kueper_data, args.kueper_events, args.kueper_ica, None)}
    rows, wrows = [], []
    for ds, (root, ev, ica, pids) in roots.items():
        if pids is None:
            pids = sorted(pd.read_csv(ev)['participant'].unique())
        for pid in pids:
            units = LOADERS[ds](Namespace(data_root=root, events=ev, labels=None), pid)
            for r, u in sorted(units.items()):
                eeg, ons = u['eeg'], u['t_onsets']
                cl  = load_cleaner(ica, pid, r)
                fs  = eeg['fs']
                k   = [n.lower() for n in eeg['names']].index(CHANNEL.lower())
                sos = scipy.signal.butter(2, F_MRCP, btype='bandpass', fs=fs, output='sos')
                if not wrows or wrows[-1]['dataset'] != ds:
                    w, d, sigma = template_weights(eeg['names'])
                    wc = centered_weights(eeg['names'])
                    wrows += [{'dataset': ds, 'channel': n, 'dist_rad': dd, 'w': ww,
                               'w_centered': cc, 'sigma_rad': sigma}
                              for n, dd, ww, cc in zip(eeg['names'], d, w, wc)]

                # Injected kernel for A = 1 uV: template alone through cleaning and the MRCP filter.
                s   = waveform(len(eeg['sig']), fs, ons, 1.0)
                tpl = {**eeg, 'sig': s[:, None] * centered_weights(eeg['names'])[None, :]}
                inj = causal_filter(sos, clean(tpl, cl)['sig'][:, [k]])[:, 0]
                raw = s * centered_weights(eeg['names'])[k]

                # Measured onset-locked average, same cleaning and filter.
                mea = causal_filter(sos, clean(eeg, cl)['sig'][:, [k]])[:, 0]
                for name, x in (('injected_A1', inj), ('injected_A1_unfiltered', raw),
                                ('measured', mea)):
                    lags, avg = _locked(x, fs, ons)
                    for base, (b0, b1) in BASES.items():
                        y = avg - avg[(lags >= b0) & (lags < b1)].mean()
                        sel = (lags >= KERNEL[0]) & (lags <= KERNEL[1])
                        amp = (lags >= AMP_SPAN[0]) & (lags <= AMP_SPAN[1])
                        rows.append({'dataset': ds, 'pid': pid, 'run': r, 'signal': name,
                                     'baseline': base, 'n_onsets': len(ons),
                                     'amp_mean': y[amp].mean(), 'peak': y[sel].min(),
                                     'peak_lag': lags[sel][np.argmin(y[sel])]})
            print(f'{ds} {pid}: done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'kernel_reference_runs.csv', index=False)
    pd.DataFrame(wrows).to_csv(out / 'template_weights.csv', index=False)
    subj = df.groupby(['dataset', 'signal', 'baseline', 'pid'])[['amp_mean', 'peak']].mean()
    group = subj.groupby(level=['dataset', 'signal', 'baseline']).agg(['mean', 'std', 'count'])
    group.to_csv(out / 'kernel_reference_group.csv')

    # Measured kernels from the deconvolution (ICA, Cz), WAY divided by 10.
    kern = pd.read_csv(args.kernels)
    kern = kern[(kern['variant'] == 'ICA') & (kern['channel'] == CHANNEL)
                & (kern['event'] == 'hand_start')]
    kern = kern.assign(scale=np.where(kern['dataset'] == 'WAY', 0.1, 1.0))
    kern = kern.assign(amp_uV=kern['amp'] * kern['scale'], peak_uV=kern['min'] * kern['scale'])
    kern_g = kern.groupby('dataset')[['amp_uV', 'peak_uV']].agg(['mean', 'std', 'count'])
    kern_g.to_csv(out / 'round4_deconvolution_kernels.csv')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(group.to_string())
        print(kern_g.to_string())


def _locked(x, fs, ons, span=(-2.0, 1.0)):
    lags = np.arange(int(round(span[0] * fs)), int(round(span[1] * fs)) + 1) / fs
    idx  = np.round(np.asarray(ons) * fs).astype(int)[:, None] + np.round(lags * fs).astype(int)
    idx  = idx[(idx[:, 0] >= 0) & (idx[:, -1] < len(x))]
    return lags, x[idx].mean(axis=0)


if __name__ == '__main__':
    main()
