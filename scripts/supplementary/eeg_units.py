import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal

from onset_gain import kueper, thapa
from onset_gain.config import PARTICIPANTS
from onset_gain.way import load_lifts, load_series, split_runs

# Bands for amplitude summaries.
BANDS = {'raw': None, '0.05-5 Hz': (0.05, 5.0), '1-40 Hz': (1.0, 40.0), '8-12 Hz': (8.0, 12.0)}
EDGE  = 10.0 # s, dropped at both ends after filtering


def main():
    parser = argparse.ArgumentParser(description='EEG units and amplitudes of the three datasets: '
                                                 'channel SD by band on the first dev run.')
    parser.add_argument('--way-data', required=True)
    parser.add_argument('--thapa-data', required=True)
    parser.add_argument('--thapa-events', required=True,
                        help='events_dev.csv from prepare/thapa/onsets.py')
    parser.add_argument('--kueper-data', required=True)
    parser.add_argument('--kueper-split', required=True,
                        help='split.csv from prepare/kueper/split.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    # WAY: first dev series of each participant, values as stored.
    for pid in PARTICIPANTS['way']:
        pdir = Path(args.way_data) / f'P{pid}'
        run  = split_runs(load_lifts(pdir, pid))[0][0]
        eeg  = load_series(pdir, pid, run)['eeg']
        x    = eeg['sig']
        step = np.unique(np.abs(np.diff(np.unique(x[:50000, 13]))))[:1]
        rows += _summ('WAY', f'P{pid}', run, x - x.mean(axis=1, keepdims=True), eeg['fs'],
                      eeg['names'], {'integer_valued': float(np.mean(x == np.round(x))),
                                     'smallest_step': float(step[0]) if len(step) else np.nan})

    # Thapa: first dev run per subject, microvolts from the BrainVision header, average reference.
    split = pd.read_csv(args.thapa_events)
    for sub in PARTICIPANTS['thapa']:
        s = split[split['sub'] == sub].sort_values(['ses', 'run']).iloc[0]
        d = thapa.load_run(Path(args.thapa_data), sub, int(s['ses']), int(s['run']))
        hdr = Path(f'{thapa.run_stem(args.thapa_data, sub, int(s["ses"]), int(s["run"]))}_eeg.vhdr')
        res = re.findall(r'^Ch\d+=[^,]*,[^,]*,([^,]*),(.*)$', hdr.read_text(encoding='latin-1'),
                         flags=re.M)
        rows += _summ('Thapa', f'sub-{sub:02d}', int(s['run']), d['eeg']['sig'], d['eeg']['fs'],
                      d['eeg']['names'],
                      {'header_resolution': ';'.join(sorted({r[0] for r in res})),
                       'header_unit': ';'.join(sorted({r[1].strip() for r in res}))})

    # Kueper: first dev set per participant.
    ks = pd.read_csv(args.kueper_split)
    for pid, g in ks[ks['split'] == 'dev'].groupby('participant'):
        r = g.sort_values('set').iloc[0]
        d = kueper.load_set(Path(args.kueper_data), r['file'])
        rows += _summ('Kueper', pid, int(r['set']), d['eeg']['sig'], d['eeg']['fs'],
                      d['eeg']['names'], {})

    df = pd.DataFrame(rows)
    df.to_csv(out / 'channel_sd.csv', index=False)
    subj = (df[df['channel'].str.lower().isin(['cz', 'c3', 'c4'])]
            .groupby(['dataset', 'subject', 'band'])['sd'].median().unstack('band'))
    subj.to_csv(out / 'subject_central_sd.csv')
    allch = df.groupby(['dataset', 'subject', 'band'])['sd'].median().unstack('band')
    allch.to_csv(out / 'subject_median_sd.csv')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(allch.groupby('dataset').median().to_string())
        print(subj.groupby('dataset').median().to_string())
        print(df.groupby('dataset')[['integer_valued', 'smallest_step']].first().to_string()
              if 'integer_valued' in df else '')
        print(df[df['dataset'] == 'Thapa'][['header_resolution', 'header_unit']]
              .drop_duplicates().to_string())


def _summ(dataset, subject, run, x, fs, names, extra):
    rows = []
    n    = int(EDGE * fs)
    for band, f in BANDS.items():
        if f is None:
            y = x
        else:
            sos = scipy.signal.butter(2 if f[0] < 0.5 else 4, f, btype='bandpass', fs=fs,
                                      output='sos')
            y = scipy.signal.sosfiltfilt(sos, x, axis=0)
        sd = y[n:len(y) - n].std(axis=0)
        rows += [{'dataset': dataset, 'subject': subject, 'run': run, 'band': band,
                  'channel': ch, 'sd': v, **extra} for ch, v in zip(names, sd)]
    return rows


if __name__ == '__main__':
    main()
