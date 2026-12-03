import argparse
import re
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

# Run file pattern.
RUN_RE = re.compile(r'sub-(\d+)/ses-(\d+)/eeg/sub-\d+_ses-\d+_task-reachingandgrasping_run-(\d+)'
                    r'_events\.tsv')


def main():
    parser = argparse.ArgumentParser(description='Thapa runs and trials from the BIDS event files, '
                                                 'read inside the archive.')
    parser.add_argument('zip', help='Freewill_EEG_Reaching_Grasping.zip')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(args.zip)
    trials, runs = [], []
    for name in archive.namelist():
        m = RUN_RE.fullmatch(name)
        if not m:
            continue
        sub, ses, run = (int(g) for g in m.groups())
        events = _read_events(archive.read(name))
        header = archive.read(name.replace('_events.tsv', '_eeg.vhdr')).decode('latin-1')
        fs = 1e6 / float(re.search(r'SamplingInterval=(\d+)', header).group(1))
        channels = re.findall(r'^Ch\d+=([^,]+),', header.split('[Coordinates]')[0], re.M)
        n_bytes = archive.getinfo(name.replace('_events.tsv', '_eeg.eeg')).file_size
        duration = n_bytes / (4 * len(channels) * fs)
        runs.append(dict(sub=sub, ses=ses, run=run, fs=fs, n_ch=len(channels),
                         ch_hash=zlib.crc32(','.join(channels).encode()), duration_s=duration))
        trials += _parse_trials(events, sub, ses, run)
    runs = pd.DataFrame(runs).sort_values(['sub', 'ses', 'run'])
    trials = pd.DataFrame(trials).sort_values(['sub', 'ses', 'run', 'trial'])
    runs.to_csv(out / 'runs.csv', index=False)
    trials.to_csv(out / 'trials.csv', index=False)
    _summarize(runs, trials)


def _read_events(raw):
    lines = raw.decode().splitlines()[1:]
    fields = [l.rstrip('\t').split('\t')[:3] for l in lines if l.strip()]
    return pd.DataFrame([dict(onset=float(f[0]), trial_type=f[2]) for f in fields])


def _parse_trials(events, sub, ses, run):
    rows, current = [], None
    for _, e in events.iterrows():
        kind = e['trial_type']
        if kind == 'trial_start':
            if current is not None:
                rows.append(current)
            current = dict(sub=sub, ses=ses, run=run, trial=len(rows) + 1,
                           start=e['onset'], onset=np.nan, target='', end=np.nan, n_onsets=0)
        elif kind == 'trial_end':
            current['end'] = e['onset']
        else:
            current['onset'] = e['onset']
            current['target'] = kind
            current['n_onsets'] += 1
    if current is not None:
        rows.append(current)
    return rows


def _summarize(runs, trials):
    print('runs', len(runs), 'subjects', runs['sub'].nunique(), 'sessions',
          runs.groupby('sub')['ses'].nunique().sum())
    print('fs counts', runs['fs'].value_counts().to_dict(), 'n_ch', runs['n_ch'].unique(),
          'channel orders', runs['ch_hash'].nunique())
    print('run duration s: min %.0f median %.0f max %.0f'
          % tuple(runs['duration_s'].quantile([0, .5, 1])))
    print('trials', len(trials), 'no onset', int(trials['onset'].isna().sum()),
          'multi onset', int((trials['n_onsets'] > 1).sum()),
          'no end', int(trials['end'].isna().sum()))
    t = trials.dropna(subset=['onset', 'end']).copy()
    t['latency'] = t['onset'] - t['start']
    t['trial_len'] = t['end'] - t['start']
    nxt = trials.groupby(['sub', 'ses', 'run'])['start'].shift(-1)
    t['gap_end_to_next'] = (nxt - trials['end']).loc[t.index]
    print('onset outside trial', int(((t['onset'] < t['start']) | (t['onset'] > t['end'])).sum()))
    print('trial length s quantiles',
          t['trial_len'].quantile([0, .05, .5, .95, 1]).round(2).tolist())
    print('end -> next start s quantiles',
          t['gap_end_to_next'].dropna().quantile([0, .05, .5, .95, 1]).round(2).tolist())
    print('cue->onset latency s quantiles (all)',
          t['latency'].quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(2).tolist())
    print('latency < 1 s:', int((t['latency'] < 1).sum()),
          ' < 0.5 s:', int((t['latency'] < .5).sum()))
    per = t.groupby('sub')['latency'].agg(['count', 'median', lambda x: x.quantile(.25),
                                           lambda x: x.quantile(.75), 'min', 'max', 'std'])
    per.columns = ['n', 'median', 'q25', 'q75', 'min', 'max', 'sd']
    print(per.round(2).to_string())
    print('targets', t['target'].value_counts().to_dict())


if __name__ == '__main__':
    main()
