import argparse
import re
from collections import Counter
from pathlib import Path

import mne
import numpy as np
import pandas as pd

# Marker codes from the dataset readme.
CODES = {1: 'sync', 3: 'error', 8: 'start', 9: 'end', 20: 'release_buzzer', 21: 'push_buzzer',
         22: 'release_switch_r', 23: 'push_switch_r', 24: 'release_switch_l',
         25: 'push_switch_l', 27: 'excluded', 99: 'rest_mid', 100: 'mocap_onset_r',
         101: 'mocap_onset_l', 128: 'trial_end'}

# Non-EEG channel names.
ACC = ('x_dir', 'y_dir', 'z_dir')


def main():
    parser = argparse.ArgumentParser(description='Kueper inventory from headers and markers: '
                                                 'channels, durations, marker counts, timing.')
    parser.add_argument('data_root', help='EEG_dataset folder')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    out  = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [inventory(vhdr) for vhdr in sorted((root / 'EEG').rglob('*.vhdr'))]
    inv  = pd.DataFrame(rows)
    inv.to_csv(out / 'inventory.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(inv.drop(columns=['file', 'channels_other']).to_string(index=False))


def inventory(vhdr):
    task = vhdr.parent.parent.name
    pid  = vhdr.parent.name
    raw  = mne.io.read_raw_brainvision(vhdr, preload=False, verbose='error')
    eeg  = [c for c in raw.ch_names if c not in ACC]
    mk   = _markers(vhdr.with_suffix('.vmrk'))
    fs   = raw.info['sfreq']
    cnt  = Counter(mk['code'])
    row  = {'task': task, 'participant': pid, 'set': int(re.search(r'set(\d+)', vhdr.stem)[1]),
            'file': str(vhdr.relative_to(vhdr.parents[2])), 'sfreq': fs,
            'n_channels': len(raw.ch_names), 'n_eeg': len(eeg),
            'channels_other': ';'.join(c for c in raw.ch_names if c in ACC),
            'has_eog': any('eog' in c.lower() for c in raw.ch_names),
            'has_emg': any('emg' in c.lower() for c in raw.ch_names),
            'duration_s': raw.n_times / fs, 'n_segments': int((mk['type'] == 'New Segment').sum()),
            'mne_n_annotations': len(raw.annotations)}
    for code, name in CODES.items():
        row[f'n_{name}'] = cnt.get(code, 0)
    row['other_codes'] = ';'.join(f'{c}:{n}' for c, n in sorted(cnt.items())
                                  if c not in CODES and c >= 0)

    # Movement timing from switch and motion-capture onsets.
    sw = mk.loc[mk['code'] == 22, 'sample'].to_numpy() / fs
    mc = mk.loc[mk['code'] == 100, 'sample'].to_numpy() / fs
    start = mk.loc[mk['code'] == 8, 'sample'].to_numpy() / fs
    end   = mk.loc[mk['code'] == 9, 'sample'].to_numpy() / fs
    row['task_span_s'] = (end[-1] - start[0]) if len(start) and len(end) else np.nan
    row['switch_ioi_median_s'] = np.median(np.diff(sw)) if len(sw) > 1 else np.nan
    row['switch_ioi_min_s']    = np.min(np.diff(sw)) if len(sw) > 1 else np.nan
    row['mocap_minus_switch_median_ms'] = _paired_lag(mc, sw) * 1000
    return row


def _markers(vmrk):
    rows = []
    for line in vmrk.read_text(encoding='utf-8', errors='replace').splitlines():
        m = re.match(r'Mk\d+=([^,]*),([^,]*),(\d+),', line)
        if not m:
            continue
        code = re.match(r'S\s*(\d+)', m[2])
        rows.append({'type': m[1], 'desc': m[2], 'sample': int(m[3]) - 1,
                     'code': int(code[1]) if code else -1})
    return pd.DataFrame(rows)


def _paired_lag(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    near = np.where(np.abs(b[j - 1] - a) < np.abs(b[j] - a), b[j - 1], b[j])
    lag = a - near
    return float(np.median(lag[np.abs(lag) < 1.0])) if np.any(np.abs(lag) < 1.0) else np.nan


if __name__ == '__main__':
    main()
