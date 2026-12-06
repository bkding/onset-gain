import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from onset_gain.config import MIN_RT, PARTICIPANTS
from onset_gain.online import ols_slope, tobit

# Detector checked.
DET = 'EMG'


def main():
    parser = argparse.ArgumentParser(description='Is the tobit slope of the WAY EMG detector real: '
                                                 'slopes on alternative reaction times and by RT '
                                                 'bin.')
    parser.add_argument('online_dir', help='pseudo_online_way folder')
    parser.add_argument('onsets', help='onsets_audit.csv from prepare/way/onsets.py')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    online, out = Path(args.online_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    on = pd.read_csv(args.onsets)
    rows, trials = [], []
    for pid in PARTICIPANTS['way']:
        st = pd.read_csv(online / f'slope_trials_P{pid}.csv')
        st = st[st['features'] == DET].reset_index(drop=True)
        lf = pd.read_csv(online / f'lifts_P{pid}.csv')
        lf = lf[lf['hand_start'].notna() & (lf['rt'] >= MIN_RT)].reset_index(drop=True)
        assert np.allclose(lf['rt'], st['rt'])
        o = on[on['pid'] == pid]
        j = [int(np.argmin(np.abs(o['led'].to_numpy() - x) + 1e3 * (o['run'].to_numpy() != r)))
             for x, r in zip(lf['led_on'], lf['run'])]
        o = o.iloc[j].reset_index(drop=True)
        assert np.allclose(o['onset'], lf['hand_start'])
        t = pd.concat([st, o[['anchor', 'emg_onset', 'dataset', 'led']]], axis=1)
        t['rt_peak']    = t['anchor'] - t['led']
        t['rt_emg']     = t['emg_onset'] - t['led']
        t['rt_dataset'] = t['dataset'] - t['led']
        t['to_peak']    = t['rt_peak'] - t['rt']
        trials.append(t)
        g = t[~t['pre_cue']]
        row = {'pid': pid, 'n': len(g), 'rt_iqr': g['rt'].quantile(0.75) - g['rt'].quantile(0.25)}
        for x in ('rt', 'rt_peak', 'rt_emg', 'rt_dataset'):
            ok = g[x].notna()
            row[f'tobit_on_{x}'] = tobit(g.loc[ok, x].to_numpy(), g.loc[ok, 'y'].to_numpy(),
                                        g.loc[ok, 'censored'].to_numpy())[1]
        row['ols_to_peak_on_rt'] = ols_slope(g['rt'], g['to_peak'])
        row['ols_emg_on_rt']     = ols_slope(g['rt'].where(g['rt_emg'].notna()).dropna(),
                                             g['rt_emg'].dropna())
        hit = g[g['hit_B']]
        row['ols_hit_minus_onset_on_rt'] = ols_slope(hit['rt'], hit['hit_time_rel'] - hit['rt'])
        row['ols_hits'] = ols_slope(hit['rt'], hit['hit_time_rel'])
        nc = g[~g['censored']]
        row['ols_uncensored'] = ols_slope(nc['rt'], nc['y'])
        slow = g['rt'] > g['rt'].median()
        row['censored_slow_minus_fast'] = (g.loc[slow, 'censored'].mean()
                                           - g.loc[~slow, 'censored'].mean())
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / 'slopes.csv', index=False)
    allt = pd.concat(trials, ignore_index=True)
    allt.to_csv(out / 'trials.csv', index=False)

    # Time from audit onset to peak speed by RT bin.
    allt = allt[~allt['pre_cue']]
    allt['rt_bin'] = pd.cut(allt['rt'], [0, 0.3, 0.45, 0.6, 0.8, 1.2, 1.6, 10])
    bins = allt.groupby('rt_bin', observed=True).agg(
        n=('rt', 'size'), censored=('censored', 'mean'), hit_B=('hit_B', 'mean'),
        to_peak_ms=('to_peak', lambda s: 1000 * s.median()),
        trig_minus_onset_ms=('hit_time_rel',
                             lambda s: 1000 * (s - allt.loc[s.index, 'rt']).median()),
        emg_minus_onset_ms=('rt_emg', lambda s: 1000 * (s - allt.loc[s.index, 'rt']).median()))
    bins.to_csv(out / 'by_rt_bin.csv')
    with pd.option_context('display.width', 250, 'display.float_format', '{:.3f}'.format):
        print(res.to_string(index=False))
        print(res.drop(columns='pid').mean().to_string())
        print(bins.to_string())


if __name__ == '__main__':
    main()
