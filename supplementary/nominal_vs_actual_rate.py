import argparse
from pathlib import Path

import pandas as pd

from reach_or_cue.online import flip_p

# Detection compared at nominal and actual false-alarm rate 5 per min.
RATE    = 5.0
WINDOWS = ('end+0.00', 'end+0.15')


def main():
    parser = argparse.ArgumentParser(description='Detection curves from cached scores, compared at '
                                                 'the nominal and at the actual false-alarm rate.')
    parser.add_argument('operating_points', help='operating_points.csv of detection_curves with '
                                                 '--source timing_model')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per = pd.read_csv(args.operating_points)
    real = per[~per['detector'].str.startswith('Random') & per['window'].isin(WINDOWS)]
    rows = []
    for (pid, det, win), g in real.groupby(['pid', 'detector', 'window']):
        nom = g[g['fp_target'] == RATE]
        ok = g[g['fp_per_min'] <= RATE + 1e-12].sort_values(['detect_pct', 'fp_per_min'],
                                                           ascending=[False, True])
        row = {'pid': pid, 'detector': det, 'window': win,
               'nominal_detect': nom['detect_pct'].iloc[0], 'nominal_fp': nom['fp_per_min'].iloc[0]}
        if len(ok):
            row.update({'actual_detect': ok['detect_pct'].iloc[0],
                        'actual_fp': ok['fp_per_min'].iloc[0],
                        'actual_target': ok['fp_target'].iloc[0]})
        rows.append(row)
    actual = pd.DataFrame(rows)
    actual.to_csv(out / 'subjects.csv', index=False)
    group = actual.groupby(['window', 'detector']).agg(
        nominal_detect=('nominal_detect', 'mean'), nominal_fp=('nominal_fp', 'mean'),
        actual_detect=('actual_detect', 'mean'), actual_fp=('actual_fp', 'mean'),
        n=('actual_detect', 'count')).reset_index()
    tests = []
    for win, g in actual.groupby('window'):
        for col in ('nominal_detect', 'actual_detect'):
            x = g.pivot(index='pid', columns='detector', values=col)
            if 'EEG' in x and 'Time' in x:
                d = (x['EEG'] - x['Time']).dropna().to_numpy()
                tests.append({'window': win, 'basis': col, 'test': 'EEG - Time', 'n': len(d),
                              'mean': d.mean(), 'n_pos': int((d > 0).sum()), 'p': flip_p(d)})
    group.to_csv(out / 'group.csv', index=False)
    pd.DataFrame(tests).to_csv(out / 'tests.csv', index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(group.to_string(index=False))
        print(pd.DataFrame(tests).to_string(index=False))


if __name__ == '__main__':
    main()
