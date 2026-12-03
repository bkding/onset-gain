import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from reach_or_cue.gain import gain_rows
from reach_or_cue.slots import auc_or_nan, flip_p

# Decoders and lead slots.
KEYS  = ('-1.00', '-0.50', '-0.20', '-0.10', '+0.00', '+0.15', '+0.50')
NAMES = {'xdawn': 'xDAWN', 'eegnet': 'EEGNet'}

# WAY second stage, loose in both: as specified, and with the clipped time model and C = 1.
WAY_GAIN = {'spec':        ('loose', 1e4),
            'clip, C = 1': ('loose', 1.0)}


def main():
    parser = argparse.ArgumentParser(description='Decoder first-stage AUC against the linear EEG, '
                                                 'EEGNet training curves and the WAY second stage.')
    parser.add_argument('decoders',
                        help='decoder_scores folders, with {dataset}, {decoder} and {low}')
    parser.add_argument('--choice', required=True,
                        help='decoder_lowcut_choice.csv from decoder_cutoff.py')
    parser.add_argument('--linear-way', required=True, help='information_gain folder')
    parser.add_argument('--linear-thapa', required=True,
                        help='information_gain folder, first stage')
    parser.add_argument('--linear-kueper', required=True,
                        help='information_gain folder, first stage')
    parser.add_argument('--way-time-spec', required=True,
                        help='information_gain folder, unclipped time')
    parser.add_argument('--way-time-clip', required=True,
                        help='information_gain folder, clipped time')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    linear = {'way': args.linear_way, 'thapa': args.linear_thapa, 'kueper': args.linear_kueper}
    time_dirs = {'spec': args.way_time_spec, 'clip, C = 1': args.way_time_clip}
    choice = pd.read_csv(args.choice, dtype={'chosen': str})
    auc_rows, train_rows = [], []
    for ds in ('way', 'thapa', 'kueper'):
        for dec, name in NAMES.items():
            for low in ('0.05', '0.1'):
                d = Path(args.decoders.format(dataset=ds, decoder=dec, low=low))
                chosen = choice.loc[(choice['dataset'] == ds) & (choice['decoder'] == dec),
                                    'chosen'].iloc[0]
                for f in sorted(d.glob('log_*.csv')):
                    lg = pd.read_csv(f, dtype={'key': str, 'pid': str})
                    lg['key'] = lg['key'].map(lambda k: f'{float(k):+.2f}' if k != 'det' else k)
                    for k, g in lg.groupby('key'):
                        auc_rows.append({'dataset': ds, 'model': name, 'low': low,
                                         'chosen': low == chosen, 'pid': str(g['pid'].iloc[0]),
                                         'key': k, 'auc': g['auc'].mean()})
                        if dec == 'eegnet':
                            train_rows += [{'dataset': ds, 'low': low, 'key': k, **r}
                                           for r in g[['epochs', 'best_epoch']].to_dict('records')]
        auc_rows += linear_auc(ds, Path(linear[ds]))
    auc = pd.DataFrame(auc_rows)
    auc.to_csv(out / 'stage1_auc_subjects.csv', index=False)
    main_rows = auc[auc['chosen'] | (auc['model'] == 'linear')]
    table = main_rows.pivot_table(index=['dataset', 'model'], columns='key', values='auc')
    table = table[[k for k in KEYS if k in table.columns]]
    table.to_csv(out / 'stage1_auc_group.csv')

    # u = 0: decoder minus linear, per participant.
    tests = []
    for (ds, model), g in main_rows[main_rows['key'] == '+0.00'].groupby(['dataset', 'model']):
        if model == 'linear':
            continue
        lin = main_rows[(main_rows['dataset'] == ds) & (main_rows['model'] == 'linear')
                        & (main_rows['key'] == '+0.00')].set_index('pid')['auc']
        d = (g.set_index('pid')['auc'] - lin).dropna()
        tests.append({'dataset': ds, 'test': f'{model} - linear, u = 0', 'n': len(d),
                      'mean': d.mean(), 'n_pos': int((d > 0).sum()), 'p': flip_p(d.to_numpy())})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / 'u0_vs_linear.csv', index=False)

    train = pd.DataFrame(train_rows)
    if len(train):
        tr = train.groupby(['dataset', 'low', 'key']).agg(
            models=('epochs', 'size'), epochs_median=('epochs', 'median'),
            best_epoch_median=('best_epoch', 'median'),
            best_epoch_0_share=('best_epoch', lambda b: float(np.mean(b == 0))),
            hit_max_epochs=('epochs', lambda e: int((e >= 100).sum())))
        tr.to_csv(out / 'eegnet_training.csv')

    gain = way_gain(choice, args.decoders, time_dirs)
    gain.to_csv(out / 'way_decoder_gain.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 20,
                           'display.float_format', '{:.3f}'.format):
        print(table.to_string())
        print(tests.to_string(index=False))
        if len(train):
            print(tr.to_string())
        print(gain.to_string(index=False))


def linear_auc(ds, d):
    # Linear first stage: WAY from the information gain, Thapa and Kueper from first-stage runs.
    rows = []
    for f in sorted(d.glob('oos_*.npz')):
        z    = np.load(f)
        pid  = f.stem.split('_', 1)[1]
        runs = sorted(int(k.split('|')[1]) for k in z.files if k.startswith('t|'))
        for k in KEYS:
            aucs = [auc_or_nan(z[f'lab|{k}|{r}'][z[f'lab|{k}|{r}'] >= 0],
                               z[f'EEG|{k}|{r}'][z[f'lab|{k}|{r}'] >= 0])
                    for r in runs if f'EEG|{k}|{r}' in z.files]
            if aucs:
                rows.append({'dataset': ds, 'model': 'linear', 'low': '0.05', 'chosen': True,
                             'pid': pid, 'key': k, 'auc': np.nanmean(aucs)})
    return rows


def way_gain(choice, decoders, time_dirs):
    # Second stage on WAY with the time logits of the information gain, for the u <= 0 points.
    rows = []
    for dec, name in NAMES.items():
        low = choice.loc[(choice['dataset'] == 'way') & (choice['decoder'] == dec),
                         'chosen'].iloc[0]
        d = Path(decoders.format(dataset='way', decoder=dec, low=low))
        for version, (mode, c2) in WAY_GAIN.items():
            per = []
            for pid in range(1, 13):
                if not (d / f'oos_{pid}.npz').exists():
                    continue
                arr = {}
                for z in (np.load(Path(time_dirs[version]) / f'oos_{pid}.npz'),
                          np.load(d / f'oos_{pid}.npz')):
                    for k in z.files:
                        arr.setdefault(k, z[k])
                runs = sorted(int(k.split('|')[1]) for k in arr if k.startswith('t|'))
                for k in KEYS:
                    if not any(f'{name}|{k}|{r}' in arr for r in runs):
                        continue
                    g = pd.DataFrame(gain_rows(arr, runs, k, f'{name}|Time', ('Time',), (name,),
                                               mode, pid, None, c2))
                    if len(g):
                        per.append({'pid': pid, 'key': k,
                                    'dI': (g['ll1'].sum() - g['ll0'].sum())
                                          / (g['n_trials'].sum() * np.log(2))})
            per = pd.DataFrame(per)
            for k, g in per.groupby('key') if len(per) else []:
                rows.append({'decoder': name, 'low': low, 'version': version, 'key': k,
                             'n': len(g), 'dI_mean': g['dI'].mean(),
                             'n_pos': int((g['dI'] > 0).sum()), 'p': flip_p(g['dI'].to_numpy())})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    main()
