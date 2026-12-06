import argparse
from pathlib import Path

import pandas as pd

from onset_gain import kueper, thapa
from onset_gain.cli import add_dataset_args, add_holdout_arg, participants
from onset_gain.way import load_lifts, load_series, split_runs
from onset_gain.features import channel_index
from onset_gain.ica import fit_ica, fit_regression, residual_corr, save_cleaner
from onset_gain.runs import TEST, folds, pseudo_runs

# Ocular references: Thapa EOG, frontal proxies elsewhere.
PROXIES = {'way': ('Fp1', 'Fp2'), 'kueper': ('Fp1', 'Fp2', 'AF7', 'AF8')}


def main():
    parser = argparse.ArgumentParser(description='Fold-wise ocular cleaning: ICA fitted on the '
                                                 'training runs of each outer fold (or EOG '
                                                 'regression on Thapa), saved as a linear map.')
    add_dataset_args(parser, labels=False)
    parser.add_argument('--method', choices=('ica', 'regress'), default='ica')
    parser.add_argument('--out', default='ica_out')
    parser.add_argument('--stage', choices=('fit', 'summarize'), default='fit')
    add_holdout_arg(parser)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = participants(args)
    if args.stage == 'fit':
        for pid in pids:
            fit_participant(args, pid, out_dir)
    else:
        diag = pd.concat([pd.read_csv(out_dir / f'diagnostics_{p}.csv') for p in pids])
        diag.to_csv(out_dir / 'diagnostics.csv', index=False)
        cols = [c for c in diag.columns if c not in ('pid', 'held', 'exclude', 'method')]
        subj = diag.groupby('pid')[cols].mean()
        subj.to_csv(out_dir / 'diagnostics_subject.csv')
        with pd.option_context('display.width', 250, 'display.max_columns', 30,
                               'display.float_format', '{:.3f}'.format):
            print(subj.to_string())
            print(subj.mean().to_string())
            if 'n_excluded' in diag:
                print(diag['n_excluded'].value_counts().sort_index().to_string())


def fit_participant(args, pid, out_dir):
    if (out_dir / f'diagnostics_{pid}.csv').exists():
        print(f'{pid}: cached')
        return
    runs = LOADERS[args.dataset](args, pid)
    keys = sorted(runs)
    hold = {k for k in keys if runs[k]['holdout']} | pseudo_runs(args.holdout, pid)
    if args.holdout is not None and not hold:
        raise ValueError(f'{pid}: no held-out runs')
    rows = []
    for held, train in folds(keys, hold):
        eeg0  = runs[keys[0]]['eeg']
        car   = args.dataset == 'way'
        if args.method == 'ica':
            cl = fit_ica([runs[k]['eeg']['sig'] for k in train],
                         [runs[k]['ref'] for k in train], eeg0['fs'], eeg0['names'], car)
        else:
            cl = fit_regression([runs[k]['eeg']['sig'] for k in train],
                                [runs[k]['eog']['sig'] for k in train], eeg0['fs'],
                                eeg0['names'], car)
        save_cleaner(out_dir / f'cleaner_{pid}_{held}.npz', cl)

        # Residual correlation with the references on the held-out run.
        h    = runs[held]
        skip = PROXIES.get(args.dataset, ())
        b_mean, a_mean, b_max, a_max = residual_corr(h['eeg'], h['ref'], h['eeg']['fs'], cl, skip,
                                                     car, h['eog'])
        row = {'pid': pid, 'held': held, 'n_train_runs': len(train), 'method': args.method,
               'resid_abs_r_before': b_mean, 'resid_abs_r_after': a_mean,
               'resid_maxref_abs_r_before': b_max, 'resid_maxref_abs_r_after': a_max}
        if args.method == 'ica':
            row.update({'method': cl['method'], 'rank': cl['rank'],
                        'n_excluded': len(cl['exclude']),
                        'exclude': ';'.join(str(k) for k in cl['exclude']),
                        'excluded_share': float(cl['share'][cl['exclude']].sum()),
                        'n_r2_any': cl['n_r2_any'], 'n_iter': cl['n_iter']})
        rows.append(row)
        print(f'  {pid} {held}: {row.get("n_excluded", "-")} removed, |r| '
              f'{b_mean:.3f} -> {a_mean:.3f}', flush=True)
    pd.DataFrame(rows).to_csv(out_dir / f'diagnostics_{pid}.csv', index=False)
    print(f'{pid}: done, test runs {"cleaned" if args.holdout == TEST else "untouched"}',
          flush=True)


def load_way(args, pid):
    pdir = Path(args.data_root) / f'P{pid}'
    out  = {}
    dev, test = split_runs(load_lifts(pdir, pid))
    for run in dev + (test if args.holdout == TEST else []):
        eeg = load_series(pdir, pid, run)['eeg']
        car = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True)
        out[run] = {'eeg': eeg, 'ref': car[:, channel_index(eeg['names'], PROXIES['way'])],
                    'eog': None, 'holdout': run in test}
    return out


def load_thapa(args, pid):
    ev  = thapa.read_events(args.events, pid, test=args.holdout == TEST)
    out = {}
    for (ses, run), g in ev.groupby(['ses', 'run']):
        d = thapa.load_run(Path(args.data_root), pid, ses, run)
        out[int(run)] = {'eeg': d['eeg'], 'ref': d['eog']['sig'], 'eog': d['eog'],
                         'holdout': 'test' in g and bool(g['test'].eq(True).any())}
    return out


def load_kueper(args, pid):
    out = {}
    for r in kueper.dev_sets(pd.read_csv(args.events), pid, args.holdout == TEST).itertuples():
        eeg = kueper.load_set(Path(args.data_root), r.file)['eeg']
        out[int(r.set)] = {'eeg': eeg, 'eog': None,
                           'ref': eeg['sig'][:, channel_index(eeg['names'], PROXIES['kueper'])],
                           'holdout': r.split == TEST}
    return out


# Loaders: EEG and ocular references per dev run.
LOADERS = {'way': load_way, 'thapa': load_thapa, 'kueper': load_kueper}


if __name__ == '__main__':
    main()
