import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Low cut-off chosen per decoder and dataset by the mean first-stage AUC.
LOWS     = ('0.05', '0.1')
KEYS     = ('-0.50', '+0.00')
TOL      = 0.001 # ties go to 0.05 Hz, as for the information-gain rule
EXPECTED = {'way': 12, 'thapa': 23, 'kueper': 14}


def main():
    parser = argparse.ArgumentParser(description='Low cut-off of xDAWN and EEGNet per dataset, '
                                                 'chosen by the mean first-stage AUC at u = -0.5 '
                                                 'and 0.')
    parser.add_argument('runs', help='decoder_scores folders, with {dataset}, {decoder} and {low}, '
                                     'e.g. ../results/{dataset}/decoders_{decoder}/low{low}')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, choice = [], []
    for ds in ('kueper', 'way', 'thapa'):
        for dec in ('xdawn', 'eegnet'):
            means = {}
            for low in LOWS:
                d = Path(args.runs.format(dataset=ds, decoder=dec, low=low))
                logs = sorted(d.glob('log_*.csv'))
                if len(logs) < EXPECTED[ds]:
                    means[low] = np.nan
                    continue
                lg = pd.concat([pd.read_csv(f, dtype={'key': str}) for f in logs])
                lg['key'] = lg['key'].map(_norm_key)
                lg = lg[lg['key'].isin(KEYS)]
                subj = lg.groupby(['pid', 'key'])['auc'].mean().unstack('key')
                for k in KEYS:
                    rows.append({'dataset': ds, 'decoder': dec, 'low': low, 'key': k,
                                 'auc_mean': subj[k].mean(), 'n': subj[k].notna().sum()})
                means[low] = subj[list(KEYS)].mean().mean()
            ok = all(np.isfinite(v) for v in means.values())
            pick = None
            if ok:
                pick = '0.1' if means['0.1'] - means['0.05'] > TOL else '0.05'
            choice.append({'dataset': ds, 'decoder': dec, 'auc_0.05': means.get('0.05'),
                           'auc_0.1': means.get('0.1'), 'chosen': pick})
    pd.DataFrame(rows).to_csv(out / 'decoder_lowcut_auc.csv', index=False)
    ch = pd.DataFrame(choice)
    ch.to_csv(out / 'decoder_lowcut_choice.csv', index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.4f}'.format):
        print(pd.DataFrame(rows).to_string(index=False))
        print(ch.to_string(index=False))


def _norm_key(k):
    try:
        return f'{float(k):+.2f}'
    except ValueError:
        return k


if __name__ == '__main__':
    main()
