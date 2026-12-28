import argparse
from pathlib import Path

import pandas as pd

from onset_gain import thapa
from onset_gain.cli import add_holdout_arg
from onset_gain.config import PARTICIPANTS
from onset_gain.runs import TEST, pseudo_runs

# Trials per run valid under the dataset onsets, the kinematic (audit) onsets, both, and each alone.
COUNTS = ('valid_dataset', 'valid_kinematic', 'valid_both', 'dataset_only', 'kinematic_only')


def main():
    parser = argparse.ArgumentParser(description='Thapa trials valid under the dataset and the '
                                                 'kinematic onsets, per run: the trial overlap of '
                                                 'the onset-sensitivity analyses.')
    parser.add_argument('events_dir', help='events folder from prepare/thapa/onsets.py')
    parser.add_argument('--participants', help='comma-separated (default: all)')
    parser.add_argument('--out', required=True)
    add_holdout_arg(parser)
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = ([int(p) for p in args.participants.split(',')] if args.participants
            else list(PARTICIPANTS['thapa']))
    t = overlap(args.events_dir, pids, args.holdout)
    t.to_csv(out_dir / 'trial_overlap.csv', index=False)
    print(t.groupby('held')[['trials', *COUNTS]].sum().to_string())
    print(f'test runs {"read" if args.holdout == TEST else "untouched"}')


def overlap(events_dir, pids, holdout=None):
    # One row per run; held marks the held-out units of a --holdout run.
    test, rows = holdout == TEST, []
    for pid in pids:
        ev = thapa.read_events(events_dir, pid, test=test)
        d  = ev['valid'].astype(bool)
        a  = thapa.audit_labels(ev)['valid'].astype(bool)
        pseudo = pseudo_runs(holdout, pid)
        for (ses, run), i in ev.groupby(['ses', 'run']).groups.items():
            held = (test and bool(ev.loc[i, 'test'].eq(True).any())) or int(run) in pseudo
            rows.append({'pid': pid, 'ses': ses, 'run': run, 'held': held, 'trials': len(i),
                         'valid_dataset': int(d[i].sum()), 'valid_kinematic': int(a[i].sum()),
                         'valid_both': int((d & a)[i].sum()),
                         'dataset_only': int((d & ~a)[i].sum()),
                         'kinematic_only': int((a & ~d)[i].sum())})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    main()
