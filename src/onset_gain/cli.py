import pandas as pd

from .config import PARTICIPANTS
from .slots import C_STAGE2


def add_dataset_args(parser, labels=True):
    parser.add_argument('dataset', choices=('way', 'thapa', 'kueper'))
    parser.add_argument('data_root')
    parser.add_argument('--events', help='Thapa events folder or Kueper split.csv')
    parser.add_argument('--participants')
    if labels:
        parser.add_argument('--labels', choices=('dataset', 'audit', 'audit_strict', 'audit_bk',
                                                 'common'),
                            help='onset labels (default: audit on WAY, dataset on Thapa; '
                                 'common: Thapa dataset onsets on the trials valid under both '
                                 'onsets)')


def add_holdout_arg(parser):
    parser.add_argument('--holdout', help="'test': score the test runs with models trained on all "
                                          "dev runs (read once, at unblinding); or a csv of "
                                          "participant,run naming dev runs held out the same way")


def add_stage2_args(parser):
    parser.add_argument('--stage2-c', type=float, default=C_STAGE2, help='second-stage C')
    parser.add_argument('--main-mode', choices=('loose', 'strict'),
                        help='second-stage main mode (default strict)')
    parser.add_argument('--score-clip', action='store_true',
                        help='clip first-stage scores to the second-stage training range')


def participants(args):
    if args.participants:
        p = args.participants.split(',')
        return p if args.dataset == 'kueper' else [int(x) for x in p]
    if args.dataset in PARTICIPANTS:
        return list(PARTICIPANTS[args.dataset])
    return sorted(pd.read_csv(args.events)['participant'].unique())
