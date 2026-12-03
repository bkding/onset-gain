import pandas as pd


def participants(args):
    if args.participants:
        p = args.participants.split(',')
        return p if args.dataset == 'kueper' else [int(x) for x in p]
    if args.dataset == 'way':
        return list(range(1, 13))
    if args.dataset == 'thapa':
        return list(range(1, 24))
    return sorted(pd.read_csv(args.events)['participant'].unique())


def causal(args):
    return bool(getattr(args, 'causal_sample', False))


def score_clip(args):
    return bool(getattr(args, 'score_clip', False))
