import argparse
import re
from pathlib import Path

import pandas as pd

# Test sets of the unilateral task.
TEST_FROM = 3

# Recording batches by file name: the first one has motion-capture onsets (S100).
FIRST_TAG = '_intentional_'
BATCHES   = ('first (with S100)', 'second')


def main():
    parser = argparse.ArgumentParser(description='Kueper dev/test split by file name, before any '
                                                 'signal is read: unilateral task, set 3 and above '
                                                 'are test sets.')
    parser.add_argument('data_root', help='EEG_dataset folder')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.data_root)
    out  = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for vhdr in sorted((root / 'EEG' / 'unilateral').glob('*/*.vhdr')):
        n = int(re.search(r'_set(\d+)$', vhdr.stem)[1])
        rows.append({'participant': vhdr.parent.name, 'set': n,
                     'file': vhdr.relative_to(root).as_posix(),
                     'batch': BATCHES[0] if FIRST_TAG in vhdr.stem else BATCHES[1],
                     'split': 'test' if n >= TEST_FROM else 'dev'})
    split = pd.DataFrame(rows).sort_values(['participant', 'set'])
    split.to_csv(out / 'split.csv', index=False)
    print(split.groupby(['split', 'batch']).size().to_string())


if __name__ == '__main__':
    main()
