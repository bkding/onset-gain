import argparse
import os
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import scipy.io as sio


def main():
    parser = argparse.ArgumentParser(description='Thapa trial table (dataTable of the .mat files), '
                                                 'read inside the archive.')
    parser.add_argument('zip', help='Freewill_EEG_Reaching_Grasping.zip')
    parser.add_argument('--subjects', help='comma-separated; all by default')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keep = set(map(int, args.subjects.split(','))) if args.subjects else None
    archive = zipfile.ZipFile(args.zip)
    mats = sorted(n for n in archive.namelist() if n.endswith('_eeg.mat'))
    done = pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        for name in mats:
            sub, ses = int(name.split('sub-')[1][:2]), int(name.split('ses-')[1][:2])
            if keep is not None and sub not in keep:
                continue
            path = archive.extract(name, tmp)
            data = sio.loadmat(path, simplify_cells=True)['data']
            os.remove(path)
            table = data['dataTable']
            frame = pd.DataFrame([list(r) for r in table[1:]], columns=list(table[0]))
            frame.insert(0, 'ses', ses)
            frame.insert(0, 'sub', sub)
            frame['fs'] = data['fs']
            frame['Comments'] = frame['Comments'].astype(str).replace('[]', '')
            frame = frame.drop(columns=['Tgt1', 'Tgt2', 'Tgt3', 'Tgt4'])
            done = pd.concat([done, frame], ignore_index=True)
            print(sub, ses, len(frame), flush=True)
    done.to_csv(out / 'datatable.csv', index=False)


if __name__ == '__main__':
    main()
