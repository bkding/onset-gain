import argparse
import re
import zipfile
from pathlib import Path

from reach_or_cue.config import PARTICIPANTS

# Copy buffer.
CHUNK = 1 << 22 # bytes


def main():
    parser = argparse.ArgumentParser(description='Extract the WAY-EEG-GAL series and lift tables '
                                                 'from the figshare archives.')
    parser.add_argument('zip_dir', help='folder holding P1.zip ... P12.zip')
    parser.add_argument('out_dir', help='data folder, one P# subfolder per participant')
    parser.add_argument('--participants', default=','.join(str(p) for p in PARTICIPANTS['way']))
    args = parser.parse_args()
    for pid in args.participants.split(','):
        _extract(Path(args.zip_dir), Path(args.out_dir), pid)


def _extract(zip_dir, out_dir, pid):
    archive = zipfile.ZipFile(zip_dir / f'P{pid}.zip')
    out = out_dir / f'P{pid}'
    out.mkdir(parents=True, exist_ok=True)
    for info in archive.infolist():
        name = Path(info.filename).name
        if not re.fullmatch(rf'HS_P{pid}_S\d+\.mat|P{pid}_AllLifts\.mat', name):
            continue
        dst = out / name
        if dst.exists() and dst.stat().st_size == info.file_size:
            continue
        tmp = dst.with_suffix('.part')
        with archive.open(info) as src, open(tmp, 'wb') as f:
            while chunk := src.read(CHUNK):
                f.write(chunk)
        tmp.replace(dst)
        print(f'P{pid} {name} {info.file_size / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()
