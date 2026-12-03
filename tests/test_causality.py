import argparse
import copy
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mne
import numpy as np
import pandas as pd
import scipy.signal

# Main-text scripts on the import path.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'main'))

import information_gain  # noqa: E402
from reach_or_cue import decoders, slots, thapa  # noqa: E402
from reach_or_cue.evaluation import make_model  # noqa: E402
from reach_or_cue.features import F_MRCP, causal_filter, eeg_features, sample_at  # noqa: E402
from reach_or_cue.ica import clean, load_cleaner  # noqa: E402
from reach_or_cue.slots import LABELS, slot_labels  # noqa: E402

# Replacement after t0.
FILL     = 1e6   # signal units after loading (uV; WAY raw counts)
FAR      = 1e9   # s, pending end moved here in the far-end variant
TOL_GRID = 1e-6  # s, grid point counted as at or before t0
TOL_SAMP = 1e-6  # samples, last sample at or before t0

# Test power: a zero-phase filter must differ.
CONTROL = ('0 control', 'zero-phase MRCP filter (must differ)')

# Fixed models.
KEY    = '+0.00'
C_FILE = {'way':    ('../results/way/2026-11-29_slot_gain/c_{pid}.csv',
                     '../results/way/2026-11-29_slot_gain_timeclip/c_{pid}.csv'),
          'thapa':  ('../results/thapa/2026-11-29_linear_stage1/c_{pid}.csv', None),
          'kueper': ('../results/kueper/2026-11-29_linear_stage1/c_{pid}.csv', None)}
EEGNET_LOW = {'way': 0.1, 'thapa': 0.1, 'kueper': 0.05} # Hz, low cut-off chosen per dataset

# Cases: one dev run each; thapa1000 covers the 1000 Hz anti-alias and decimation path.
CASES = {'way':       {'dataset': 'way', 'pid': 1, 'run': 1, 'data_root': '../data/way',
                       'events': None, 'labels': 'audit',
                       'ica': '../results/way/2026-11-27_ica_fits'},
         'thapa':     {'dataset': 'thapa', 'pid': 1, 'run': (1, 1), 'data_root': '../data/thapa',
                       'events': '../results/thapa/2026-11-27_onsets', 'labels': None,
                       'ica': '../results/thapa/2026-11-27_ica_fits'},
         'thapa1000': {'dataset': 'thapa', 'pid': 13, 'run': (1, 1), 'data_root': '../data/thapa',
                       'events': '../results/thapa/2026-11-27_onsets', 'labels': None,
                       'ica': '../results/thapa/2026-11-27_ica_fits'},
         'kueper':    {'dataset': 'kueper', 'pid': 'AV82', 'run': 1,
                       'data_root': '../data/kueper/EEG_dataset',
                       'events': '../results/kueper/2026-11-27_split/split.csv', 'labels': None,
                       'ica': '../results/kueper/2026-11-27_ica_fits'}}

# Variants: target time (s) or 'cue', deletion mode; spec is the pre-specified case.
VARIANTS = {'spec':    (120.00, 'delete'),
            'half':    (120.05, 'delete'),
            'cue':     ('cue', 'delete'),
            'cue_far': ('cue', 'far')}

# Cue variant: second grid point after the first cue onset from this time.
CUE_FROM  = 120.0 # s
STATE_COL = {'way': 'tf_led_on', 'thapa': 'tf_cue'}

# Event time columns per dataset.
WAY_LIFT_COLS = ('led_on', 'hand_start', 'hand_stop', 'hand_start_dataset')
WAY_LED_COLS  = ('led_on', 'led_off')
WAY_ENDS      = ('led_off', 'hand_stop')
THAPA_COLS    = ('tone', 'end', 'onset', 'audit_onset', 'audit_anchor', 'ret_start', 'ret_end')
THAPA_ENDS    = ('end', 'ret_end')


def main():
    parser = argparse.ArgumentParser(description='Causality test: replace signals and events '
                                                 'after t0, outputs at or before t0 must match '
                                                 'bit for bit.')
    parser.add_argument('--cases', default=','.join(CASES))
    parser.add_argument('--variants', default=','.join(VARIANTS))
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    rows = []
    for name in args.cases.split(','):
        rows += run_case(name, args.variants.split(','))
    table = pd.DataFrame(rows)
    with pd.option_context('display.width', 200, 'display.max_rows', 500):
        print(table.to_string(index=False))
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        table.to_csv(Path(args.out) / 'causality.csv', index=False)
    for v, g in table.groupby('variant', sort=False):
        print(f'{v}: {int(g["ok"].sum())}/{len(g)} comparisons as expected')
    return 0 if table['ok'].all() else 1


def run_case(name, variants):
    case  = CASES[name]
    ds    = case['dataset']
    orig  = _load(ds, case)
    held  = case['run'][1] if ds == 'thapa' else case['run']
    fixed = _fit_models(ds, case, orig, held)
    out_o = _outputs(ds, case, orig[held], held, fixed)
    print(f'{name}: models fitted, held {held}', flush=True)
    rows = []
    for v in variants:
        target, mode = VARIANTS[v]
        t = orig[held]['t']
        if target == 'cue':
            t0 = _cue_t0(ds, orig[held])
            if t0 is None:
                continue
        else:
            t0 = float(t[int(np.argmin(np.abs(t - target)))])
        with _perturbed(ds, case, held, t0, mode) as pcase:
            pert = _load(ds, pcase, only=held)
        out_p = _outputs(ds, case, pert[held], held, fixed)
        for (item, part), (a, kind) in out_o.items():
            b = out_p[(item, part)][0]
            res = _compare(a, b, kind, orig[held], pert[held], t0)
            want = (item, part) != CONTROL
            rows.append({'case': name, 'dataset': ds, 'pid': case['pid'], 'variant': v, 't0': t0,
                         'mode': mode, 'fs_native': _native_fs(ds, case, held),
                         'item': item, 'part': part, **res, 'expect_same': want,
                         'ok': res['identical'] == want})
        print(f'{name} {v} t0={t0!r}: done', flush=True)
    return rows


def test_causality():
    assert all(r['ok'] for name in CASES for r in run_case(name, list(VARIANTS)))


def _cue_t0(ds, unit):
    if ds not in STATE_COL:
        return None
    t, s = unit['t'], unit['time'][STATE_COL[ds]].to_numpy()
    on = np.flatnonzero((t >= CUE_FROM) & (s > 0) & (np.r_[0.0, s[:-1]] == 0))
    return float(t[on[0] + 1]) if len(on) else None


def _outputs(ds, case, unit, held, fixed):
    # Outputs compared: (item, part) -> (array, 'sample' or 'grid').
    out = {}
    cleaner = load_cleaner(case['ica'], case['pid'], held)
    eeg_c = clean(unit['eeg'], cleaner)
    sos = scipy.signal.butter(2, F_MRCP, btype='bandpass', fs=eeg_c['fs'], output='sos')
    out[CONTROL] = (sample_at(scipy.signal.sosfiltfilt(sos, eeg_c['sig'], axis=0), eeg_c['fs'],
                              unit['t']), 'grid')
    out[('1 ICA-cleaned EEG', 'all channels')] = (eeg_c['sig'], 'sample')

    feats = eeg_features(eeg_c, unit['t'], band=F_MRCP, causal=True)
    mrcp  = [c for c in feats.columns if c.startswith('eeg_mrcp_')]
    power = [c for c in feats.columns if not c.startswith('eeg_mrcp_')]
    out[('2 linear features', 'EEG MRCP lags')] = (feats[mrcp].to_numpy(), 'grid')
    out[('2 linear features', 'EEG mu/beta power')] = (feats[power].to_numpy(), 'grid')
    if ds == 'way':
        out[('2 linear features', 'EMG envelope lags')] = (unit['emg'].to_numpy(), 'grid')

    tm = fixed['time']
    out[('3 time features', 'raw')] = (unit['time'].to_numpy(float), 'grid')
    out[('3 time features', 'spline (fixed fit)')] = (tm[:-1].transform(unit['time']), 'grid')

    for name in ('xdawn', 'eegnet'):
        sig, ends = _decoder_signal(ds, case, unit, held, name)
        cfg = decoders.DECODERS[name]
        w = decoders._windows(sig, ends, fixed[f'step_{name}'], cfg['n'])
        out[('4 decoder windows', f'{cfg["name"]} input')] = (w, 'grid')
    sig, ends = _decoder_signal(ds, case, unit, held, 'eegnet')
    std = (sig - fixed['eegnet_mean']) / fixed['eegnet_sd']
    out[('4 decoder windows', 'EEGNet standardized input')] = (
        decoders._windows(std.astype(np.float32), ends, fixed['step_eegnet'],
                          decoders.DECODERS['eegnet']['n']), 'grid')

    out[('5 scores', 'EEG first stage')] = (fixed['eeg'].decision_function(feats.to_numpy()),
                                            'grid')
    out[('5 scores', 'time model')] = (tm.decision_function(unit['time']), 'grid')
    if ds == 'way':
        out[('5 scores', 'EMG first stage')] = (
            fixed['emg'].decision_function(unit['emg'].to_numpy()), 'grid')
    out[('5 scores', 'EEGNet (CPU)')] = (_eegnet_scores(fixed, std, ends, 'cpu'), 'grid')
    out[('5 scores', 'EEGNet (GPU, same batches)')] = (_eegnet_scores(fixed, std, ends, 'cuda'),
                                                       'grid')
    return out


def _decoder_signal(ds, case, unit, held, name):
    cfg  = decoders.DECODERS[name]
    eeg  = unit['eeg']
    fs   = eeg['fs']
    low  = 0.05 if name == 'xdawn' else EEGNET_LOW[ds]
    sos_bp = scipy.signal.butter(decoders.BP_ORDER, (low, cfg['hi']), btype='bandpass', fs=fs,
                                 output='sos')
    sos_aa = scipy.signal.butter(decoders.AA_ORDER, cfg['aa'], btype='lowpass', fs=fs, output='sos')
    cl = load_cleaner(case['ica'], case['pid'], held)
    x  = eeg['sig'] - eeg['sig'].mean(axis=1, keepdims=True) if cl['car'] else eeg['sig']
    filt = causal_filter(sos_aa, causal_filter(sos_bp, x)).astype(np.float32)
    sig  = filt @ cl['A'].astype(np.float32).T
    ends = np.floor(unit['t'] * fs + 1e-9).astype(int)
    step = int(round(fs / cfg['fs']))
    assert ends.min() - step * (cfg['n'] - 1) >= 0, 'window reaches before the run start'
    return sig, ends


def _eegnet_scores(fixed, std, ends, device):
    import torch
    model = fixed['eegnet_cpu'] if device == 'cpu' else fixed['eegnet_gpu']
    big = torch.from_numpy(std.astype(np.float32)).to(device)
    return decoders._infer(model, big, ends, fixed['step_eegnet'], decoders.DECODERS['eegnet']['n'])


def _fit_models(ds, case, units, held):
    # Fixed models fitted once on the other dev runs (original data).
    runs  = sorted(units)
    train = [r for r in runs if r != held]
    y = {r: slot_labels(units[r]['t'], units[r]['moves'], units[r]['rs'], *LABELS[KEY])[0]
         for r in runs}
    for r in runs:
        units[r].setdefault('y', {})[KEY] = y[r]
    c_lin, c_time = _c_values(ds, case, held)
    fixed = {}

    cleaner = load_cleaner(case['ica'], case['pid'], held)
    X = {r: eeg_features(clean(units[r]['eeg'], cleaner), units[r]['t'], band=F_MRCP,
                         causal=True).to_numpy()
         for r in train}
    fixed['eeg'] = make_model(c_lin.get('EEG', 1.0)).fit(
        *information_gain._stack(X, y, train, units))
    if ds == 'way':
        X = {r: units[r]['emg'].to_numpy() for r in train}
        fixed['emg'] = make_model(c_lin.get('EMG', 1.0)).fit(
            *information_gain._stack(X, y, train, units))
    X = {r: units[r]['time'] for r in train}
    fixed['time'] = information_gain._timing_builder(ds, clip=True)(c_time).fit(
        *information_gain._stack(X, y, train, units))

    for name in ('xdawn', 'eegnet'):
        cfg = decoders.DECODERS[name]
        fixed[f'step_{name}'] = int(round(units[held]['eeg']['fs'] / cfg['fs']))
    fixed.update(_fit_eegnet(ds, case, units, held, train, y))
    return fixed


def _fit_eegnet(ds, case, units, held, train, y):
    import torch
    cfg = decoders.DECODERS['eegnet']
    sig, ends = {}, {}
    for r in sorted(units):
        sig[r], ends[r] = _decoder_signal(ds, case, units[r], held, 'eegnet')
    stats = np.concatenate([sig[r][ends[r][0]:ends[r][-1] + 1] for r in train])
    mean, sd = stats.mean(axis=0), stats.std(axis=0) + 1e-6
    runs = sorted(units)
    off, o = {}, 0
    for r in runs:
        off[r] = o
        o += len(sig[r])
    dev = torch.device('cuda')
    big = torch.from_numpy(np.concatenate([(sig[r] - mean) / sd for r in runs])
                           .astype(np.float32)).to(dev)
    gi  = {r: ends[r] + off[r] for r in runs}
    if len(train) >= 2:
        tr, va = decoders._labeled(y, train[:-1]), decoders._labeled(y, train[-1:])
    else:
        tr, va = decoders._split_last(y, units, train[0], None)
    step = int(round(units[held]['eeg']['fs'] / cfg['fs']))
    model, info = decoders._train_eegnet(big, gi, y, tr, va, step, cfg, dev)
    print(f'  EEGNet trained: {info}', flush=True)
    del big
    torch.cuda.empty_cache()
    model.eval()
    return {'eegnet_gpu': model, 'eegnet_cpu': copy.deepcopy(model).to('cpu').eval(),
            'eegnet_mean': mean, 'eegnet_sd': sd}


def _c_values(ds, case, held):
    lin_path, time_path = C_FILE[ds]
    c_lin, c_time = {}, 1.0
    p = Path(ROOT / lin_path.format(pid=case['pid']))
    if p.exists():
        c = pd.read_csv(p, dtype={'key': str})
        c = c[(c['held'] == held) & (c['key'] == KEY)]
        c_lin = dict(zip(c['model'], c['c']))
    if time_path:
        p = Path(ROOT / time_path.format(pid=case['pid']))
        c = pd.read_csv(p, dtype={'key': str})
        c = c[(c['held'] == held) & (c['key'] == KEY) & (c['model'] == 'Time')]
        c_time = float(c['c'].iloc[0])
    return c_lin, c_time


def _load(ds, case, only=None):
    args = SimpleNamespace(data_root=str(ROOT / case['data_root']), labels=case['labels'],
                           events=str(ROOT / case['events']) if case['events'] else None,
                           causal_sample=True)
    if 'events_path' in case:
        args.events = case['events_path']
    units = slots.LOADERS[ds](args, case['pid'])
    if only is not None:
        units = {only: units[only]}
    return units


def _native_fs(ds, case, held):
    if ds == 'way':
        return 500.0
    if ds == 'thapa':
        vhdr = Path(f'{thapa.run_stem(ROOT / case["data_root"], case["pid"], *case["run"])}'
                    '_eeg.vhdr')
    else:
        split = pd.read_csv(ROOT / case['events'])
        row = split[(split['participant'] == case['pid']) & (split['set'] == held)]
        vhdr = ROOT / case['data_root'] / row['file'].iloc[0]
    for line in vhdr.read_text(encoding='latin-1').splitlines():
        if line.startswith('SamplingInterval='):
            return 1e6 / float(line.split('=')[1])
    return np.nan


@contextmanager
def _perturbed(ds, case, held, t0, mode):
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        pcase = dict(case)
        if ds == 'way':
            stack.enter_context(mock.patch.object(slots, 'load_series',
                                                  _way_series(slots.load_series, held, t0)))
            stack.enter_context(mock.patch.object(
                slots, 'load_lifts', _way_events(slots.load_lifts, held, t0, mode,
                                                 WAY_LIFT_COLS)))
            stack.enter_context(mock.patch.object(
                slots, 'load_led_off', _way_events(slots.load_led_off, held, t0, mode,
                                                   WAY_LED_COLS)))
        elif ds == 'thapa':
            ses, run = case['run']
            ev = pd.read_csv(Path(ROOT / case['events']) / f'events_sub{case["pid"]:02d}.csv')
            ev = ev[(ev['ses'] == ses) & (ev['run'] == run)]
            _thapa_truncate(ev, t0, mode).to_csv(tmp / f'events_sub{case["pid"]:02d}.csv',
                                                 index=False)
            pcase['events_path'] = str(tmp)
            stem = f'sub-{case["pid"]:02d}_ses-{ses:02d}_task-{thapa.TASK}_run-{run:04d}'
            stack.enter_context(_raw_patch(stem, t0, delete_annotations=False))
        else:
            split = pd.read_csv(ROOT / case['events'])
            row = split[(split['participant'] == case['pid']) & (split['set'] == held)]
            row.to_csv(tmp / 'split.csv', index=False)
            pcase['events_path'] = str(tmp / 'split.csv')
            stack.enter_context(_raw_patch(Path(row['file'].iloc[0]).stem, t0,
                                           delete_annotations=True))
        yield pcase


def _way_series(orig, held, t0):
    def load(pdir, pid, run):
        out = orig(pdir, pid, run)
        if run == held:
            for name in ('eeg', 'emg'):
                s = out[name]
                cut = int(np.floor(t0 * s['fs'] + TOL_SAMP))
                s['sig'] = s['sig'].copy()
                s['sig'][cut + 1:] = FILL
        return out
    return load


def _way_events(orig, held, t0, mode, cols):
    def load(*a, **k):
        ev = orig(*a, **k)
        own = ev['run'] == held
        ev = ev[~(own & (ev['led_on'] > t0))].copy()
        own = ev['run'] == held
        for c in cols:
            if c in ev:
                late = own & (ev[c] > t0)
                ev.loc[late, c] = FAR if (mode == 'far' and c in WAY_ENDS) else np.nan
        if 'rt' in ev:
            ev['rt'] = ev['hand_start'] - ev['led_on']
        return ev.reset_index(drop=True)
    return load


def _thapa_truncate(ev, t0, mode):
    ev = ev[ev['tone'] <= t0].copy()
    for c in THAPA_COLS:
        late = ev[c] > t0
        ev.loc[late, c] = FAR if (mode == 'far' and c in THAPA_ENDS) else np.nan
    ev['rt'] = ev['onset'] - ev['tone']
    ev['valid'] = ev['valid'].astype(bool) & ev['onset'].notna()
    ev['ret_found'] = ev['ret_found'].astype(bool) & ev['ret_end'].notna() & \
        ev['ret_start'].notna()
    return ev


@contextmanager
def _raw_patch(stem, t0, delete_annotations):
    orig = mne.io.read_raw_brainvision

    def read(fname, *a, **k):
        raw = orig(fname, *a, **k)
        if Path(fname).stem.replace('_eeg', '') == stem.replace('_eeg', ''):
            cut = int(np.floor(t0 * raw.info['sfreq'] + TOL_SAMP))
            raw._data[:, cut + 1:] = FILL * 1e-6
            if delete_annotations:
                late = np.flatnonzero(raw.annotations.onset > t0)
                raw.annotations.delete(late)
        return raw

    with mock.patch.object(mne.io, 'read_raw_brainvision', read):
        yield


def _compare(a, b, kind, unit_o, unit_p, t0):
    if kind == 'sample':
        n = int(np.floor(t0 * unit_o['eeg']['fs'] + TOL_SAMP)) + 1
        times = np.arange(n) / unit_o['eeg']['fs']
    else:
        t_o, t_p = unit_o['t'], unit_p['t']
        n = int(np.sum(t_o <= t0 + TOL_GRID))
        assert np.array_equal(t_o[:n], t_p[:n]), 'grids differ before t0'
        times = t_o[:n]
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = min(len(a), len(b))
    a2, b2 = a[:m].reshape(m, -1), b[:m].reshape(m, -1)
    same = ((a2 == b2) | (np.isnan(a2) & np.isnan(b2))).all(axis=1)
    diff = np.abs(a2[:n] - b2[:n])
    diff[(a2[:n] == b2[:n]) | (np.isnan(a2[:n]) & np.isnan(b2[:n]))] = 0.0
    diff[~np.isfinite(diff)] = np.inf
    bad = ~same[:n]
    return {'n_compared': n, 'max_abs_diff': float(diff.max()) if diff.size else 0.0,
            'n_rows_diff': int(bad.sum()),
            'first_diff_t': float(times[np.argmax(bad)]) if bad.any() else np.nan,
            'identical': not bad.any(), 'share_after_diff': float(np.mean(~same[n:]))}


if __name__ == '__main__':
    sys.exit(main())
