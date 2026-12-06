import argparse
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io

from onset_gain.config import MIN_RT
from onset_gain.way import lift_table, load_series, split_runs
from onset_gain.features import emg_envelope, sample_at
from onset_gain.onsets import (EMG_SD, EPOCH, FS_EP, ORIG_THR, emg_onset, onset_audit,
                                 original_onset, wrist_speed)

# Validation gates.
NORMAL_RT          = 1.0          # s, dataset reaction time of ordinary trials
ORDINARY_SHIFT     = (0.0, 0.150) # s, median dataset - audit in ordinary trials
MISLABELED_EARLIER = 0.95         # fraction of mislabeled trials with audit before dataset
EMG_GAP_MAX        = 0.100        # s, |median EMG - audit, mislabeled minus ordinary|
EXCLUDED_SUB_MAX   = 0.05         # excluded fraction per participant, reported
EXCLUDED_ALL_MAX   = 0.10         # excluded fraction overall, stop
SLOW_RT            = 1.5          # s, audit reaction times plotted one by one
REPRO_TOL          = 0.002        # s, one sample
EMG_BASE           = (-0.5, 0.0)  # s, baseline before LED

# Plots.
N_RANDOM  = 10
SEED      = 0
INK       = '#0b0b0b'
INK_2     = '#52514e'
SURFACE   = '#fcfcfb'
C_DATASET = '#d6402a'
C_AUDIT   = '#2a78d6'
C_EMG     = '#1baf7a'


def main():
    parser = argparse.ArgumentParser(description='Audit hand-start labels on WAY-EEG-GAL dev '
                                                 'series, with a reproduction of the original rule '
                                                 'and validation gates.')
    parser.add_argument('data_root', help='folder holding P1, P2, ... subfolders')
    parser.add_argument('zip_root', help='folder holding the original P#.zip files')
    parser.add_argument('long_rt_trials', help='trials.csv from prepare/way/long_rt.py')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='onsets_audit_out')
    parser.add_argument('--holdout', choices=('test',),
                        help='label the test series with the frozen rule (once, at unblinding)')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [int(p) for p in args.participants.split(',')]
    if args.holdout == 'test':
        label_test(Path(args.data_root), pids, out_dir)
        return
    trials = []
    for pid in pids:
        pdir = Path(args.data_root) / f'P{pid}'
        t = label_participant(pdir, pid, Path(args.zip_root) / f'P{pid}.zip')
        t[['run', 'lift', 'onset']].to_csv(pdir / f'P{pid}_onsets_audit.csv', index=False)
        trials.append(t)
    trials = pd.concat(trials, ignore_index=True)
    trials = _mark_mislabeled(trials, pd.read_csv(args.long_rt_trials))
    trials.to_csv(out_dir / 'onsets_audit.csv', index=False)
    gates = validate(trials, out_dir)
    for pid in pids:
        _plot_participant(trials[trials['pid'] == pid], pid, Path(args.data_root) / f'P{pid}',
                          out_dir)
    _plot_slow(trials, Path(args.data_root), out_dir)
    print('\nGATES PASSED' if gates else '\nGATES FAILED')


def label_test(root, pids, out_dir):
    # Test series: the audit rule alone, validation on the dev series only.
    trials = []
    for pid in pids:
        pdir  = root / f'P{pid}'
        lifts = _all_lifts(pdir, pid)
        rows  = []
        for run in split_runs(lifts)[1]:
            ev    = lifts[lifts['run'] == run].sort_values('lift')
            kin   = load_series(pdir, pid, run)['kin']
            speed = wrist_speed(kin)
            fs    = kin['fs']
            for _, e in ev.iterrows():
                i_led, i_touch = (int(np.floor(fs * e[c] + 0.5)) for c in ('led', 'touch'))
                rows.append({'pid': pid, 'run': run, 'lift': int(e['lift']), 'led': e['led'],
                             'dataset': e['dataset'],
                             **onset_audit(speed, fs, i_led, i_touch)})
            print(f'P{pid} S{run}: {len(ev)} test trials', flush=True)
        t = pd.DataFrame(rows)
        t[['run', 'lift', 'onset']].to_csv(pdir / f'P{pid}_onsets_audit_test.csv', index=False)
        trials.append(t)
    trials = pd.concat(trials, ignore_index=True)
    trials['excluded'] = trials['onset'].isna()
    trials.to_csv(out_dir / 'onsets_audit_test.csv', index=False)
    print(trials.groupby('pid')['excluded'].agg(['size', 'sum']).to_string())


def label_participant(pdir, pid, zpath):
    lifts = _all_lifts(pdir, pid)
    runs, test_runs = split_runs(lifts)
    t_ep = np.arange(EPOCH[0], EPOCH[1], 1 / FS_EP)
    rows = []
    for run in runs:
        ev     = lifts[lifts['run'] == run].sort_values('lift')
        series = load_series(pdir, pid, run)
        kin    = series['kin']
        speed  = wrist_speed(kin)
        fs     = kin['fs']
        emg    = np.log(emg_envelope(series['emg']['sig'], series['emg']['fs']))
        wins   = _ws_windows(zpath, pid, run)
        assert len(wins) == len(ev), (pid, run, len(wins), len(ev))
        for (_, e), w in zip(ev.iterrows(), wins):
            # Original rule on the WS window, window time.
            w_speed = wrist_speed({'sig': np.asarray(w.kin, float), 'names': kin['names'],
                                   'fs': fs})
            k = original_onset(w_speed, int(np.floor(fs * e['w_touch'] + 0.5)) - 1)
            repro_ws = np.nan if k is None else (k + 1) / fs

            # Original rule on the continuous series.
            i_led, i_touch = (int(np.floor(fs * e[c] + 0.5)) for c in ('led', 'touch'))
            k = original_onset(speed, i_touch)
            repro_hs = np.nan if k is None else k / fs

            # Audit and EMG onset.
            audit = onset_audit(speed, fs, i_led, i_touch)
            em = sample_at(emg, series['emg']['fs'], e['led'] + t_ep)
            base = (t_ep >= EMG_BASE[0]) & (t_ep < EMG_BASE[1])
            ez = ((em - em[base].mean(axis=0)) / em[base].std(axis=0)).max(axis=1)
            rows.append({'pid': pid, 'run': run, 'lift': int(e['lift']),
                         'block': int(e['block']), 'led': e['led'], 'touch': e['touch'],
                         'dataset': e['dataset'], 'w_dataset': e['w_dataset'],
                         'repro_ws': repro_ws, 'repro_hs_series': repro_hs, **audit,
                         'emg_onset': e['led'] + emg_onset(t_ep, ez > EMG_SD)})
        print(f'P{pid} S{run}: {len(ev)} trials', flush=True)
    t = pd.DataFrame(rows)
    t['excluded'] = t['onset'].isna()
    t['rt_dataset'] = t['dataset'] - t['led']
    t['rt_audit'] = t['onset'] - t['led']
    print(f'P{pid}: dev series {runs}, test series {test_runs} untouched', flush=True)
    return t


def validate(t, out_dir):
    keep   = t[~t['excluded']]
    normal = keep[(keep['rt_dataset'] <= NORMAL_RT) & ~keep['mislabeled']]
    mis    = t[t['mislabeled']]
    mis_k  = mis[~mis['excluded']]
    lines, ok = [], True

    # Reproduction of the original rule.
    for col, ref in (('repro_ws', 'w_dataset'), ('repro_hs_series', 'dataset')):
        d = (t[col] - t[ref]).abs()
        lines.append(f'reproduction {col} vs {ref}: within one sample '
                     f'{np.mean(d <= REPRO_TOL + 1e-9):.1%}, median |diff| '
                     f'{1000 * d.median():.1f} ms, max {1000 * d.max():.1f} ms')
    rep = (t.assign(ws_match=(t['repro_ws'] - t['w_dataset']).abs() <= REPRO_TOL + 1e-9,
                    hs_match=(t['repro_hs_series'] - t['dataset']).abs() <= REPRO_TOL + 1e-9)
             .groupby('pid')[['ws_match', 'hs_match']].mean())
    rep.to_csv(out_dir / 'reproduction.csv')

    # Noise floor.
    noise = (t.assign(series=np.where(t['block'] == 1, 'weight', 'surface/mixed'),
                      at_floor=np.isclose(t['threshold'], 1.0),
                      above_orig=t['threshold'] > ORIG_THR)
              .groupby(['pid', 'series'])
              .agg(n=('lift', 'size'), base_mean=('base_mean', 'median'),
                   base_sd=('base_sd', 'median'), thr_median=('threshold', 'median'),
                   thr_at_1cm=('at_floor', 'mean'), thr_above_5cm=('above_orig', 'sum')))
    noise.to_csv(out_dir / 'noise_floor.csv')
    lines.append(f'threshold at 1 cm/s floor: {np.isclose(t["threshold"], 1.0).mean():.1%}; '
                 f'baseline + 3 SD: {1 - np.isclose(t["threshold"], 1.0).mean():.1%}; '
                 f'above 5 cm/s: {int((t["threshold"] > ORIG_THR).sum())} trials')

    # Ordering.
    a = ((keep['onset'] > keep['led']) & (keep['onset'] < keep['anchor'])
         & (keep['anchor'] <= keep['touch'] + 1e-9))
    lines.append(f'ordering: LED < audit < anchor <= touch in {a.mean():.2%} of {len(keep)} '
                 'kept trials')
    ok &= bool(a.all())

    # Ordinary trials.
    d = normal['dataset'] - normal['onset']
    lines.append(f'ordinary: n={len(normal)}, audit earlier in {np.mean(d > 0):.1%}, '
                 f'median dataset - audit {1000 * d.median():.1f} ms '
                 f'(gate {1000 * ORDINARY_SHIFT[0]:.0f}-{1000 * ORDINARY_SHIFT[1]:.0f})')
    ok &= bool(ORDINARY_SHIFT[0] <= d.median() <= ORDINARY_SHIFT[1])

    # Mislabeled trials.
    c1 = np.mean(mis_k['onset'] < mis_k['dataset'])
    lines.append(f'mislabeled earlier: n={len(mis)} ({len(mis) - len(mis_k)} excluded), '
                 f'audit before dataset in {c1:.1%} (gate >= {MISLABELED_EARLIER:.0%})')
    ok &= bool(c1 >= MISLABELED_EARLIER)
    m_mis = (mis_k['emg_onset'] - mis_k['onset']).median()
    m_nor = (normal['emg_onset'] - normal['onset']).median()
    lines.append(f'mislabeled EMG: median EMG - audit, mislabeled {1000 * m_mis:.0f} ms, ordinary '
                 f'{1000 * m_nor:.0f} ms, |diff| {1000 * abs(m_mis - m_nor):.0f} ms (gate < '
                 f'{1000 * EMG_GAP_MAX:.0f})')
    ok &= bool(abs(m_mis - m_nor) < EMG_GAP_MAX)
    rt3 = mis_k['rt_audit']
    lines.append(f'mislabeled RT: audit RT median {rt3.median():.3f} s, IQR '
                 f'{rt3.quantile(0.25):.3f}-{rt3.quantile(0.75):.3f}, > {SLOW_RT} s: '
                 f'{int((rt3 > SLOW_RT).sum())} '
                 f'({mis_k.loc[rt3 > SLOW_RT, "pid"].value_counts().to_dict()})')

    # Exclusions.
    exc = t.groupby('pid')['excluded'].agg(['sum', 'mean'])
    exc['reasons'] = t[t['excluded']].groupby('pid')['reason'].agg(
        lambda s: s.value_counts().to_dict())
    exc.to_csv(out_dir / 'exclusions.csv')
    over = exc[exc['mean'] > EXCLUDED_SUB_MAX]
    lines.append(f'exclusions: {int(t["excluded"].sum())} of {len(t)} '
                 f'({t["excluded"].mean():.1%}); '
                 f'participants over {EXCLUDED_SUB_MAX:.0%}: {over["mean"].round(3).to_dict()}')
    ok &= bool(t['excluded'].mean() <= EXCLUDED_ALL_MAX)

    # Descriptives.
    fs = t[~t['excluded']]
    lines.append(f'false starts under audit (RT < {MIN_RT}s): '
                 f'{int((fs["rt_audit"] < MIN_RT).sum())}, '
                 f'under dataset: {int((t["rt_dataset"] < MIN_RT).sum())}')
    per = (fs.groupby('pid').agg(
        rt_dataset=('rt_dataset', 'median'), rt_audit=('rt_audit', 'median'),
        shift_ms=('rt_dataset', lambda s: 1000 * (s - fs.loc[s.index, 'rt_audit']).median())))
    per.to_csv(out_dir / 'per_participant.csv')
    lines.append(per.round(3).to_string())
    lines.append(rep.round(3).to_string())
    lines.append(noise.round(3).to_string())
    lines.append(exc.to_string())
    text = '\n'.join(lines)
    (out_dir / 'summary.txt').write_text(text + f'\n\nGATES {"PASSED" if ok else "FAILED"}\n',
                                         encoding='utf-8')
    print(text)
    return ok


def _all_lifts(pdir, pid):
    lifts, col, t0 = lift_table(pdir, pid)

    # Series clock and window clock.
    touch = lifts[:, col['tFirstDigitTouch']]
    touch = np.where(np.isnan(touch), lifts[:, col['tLiftOff']], touch)
    return pd.DataFrame({'run': lifts[:, col['Run']].astype(int),
                         'lift': lifts[:, col['Lift']].astype(int),
                         'block': lifts[:, col['BlockType']].astype(int),
                         'led': t0 + lifts[:, col['LEDOn']], 'touch': t0 + touch,
                         'dataset': t0 + lifts[:, col['tHandStart']],
                         'w_dataset': lifts[:, col['tHandStart']], 'w_touch': touch,
                         'w_offset': t0})


def _ws_windows(zpath, pid, run):
    with zipfile.ZipFile(zpath) as z:
        ws = scipy.io.loadmat(io.BytesIO(z.read(f'WS_P{pid}_S{run}.mat')),
                              squeeze_me=True, struct_as_record=False)['ws']
    return list(np.atleast_1d(ws.win))


def _mark_mislabeled(t, long_rt):
    mis = long_rt[long_rt['long'] & (long_rt['peak_time'] < long_rt['rt'])
                  & long_rt['pid'].isin(t['pid'].unique())]
    flag = np.zeros(len(t), bool)
    for _, m in mis.iterrows():
        hit = ((t['pid'] == m['pid']) & (t['run'] == m['run'])
               & np.isclose(t['rt_dataset'], m['rt'], atol=1e-6))
        assert hit.sum() == 1, (m['pid'], m['run'], m['rt'])
        flag |= hit.to_numpy()
    return t.assign(mislabeled=flag)


def _plot_participant(t, pid, pdir, out_dir):
    rng  = np.random.default_rng(SEED + pid)
    kept = t[~t['excluded'] & ~t['mislabeled']]
    pick = pd.concat([kept.iloc[rng.choice(len(kept), min(N_RANDOM, len(kept)), replace=False)],
                      t[t['mislabeled']], t[t['excluded']].head(4)])
    _plot_trials(pick, pdir, out_dir / f'trials_P{pid}.png',
                 f'P{pid}: {N_RANDOM} random kept trials, all trials flagged as mislabeled, '
                 f'up to 4 excluded')


def _plot_slow(t, data_root, out_dir):
    slow = t[t['mislabeled'] & (t['rt_audit'] > SLOW_RT)]
    if len(slow):
        for pid, g in slow.groupby('pid'):
            _plot_trials(g, data_root / f'P{pid}', out_dir / f'slow_P{pid}.png',
                         f'P{pid}: trials flagged as mislabeled with audit RT > {SLOW_RT} s')


def _plot_trials(pick, pdir, path, title):
    pid = int(pick['pid'].iloc[0])
    n   = len(pick)
    nc  = 6
    nr  = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.9 * nc, 2.1 * nr), facecolor=SURFACE,
                             squeeze=False)
    cache = {}
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        if r['run'] not in cache:
            kin = load_series(pdir, pid, int(r['run']))['kin']
            cache[r['run']] = (wrist_speed(kin), kin['fs'])
        speed, fs = cache[r['run']]
        i0, i1 = int((r['led'] - 0.5) * fs), int((r['touch'] + 0.5) * fs)
        tt = np.arange(i0, i1) / fs - r['led']
        ax.plot(tt, speed[i0:i1], color=INK, lw=0.8)
        ax.axhline(r['threshold'], color=INK_2, lw=0.6, ls='--')
        ax.axvline(0, color=INK_2, lw=0.6, ls=':')
        ax.axvline(r['dataset'] - r['led'], color=C_DATASET, lw=1.1)
        if np.isfinite(r['onset']):
            ax.axvline(r['onset'] - r['led'], color=C_AUDIT, lw=1.1)
        if np.isfinite(r['anchor']):
            ax.plot(r['anchor'] - r['led'], speed[int(round(r['anchor'] * fs))], 'v',
                    color=C_AUDIT, ms=4)
        if np.isfinite(r['emg_onset']):
            ax.axvline(r['emg_onset'] - r['led'], color=C_EMG, lw=1.1, ls='-.')
        flag = (' MIS' if r['mislabeled'] else '') + (' EXC' if r['excluded'] else '') + \
               (' THR>5' if r['threshold'] > ORIG_THR else '')
        ax.set_title(f'S{r["run"]} L{r["lift"]} dataset {r["rt_dataset"]:.2f} '
                     f'audit {r["rt_audit"]:.2f}{flag}',
                     fontsize=7, loc='left', color=INK)
        ax.tick_params(labelsize=6, colors=INK_2)
        ax.set_facecolor(SURFACE)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(f'{title}. Wrist speed (cm/s) from LED; red dataset, blue audit '
                 '(triangle = anchor), green dash-dot EMG onset, dashed threshold', fontsize=8,
                 color=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    main()
