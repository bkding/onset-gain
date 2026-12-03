import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal

from reach_or_cue.config import MIN_RT
from reach_or_cue.way import load_series
from reach_or_cue.features import emg_envelope, sample_at
from reach_or_cue.onsets import EMG_SD, EPOCH, FS_EP, emg_onset
from reach_or_cue.qc import hand_speed

# Trial selection.
LONG_RT  = 1.5 # s
DETECTOR = 'EMG'

# Epochs around LED on.
BASE       = (-0.5, 0.0) # s, baseline before LED
PEAK_AFTER = 1.0         # s after hand start, end of peak-speed search from LED
FOLLOW     = 0.3         # s, hand onset after trigger still counts as the same movement
RASTER_END = 5.0         # s, plotted range

# Hand speed.
HAND_SENSORS = ('P2', 'P3', 'P4')
F_KIN        = 10.0 # Hz, zero-phase low-pass of positions
SPEED_FRAC   = 0.05 # x peak speed
SPEED_SD     = 5.0  # baseline SDs

# Colors.
INK     = '#0b0b0b'
INK_2   = '#52514e'
SURFACE = '#fcfcfb'
C_HS    = '#2a78d6'
C_TRIG  = '#d6402a'
C_KIN   = '#1baf7a'


def main():
    parser = argparse.ArgumentParser(description='Kinematics and EMG around the first EMG '
                                                 'trigger in long reaction-time trials.')
    parser.add_argument('data_root', help='folder holding P1, P2, ... subfolders')
    parser.add_argument('online_dir', help='folder holding slope_trials_P#.csv and lifts_P#.csv')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='long_rt_out')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, epochs = [], []
    for pid in [int(p) for p in args.participants.split(',')]:
        r, e = check_participant(Path(args.data_root) / f'P{pid}', pid, Path(args.online_dir))
        rows += r
        epochs += e
    trials = pd.DataFrame(rows)
    trials.to_csv(out_dir / 'trials.csv', index=False)
    summarize(trials, out_dir)
    _plot_raster(trials, epochs, out_dir)
    _plot_examples(trials, epochs, out_dir)


def check_participant(pdir, pid, online_dir):
    trig  = pd.read_csv(online_dir / f'slope_trials_P{pid}.csv')
    trig  = trig[trig['features'] == DETECTOR]
    lifts = pd.read_csv(online_dir / f'lifts_P{pid}.csv')
    runs  = sorted(trig.loc[trig['rt'] > LONG_RT, 'run'].unique())
    t_ep  = np.arange(EPOCH[0], EPOCH[1], 1 / FS_EP)
    rows, epochs = [], []
    for run in runs:
        series = load_series(pdir, pid, run)
        speed  = _hand_speed(series['kin'])
        emg    = np.log(emg_envelope(series['emg']['sig'], series['emg']['fs']))
        ev     = lifts[(lifts['run'] == run) & (lifts['rt'] >= MIN_RT)].sort_values('led_on')
        tr     = trig[trig['run'] == run]
        assert np.allclose(ev['rt'].to_numpy(), tr['rt'].to_numpy())

        # Every valid trial in the series, long ones kept for plots.
        for (_, e), (_, t) in zip(ev.iterrows(), tr.iterrows()):
            led = e['led_on']
            sp  = sample_at(speed, series['kin']['fs'], led + t_ep)
            em  = sample_at(emg, series['emg']['fs'], led + t_ep)
            base = (t_ep >= BASE[0]) & (t_ep < BASE[1])
            peak = (t_ep >= 0) & (t_ep < e['rt'] + PEAK_AFTER)
            thr  = max(sp[base].mean() + SPEED_SD * sp[base].std(), SPEED_FRAC * sp[peak].max())
            ez   = ((em - em[base].mean(axis=0)) / em[base].std(axis=0)).max(axis=1)
            first = np.nan if t['censored'] else t['y']
            k     = int(np.argmin(np.abs(t_ep - first))) if np.isfinite(first) else None
            row = {'pid': pid, 'run': run, 'rt': e['rt'], 'long': e['rt'] > LONG_RT,
                   'first_trigger': first, 'early': bool(np.isfinite(first) and
                                                         first < e['rt'] - 1.0),
                   'kin_onset': emg_onset(t_ep, sp > thr),
                   'emg_onset': emg_onset(t_ep, ez > EMG_SD),
                   'speed_thr': thr, 'peak_time': t_ep[peak][np.argmax(sp[peak])],
                   'speed_at_trigger': sp[k] if k is not None else np.nan,
                   'emg_z_at_trigger': ez[k] if k is not None else np.nan}
            row['moving_at_trigger'] = bool(k is not None and sp[k] > thr)
            row['emg_at_trigger'] = bool(k is not None and ez[k] > EMG_SD)
            rows.append(row)
            if row['long']:
                epochs.append({'pid': pid, 'run': run, 'rt': e['rt'], 't': t_ep,
                               'speed': sp / sp[peak].max(), 'emg_z': ez,
                               'emg': em - em[base].mean(axis=0)})
        print(f'P{pid} S{run}: {int((ev["rt"] > LONG_RT).sum())} long trials', flush=True)
    return rows, epochs


def summarize(trials, out_dir):
    trials['kin_minus_label'] = trials['kin_onset'] - trials['rt']
    trials['emg_minus_label'] = trials['emg_onset'] - trials['rt']
    lng = trials[trials['long']]
    early = lng[lng['early']]
    follows = early['kin_onset'] - early['first_trigger'] <= FOLLOW
    cls = np.select([early['moving_at_trigger'], follows, early['emg_at_trigger']],
                    ['hand moving', f'hand starts within {FOLLOW:g} s', 'EMG without movement'],
                    'neither')
    summary = {
        'n_long': len(lng), 'n_early_trigger': len(early),
        'n_trigger_in_window_B': int((lng['first_trigger'] >= lng['rt'] - 1.0).sum()),
        'n_censored': int(lng['first_trigger'].isna().sum()),
        'early_hand_moving': int((cls == 'hand moving').sum()),
        'early_hand_follows': int((cls == f'hand starts within {FOLLOW:g} s').sum()),
        'early_emg_without_movement': int((cls == 'EMG without movement').sum()),
        'early_neither': int((cls == 'neither').sum()),
        'long_peak_before_label': int((lng['peak_time'] < lng['rt']).sum()),
        'other_peak_before_label': int((trials.loc[~trials['long'], 'peak_time']
                                        < trials.loc[~trials['long'], 'rt']).sum()),
        'n_other': int((~trials['long']).sum()),
        'kin_minus_label_ms_long_median': 1000 * lng['kin_minus_label'].median(),
        'kin_minus_label_ms_other_median': 1000 * trials.loc[~trials['long'],
                                                             'kin_minus_label'].median(),
        'emg_minus_label_ms_long_median': 1000 * lng['emg_minus_label'].median(),
        'emg_minus_label_ms_other_median': 1000 * trials.loc[~trials['long'],
                                                             'emg_minus_label'].median(),
        'kin_onset_before_label_by_300ms_long': int((lng['kin_minus_label'] < -0.3).sum()),
    }
    pd.Series(summary).to_csv(out_dir / 'summary.csv', header=['value'])
    early.assign(category=cls).to_csv(out_dir / 'early_trigger_trials.csv', index=False)
    per_pid = (lng.assign(early=lng['early'].astype(int))
                  .groupby('pid')
                  .agg(n=('rt', 'size'), rt_median=('rt', 'median'), early=('early', 'sum'),
                       peak_before_label=('peak_time', lambda s: int((s < lng.loc[s.index, 'rt'])
                                                                    .sum())),
                       kin_minus_label_ms=('kin_minus_label', lambda s: 1000 * s.median()),
                       emg_minus_label_ms=('emg_minus_label', lambda s: 1000 * s.median())))
    per_pid.to_csv(out_dir / 'per_participant.csv')
    with pd.option_context('display.width', 200, 'display.float_format', '{:.3f}'.format):
        print(pd.Series(summary).to_string())
        print(per_pid.to_string())
        print(early.assign(category=cls)[['pid', 'run', 'rt', 'first_trigger', 'kin_onset',
                                          'emg_onset', 'peak_time', 'speed_at_trigger',
                                          'speed_thr',
                                          'emg_z_at_trigger', 'category']].to_string(index=False))


def _hand_speed(kin):
    sos = scipy.signal.butter(4, F_KIN, btype='lowpass', fs=kin['fs'], output='sos')
    smooth = dict(kin, sig=scipy.signal.sosfiltfilt(sos, kin['sig'], axis=0))
    speeds = hand_speed(smooth)
    return np.max([speeds[s] for s in HAND_SENSORS], axis=0)


def _plot_raster(trials, epochs, out_dir):
    lng = trials[trials['long']].reset_index(drop=True)
    order = np.lexsort((lng['rt'].to_numpy(), lng['pid'].to_numpy()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.075 * len(order) + 1.6), sharey=True,
                             facecolor=SURFACE)
    t = epochs[0]['t']
    for ax, key, title, vmax in ((axes[0], 'speed',
                                  'Hand speed (fraction of peak, LED to label + 1 s)', 0.3),
                                 (axes[1], 'emg_z', 'EMG, max over 5 channels (baseline z)',
                                  20.0)):
        img = np.stack([epochs[i][key] for i in order])
        im  = ax.imshow(img, aspect='auto', cmap='Greys', vmin=0, vmax=vmax,
                        extent=(t[0], t[-1] + 1 / FS_EP, len(order), 0), interpolation='nearest')
        for y, i in enumerate(order):
            r = lng.loc[i]
            ax.plot([r['rt']] * 2, [y, y + 1], color=C_HS, lw=1.6)
            if np.isfinite(r['first_trigger']):
                ax.plot(r['first_trigger'], y + 0.5, 'o', color=C_TRIG, ms=2.6)
            if np.isfinite(r['kin_onset']):
                ax.plot(r['kin_onset'], y + 0.5, '|', color=C_KIN, ms=4, mew=1.2)
        for y in np.flatnonzero(np.diff(lng.loc[order, 'pid'].to_numpy())) + 1:
            ax.axhline(y, color=C_TRIG, lw=0.4, alpha=0.5)
        ax.axvline(0, color=INK_2, lw=0.8, ls=':')
        ax.set_xlim(EPOCH[0], RASTER_END)
        ax.set_title(title, color=INK, fontsize=9, loc='left')
        ax.set_xlabel('Time from LED on (s)', color=INK_2)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    pids = lng.loc[order, 'pid'].to_numpy()
    ticks = [np.flatnonzero(pids == p).mean() + 0.5 for p in np.unique(pids)]
    axes[0].set_yticks(ticks, [f'P{p}' for p in np.unique(pids)], fontsize=7)
    fig.text(0.5, -0.01, 'Rows: trials with RT > 1.5 s on dev series, sorted by participant and '
             'RT. Blue bar: HandStart label; red dot: first EMG-detector trigger after LED '
             '(1 FP/min threshold); green tick: hand-speed onset (> 5% of peak and baseline '
             '+ 5 SD).',
             ha='center', color=INK_2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / 'raster.png', dpi=160, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


def _plot_examples(trials, epochs, out_dir):
    lng = trials[trials['long']].reset_index(drop=True)
    pick = lng.index[lng['early']].tolist()[:: max(1, int(lng['early'].sum()) // 8)][:8]
    if not pick:
        return
    fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 4.6), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    for c, i in enumerate(pick):
        r, ep = lng.loc[i], epochs[i]
        axes[0, c].plot(ep['t'], ep['speed'], color=INK, lw=1)
        axes[0, c].set_xlim(EPOCH[0], RASTER_END)
        axes[1, c].plot(ep['t'], ep['emg'], lw=0.8)
        for ax in axes[:, c]:
            ax.set_facecolor(SURFACE)
            ax.axvline(0, color=INK_2, lw=0.8, ls=':')
            ax.axvline(r['rt'], color=C_HS, lw=1.2)
            if np.isfinite(r['first_trigger']):
                ax.axvline(r['first_trigger'], color=C_TRIG, lw=1.2)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=INK_2, labelsize=7)
        axes[0, c].set_title(f'P{r["pid"]} S{r["run"]}, RT {r["rt"]:.2f} s', fontsize=8,
                             color=INK, loc='left')
        axes[1, c].set_xlabel('Time from LED (s)', color=INK_2, fontsize=8)
    axes[0, 0].set_ylabel('Hand speed / peak\n(LED to label + 1 s)', color=INK_2, fontsize=8)
    axes[1, 0].set_ylabel('log EMG envelope\nminus baseline', color=INK_2, fontsize=8)
    fig.text(0.5, -0.02, 'Blue: HandStart label; red: first EMG-detector trigger; dotted: LED on. '
             'Lower row: 5 EMG channels.', ha='center', color=INK_2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / 'examples.png', dpi=160, bbox_inches='tight', facecolor=SURFACE)
    plt.close(fig)


if __name__ == '__main__':
    main()
