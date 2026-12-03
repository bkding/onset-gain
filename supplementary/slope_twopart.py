import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reach_or_cue.config import MAX_CENSORED, SEARCH, WINDOWS
from reach_or_cue.online import (first_triggers, logit_slope, ols_slope, sign_flip_p,
                                 simulate_failure, tobit, two_part)

# Bootstrap and random seed.
N_BOOT = 300
SEED   = 0

# Simulation.
SIM_REPS  = 20
SIM_KINDS = ('cue-locked', 'movement-locked', 'random')
SETTINGS  = ('constant', 'rising')

# Failure model from the measured detector: RT bins as in by_rt_bin.csv.
FAIL_EDGES    = (0.0, 0.3, 0.45, 0.6, 0.8, 1.2, 1.6, 10.0) # s
FAIL_FEATURES = 'EMG'
LAG_MAX_RT    = 1.6                                        # s, late lags only below this RT

# Estimates per trial set: key, label.
ESTIMATES = (('p2_beta', 'two-part, triggered OLS'), ('p1_beta', 'two-part, logistic'),
             ('tobit_beta', 'tobit'), ('hit_ols_beta', 'window B hits, OLS'),
             ('hit_logit_beta', 'window B hit, logistic'))


def main():
    parser = argparse.ArgumentParser(description='Cue-anchored two-part slope model on cached '
                                                 'first triggers, with tobit and hit-window '
                                                 'estimates and a simulation check.')
    parser.add_argument('online_dir', help='folder holding slope_trials_P#.csv, lifts_P#.csv '
                                           'and scores_P#.npz')
    parser.add_argument('--participants', default='1,2,3,4,5,6,7,8,9,10,11,12')
    parser.add_argument('--out', default='slope_twopart_out')
    parser.add_argument('--stage', choices=('compute', 'summarize'), default='compute')
    parser.add_argument('--search', type=float, default=SEARCH, help='s, search after the cue')
    parser.add_argument('--failure-dir', help='online folder the failure model is measured on '
                                              '(default: online_dir)')
    parser.add_argument('--rt-map', choices=('none', 'quantile'), default='none',
                        help='quantile: map RTs onto the failure-source RTs by within-subject rank')
    args = parser.parse_args()

    online  = Path(args.online_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pids = [int(p) for p in args.participants.split(',')]
    if args.stage == 'compute':
        fail = failure_model(Path(args.failure_dir or online), out_dir)
        for pid in pids:
            compute_participant(online, pid, out_dir, args.search, fail, args.rt_map)
    else:
        summarize(pids, out_dir)


def failure_model(src, out_dir):
    tr = pd.concat([pd.read_csv(f) for f in sorted(src.glob('slope_trials_P*.csv'))],
                   ignore_index=True)
    tr = tr[(tr['features'] == FAIL_FEATURES) & ~tr['pre_cue']].copy()
    tr['late'] = ~tr['censored'] & (tr['y'] > tr['rt'] + WINDOWS['B'][1])
    k  = np.clip(np.searchsorted(FAIL_EDGES, tr['rt'], side='left') - 1, 0, len(FAIL_EDGES) - 2)
    rows = []
    for b in range(len(FAIL_EDGES) - 1):
        g = tr[k == b]
        rows.append({'lo': FAIL_EDGES[b], 'hi': FAIL_EDGES[b + 1], 'n': len(g),
                     'p_fail': 1 - g['hit_B'].mean(), 'censored': g['censored'].mean(),
                     'late': g['late'].mean()})
    fm = pd.DataFrame(rows)

    # Miss share of failures; the last bin is censored by the search window, so pooled.
    low     = fm['hi'] <= LAG_MAX_RT
    pooled  = (fm.loc[low, 'censored'] * fm.loc[low, 'n']).sum() / (
              ((fm.loc[low, 'censored'] + fm.loc[low, 'late']) * fm.loc[low, 'n']).sum())
    fm['p_miss'] = np.where(low, fm['censored'] / (fm['censored'] + fm['late']), pooled)
    fm['p_fail_constant'] = (fm['p_fail'] * fm['n']).sum() / fm['n'].sum()
    fm['p_miss_constant'] = pooled
    fm.to_csv(out_dir / 'failure_model.csv', index=False)
    lag = tr[tr['late'] & (tr['rt'] <= LAG_MAX_RT)]
    lags = (lag['y'] - lag['rt'] - WINDOWS['B'][1]).to_numpy()
    pd.DataFrame({'lag': lags}).to_csv(out_dir / 'failure_late_lags.csv', index=False)
    return {'rising':   {'edges': np.array(FAIL_EDGES), 'p_fail': fm['p_fail'].to_numpy(),
                         'p_miss': fm['p_miss'].to_numpy(), 'lags': lags},
            'constant': {'edges': np.array(FAIL_EDGES),
                         'p_fail': fm['p_fail_constant'].to_numpy(),
                         'p_miss': fm['p_miss_constant'].to_numpy(), 'lags': lags},
            'rt_source': tr['rt'].to_numpy()}


def compute_participant(online, pid, out_dir, search, fail, rt_map):
    if (out_dir / f'simulation_P{pid}.csv').exists():
        print(f'P{pid}: cached')
        return
    rng = np.random.default_rng(SEED + pid)
    tr  = pd.read_csv(online / f'slope_trials_P{pid}.csv')

    # Real detectors with trial bootstrap.
    rows = []
    for fset, g in tr.groupby('features', sort=False):
        pre_pct = 100 * g['pre_cue'].mean()
        g       = g[~g['pre_cue']].reset_index(drop=True)
        est     = _estimates(g, search)
        boot    = pd.DataFrame([_estimates(g.iloc[rng.integers(0, len(g), len(g))], search)
                                for _ in range(N_BOOT)])
        row = {'pid': pid, 'features': fset, 'n': len(g), 'n_trig': est.pop('n_trig'),
               'censored_pct': 100 * g['censored'].mean(), 'pre_cue_pct': pre_pct,
               'rt_iqr': g['rt'].quantile(0.75) - g['rt'].quantile(0.25)}
        for key, _ in ESTIMATES:
            row[key] = est[key]
            row[f'{key}_lo'] = np.nanpercentile(boot[key], 2.5) if boot[key].notna().any() \
                               else np.nan
            row[f'{key}_hi'] = np.nanpercentile(boot[key], 97.5) if boot[key].notna().any() \
                               else np.nan
            row[f'{key}_boot_nan'] = int(boot[key].isna().sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / f'twopart_P{pid}.csv', index=False)

    # Simulated streams on the real event times.
    scores = np.load(online / f'scores_P{pid}.npz')
    lifts  = pd.read_csv(online / f'lifts_P{pid}.csv')
    runs   = sorted(int(k.split('|')[1]) for k in scores.files if k.startswith('t|'))
    if rt_map == 'quantile':
        ok = lifts['hand_start'].notna()
        q  = lifts.loc[ok, 'rt'].rank(pct=True) - 0.5 / ok.sum()
        lifts.loc[ok, 'rt_fail'] = np.quantile(fail['rt_source'], q.clip(0, 1))
    sim_rows = []
    for setting in SETTINGS:
        for rep in range(SIM_REPS):
            trials = {kind: [] for kind in SIM_KINDS}
            for run in runs:
                t   = scores[f't|{run}']
                ev  = lifts[lifts['run'] == run]
                mov = simulate_failure(rng, 'movement-locked', ev, t, fail[setting])
                streams = {'movement-locked': mov,
                           'cue-locked': simulate_failure(rng, 'cue-locked', ev, t, fail[setting]),
                           'random': simulate_failure(rng, 'random', ev, t, fail[setting],
                                                      rate=len(mov) / ((t[-1] - t[0]) / 60))}
                for kind, trig in streams.items():
                    trials[kind] += first_triggers(pid, run, kind, trig, ev, search)
            for kind in SIM_KINDS:
                g   = pd.DataFrame(trials[kind])
                g   = g[~g['pre_cue']]
                est = _estimates(g, search)
                sim_rows.append({'pid': pid, 'kind': kind, 'setting': setting, 'rep': rep,
                                 'censored_pct': 100 * g['censored'].mean(),
                                 'hit_pct': 100 * g['hit_B'].mean(),
                                 **{key: est[key] for key, _ in ESTIMATES}})
    pd.DataFrame(sim_rows).to_csv(out_dir / f'simulation_P{pid}.csv', index=False)
    print(f'P{pid}: done', flush=True)


def summarize(pids, out_dir):
    tp  = pd.concat([pd.read_csv(out_dir / f'twopart_P{p}.csv') for p in pids], ignore_index=True)
    sim = pd.concat([pd.read_csv(out_dir / f'simulation_P{p}.csv') for p in pids],
                    ignore_index=True)

    # Slopes reported only at or below the censoring limit, as before.
    tp['reported'] = tp['censored_pct'] <= MAX_CENSORED
    for key, _ in ESTIMATES:
        tp[f'{key}_used'] = tp[key].where(tp['reported'])
    tp.to_csv(out_dir / 'twopart.csv', index=False)

    # Sign-flip tests across subjects.
    tests = []
    for fset, g in tp.groupby('features', sort=False):
        for key, null, role in (('p2_beta', 0.0, 'main'), ('p2_beta', 1.0, 'main'),
                                ('p1_beta', 0.0, 'main'), ('tobit_beta', 0.0, 'sensitivity'),
                                ('tobit_beta', 1.0, 'sensitivity'),
                                ('hit_ols_beta', 0.0, 'descriptive'),
                                ('hit_ols_beta', 1.0, 'descriptive')):
            d = g[f'{key}_used'].to_numpy() - null
            d = d[~np.isnan(d)]
            tests.append({'features': fset, 'estimate': key, 'role': role, 'null': null,
                          'mean': d.mean() + null if len(d) else np.nan,
                          'median': np.median(d) + null if len(d) else np.nan,
                          'n_above': int((d > 0).sum()), 'n': len(d),
                          'p_two_sided': sign_flip_p(d)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out_dir / 'tests.csv', index=False)

    # Simulation: subject means over reps, then group spread.
    keys    = [k for k, _ in ESTIMATES] + ['censored_pct', 'hit_pct']
    sim_sub = sim.groupby(['pid', 'kind', 'setting'])[keys].mean().reset_index()
    sim_sub.to_csv(out_dir / 'simulation.csv', index=False)
    sim_grp = sim_sub.groupby(['kind', 'setting'])[keys].agg(['mean', 'min', 'max'])
    sim_grp.to_csv(out_dir / 'simulation_group.csv')
    with pd.option_context('display.width', 250, 'display.max_columns', 40,
                           'display.float_format', '{:.3f}'.format):
        print(tp[['pid', 'features', 'n', 'n_trig', 'censored_pct', 'rt_iqr', 'reported', 'p2_beta',
                  'p2_beta_lo', 'p2_beta_hi', 'p1_beta', 'tobit_beta', 'hit_ols_beta']].to_string())
        print(tests.to_string())
        print(sim_grp[[(k, 'mean') for k in keys]].to_string())
    _plot(tp, sim_sub, out_dir)


def _estimates(g, search):
    x, y, c = g['rt'].to_numpy(), g['y'].to_numpy(), g['censored'].to_numpy().astype(bool)
    out = two_part(x, y, c)
    out['tobit_beta'] = tobit(x, y, c, search)[1]
    hit = g['hit_B'].to_numpy().astype(bool)
    out['hit_ols_beta']   = ols_slope(x[hit], g['hit_time_rel'].to_numpy()[hit])
    out['hit_logit_beta'] = logit_slope(x, hit.astype(float))[1]
    return out


def _plot(tp, sim_sub, out_dir):
    fsets = list(dict.fromkeys(tp['features']))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # Two-part slope per subject.
    ax = axes[0]
    for k, fset in enumerate(fsets):
        g = tp[(tp['features'] == fset) & tp['reported']].sort_values('pid')
        ax.errorbar(g['pid'].rank(method='dense') - 1 + (k - (len(fsets) - 1) / 2) * 0.2,
                    g['p2_beta'],
                    yerr=[(g['p2_beta'] - g['p2_beta_lo']).clip(lower=0),
                          (g['p2_beta_hi'] - g['p2_beta']).clip(lower=0)],
                    fmt='o', ms=4, lw=1, color=f'C{k}', label=fset)
    pids = sorted(tp['pid'].unique())
    ax.set_xticks(range(len(pids)), [f'P{p}' for p in pids], fontsize=7)
    ax.axhline(0, color='C3', lw=1, ls='--')
    ax.axhline(1, color='0.4', lw=1, ls='--')
    ax.set_ylim(-1.0, 2.0)
    ax.set_ylabel('Slope of first trigger on RT (triggered trials)')
    ax.set_title('Two-part model, part 2 (0 = follows cue, 1 = follows hand)', fontsize=9)
    ax.legend(fontsize=7)

    # Estimator check on simulated streams.
    for ax, setting in zip(axes[1:], ('constant', 'rising')):
        g = sim_sub[sim_sub['setting'] == setting]
        for j, (kind, color) in enumerate((('cue-locked', 'C3'), ('movement-locked', '0.2'),
                                           ('random', '0.6'))):
            h = g[g['kind'] == kind]
            for m, (key, marker) in enumerate((('p2_beta', 'o'), ('tobit_beta', 's'),
                                               ('hit_ols_beta', 'x'))):
                ax.scatter(np.full(len(h), 3 * j + m) + np.linspace(-0.25, 0.25, len(h)), h[key],
                           color=color, marker=marker, s=14)
        ax.set_xticks(range(9), [f'{k[:3]}\n{e}' for k in ('cue', 'mov', 'rnd')
                                 for e in ('2-part', 'tobit', 'hits')], fontsize=7)
        ax.axhline(0, color='C3', lw=1, ls='--')
        ax.axhline(1, color='0.4', lw=1, ls='--')
        ax.set_ylim(-1.0, 2.5)
        ax.set_title(f'Simulated streams, failure rate {setting} with RT (dots: subjects)',
                     fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / 'slope_twopart.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
