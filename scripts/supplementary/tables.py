import argparse
import shutil
from pathlib import Path

import pandas as pd

# Supplementary tables: name -> (what it shows, step, file in the step's folder).
TABLES = {
    'way_window_auc_matched':     ('WAY window AUC, matched rest, with the cue-only reference',
                                   'main.way.window_auc', 'paired_tests.csv'),
    'way_window_auc_all_rest':    ('WAY window AUC, all inter-trial rest',
                                   'supplementary.way.window_auc_all', 'paired_tests.csv'),
    'thapa_window_auc':           ('Thapa window AUC, three rest definitions',
                                   'main.thapa.window_auc', 'paired_tests.csv'),
    'thapa_window_auc_nomanual':  ('Thapa window AUC without manually corrected onsets',
                                   'main.thapa.window_auc_nomanual', 'paired_tests.csv'),
    'thapa_window_auc_ica':       ('Thapa window AUC after ICA',
                                   'main.thapa.window_auc_ica', 'paired_tests.csv'),
    'thapa_window_auc_eogreg':    ('Thapa window AUC after EOG regression',
                                   'main.thapa.window_auc_eogreg', 'paired_tests.csv'),
    'thapa_window_auc_kinematic': ('Thapa window AUC with kinematic onsets',
                                   'main.thapa.window_auc_audit', 'paired_tests.csv'),
    'timing_model_way':           ('Timing model and window-level increments, WAY',
                                   'main.way.timing_model', 'tests_auc.csv'),
    'timing_model_thapa':         ('Timing model and window-level increments, Thapa',
                                   'main.thapa.timing_model', 'tests_auc.csv'),
    'timing_model_kueper':        ('Timing model and window-level increments, Kueper',
                                   'main.kueper.timing_model', 'tests_auc.csv'),
    'timing_model_thapa_knots3':  ('Thapa timing model with 3 knots',
                                   'main.thapa.timing_model', 'knots3/tests_auc.csv'),
    'timing_model_thapa_knots8':  ('Thapa timing model with 8 knots',
                                   'main.thapa.timing_model', 'knots8/tests_auc.csv'),
    'timing_model_thapa_rests':   ('Thapa time since the start tone under three rests',
                                   'main.thapa.timing_model', 'thapa_rests_subject_auc.csv'),
    'way_window_g':               ('WAY detection under the hit window of Gao et al.',
                                   'supplementary.way.window_g', 'tests.csv'),
    'timer_dilution':             ('Cue timer thinned to one false alarm per minute',
                                   'supplementary.summary.timer_dilution', 'timer_dilution.csv'),
    'way_p7_timing_detector':     ('Why the timing detector fails for WAY P7',
                                   'supplementary.way.timing_detector_failure', 'p7_summary.csv'),
    'thapa_nominal_vs_actual':    ('Thapa detection at nominal and actual false-alarm rates',
                                   'supplementary.thapa.nominal_vs_actual_rate', 'group.csv'),
    'way_long_rt':                ('WAY dataset hand start on long reaction times',
                                   'prepare.way.long_rt', 'summary.csv'),
    'way_onsets':                 ('WAY kinematic onsets: per participant',
                                   'prepare.way.onsets', 'per_participant.csv'),
    'way_onset_method':           ('WAY extrapolated onsets against the kinematic onsets',
                                   'supplementary.way.onset_method', 'per_participant.csv'),
    'thapa_onsets':               ('Thapa dataset onsets against accelerometer onsets',
                                   'prepare.thapa.onsets', 'audit_per_subject.csv'),
    'thapa_detection_kinematic':  ('Thapa pseudo-online detection with kinematic onsets',
                                   'main.thapa.pseudo_online_audit', 'tests.csv'),
    'kueper_s100':                ('Kueper with motion-capture onsets',
                                   'supplementary.kueper.window_auc_s100', 'tests.csv'),
    'kueper_inventory':           ('Kueper recordings', 'prepare.kueper.inventory',
                                   'inventory.csv'),
    'thapa_tone_latency':         ('Thapa start tone to onset', 'main.thapa.tone_latency',
                                   'per_subject.csv'),
    'measured_amplitude':         ('Measured onset potential against the injected template',
                                   'main.summary.measured_amplitude',
                                   'kernel_reference_group.csv'),
    'way_riemann':                ('WAY Riemannian decoder', 'supplementary.way.riemann',
                                   'paired_tests.csv'),
    'decoder_auc':                ('xDAWN and EEGNet first-stage AUC against the linear EEG',
                                   'supplementary.summary.decoders', 'stage1_auc_group.csv'),
    'decoder_u0_vs_linear':       ('Decoders minus linear EEG at onset',
                                   'supplementary.summary.decoders', 'u0_vs_linear.csv'),
    'decoder_cutoff':             ('Decoder high-pass chosen by the prespecified rule',
                                   'main.summary.decoder_cutoff', 'decoder_lowcut_choice.csv'),
    'way_channel_ablation':       ('WAY channel groups of equal size',
                                   'supplementary.way.channel_ablation', 'tests.csv'),
    'eeg_units':                  ('EEG amplitude scale per dataset',
                                   'supplementary.way.eeg_units', 'subject_central_sd.csv'),
    'way_deconvolution':          ('WAY deconvolution after ICA', 'main.way.deconvolution',
                                   'tests_split.csv'),
    'thapa_deconvolution':        ('Thapa deconvolution before ICA', 'main.thapa.deconvolution',
                                   'tests_split.csv'),
    'thapa_deconvolution_ica':    ('Thapa deconvolution after ICA',
                                   'main.thapa.deconvolution_ica', 'tests_split.csv'),
    'kernel_amplitude':           ('Onset and cue kernel amplitudes before and after ICA',
                                   'main.summary.kernel_amplitude', 'kernel_amplitude.csv'),
    'way_slope_tobit':            ('WAY censored slope against hit-only slopes',
                                   'supplementary.way.tobit_check', 'slopes.csv'),
    'way_slope_twopart':          ('WAY cue-anchored two-part slope',
                                   'supplementary.way.slope_twopart', 'tests.csv'),
    'thapa_slope_twopart':        ('Thapa cue-anchored two-part slope',
                                   'supplementary.thapa.slope_twopart', 'tests.csv'),
    'slope_identifiability':      ('Slope identifiability, random streams',
                                   'supplementary.summary.slope_identifiability', 'tests.csv'),
    'slope_identifiability_move': ('Slope identifiability, movement-locked streams',
                                   'supplementary.summary.slope_identifiability_movement',
                                   'tests.csv'),
}


def main():
    parser = argparse.ArgumentParser(description='Supplementary tables copied from the output '
                                                 'folders listed by reproduce.sh, with an index.')
    parser.add_argument('steps', help='steps_<clip>.txt written by reproduce.sh')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = dict(line.split() for line in Path(args.steps).read_text().splitlines()
                 if line.strip())
    rows = []
    for name, (what, step, file) in TABLES.items():
        src = Path(steps[step]) / file if step in steps else None
        found = src is not None and src.exists()
        if found:
            shutil.copyfile(src, out / f'{name}.csv')
        rows.append({'table': name, 'shows': what, 'step': step,
                     'source': src.as_posix() if src else '', 'found': found})
    index = pd.DataFrame(rows)
    index.to_csv(out / 'index.csv', index=False)
    missing = index[~index['found']]
    print(f'{len(index) - len(missing)} of {len(index)} tables copied')
    if len(missing):
        print(missing[['table', 'step', 'source']].to_string(index=False))


if __name__ == '__main__':
    main()
