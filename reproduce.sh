#!/usr/bin/env bash
# Development-set analyses, from the raw archives to the paper tables and figures; with
# --holdout, the same pipeline scored on held-out runs (the test runs at unblinding).
#
# Usage: bash reproduce.sh [options] [step ...]
#   --raw DIR       original archives: DIR/WAY-EEG-GAL/P#.zip, DIR/Thapa/*.zip (default ../raw)
#   --data DIR      extracted data with way/P#/, thapa/, kueper/EEG_dataset/ (default ../data)
#   --out DIR       output root, one folder per dataset and analysis (default ../results/reproduce)
#   --clip off|on   clip first-stage scores to the second-stage training range (default on)
#   --holdout H     'test', or a folder of <dataset>.csv (participant,run) naming dev runs to hold
#                   out; runs only the steps of the prespecified estimates, into <out>/held_<name
#                   of H>, and reads the other steps' outputs from <out>
#   --reuse FILE    lines '<step> <folder>': existing outputs used in place of running the step;
#                   with --holdout, only steps outside the held-out pipeline
#   --dry-run       print the commands without running them
#   --list          print the steps in order
# step: a step name or a pattern such as 'main.*' or '*.eegnet'; none = every step.
# A finished step that passes its file check leaves <out>/.done/<step>[.<clip>] and is skipped
# next time. BLAS threads are fixed per step. Test runs are read only with --holdout test.
set -uo pipefail

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
REPO=${REPO:-$(dirname "$SELF")}
cd "$REPO"
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo .venv/Scripts/python)}

RAW=../raw
DATA=../data
OUT=../results/reproduce
CLIP=on
HOLDOUT=''
REUSE=''
DRY=''
LIST=''
PICK=()
while [ $# -gt 0 ]; do
  case $1 in
    --raw)     RAW=$2; shift ;;
    --data)    DATA=$2; shift ;;
    --out)     OUT=$2; shift ;;
    --clip)    CLIP=$2; shift ;;
    --holdout) HOLDOUT=$2; shift ;;
    --reuse)   REUSE=$2; shift ;;
    --dry-run) DRY=1 ;;
    --list)    LIST=1 ;;
    -*)        echo "unknown option $1" >&2; exit 2 ;;
    *)         PICK+=("$1") ;;
  esac
  shift
done
case $CLIP in
  off) CLIPFLAG='' ;;
  on)  CLIPFLAG='--score-clip' ;;
  *)   echo 'clip: off|on' >&2; exit 2 ;;
esac

# Output of a --holdout run: its own folder under the development output.
DEV=$OUT
[ -n "$HOLDOUT" ] && OUT=$DEV/held_$(basename "$HOLDOUT")

WAY=$DATA/way
THAPA=$DATA/thapa
KUEPER=$DATA/kueper/EEG_dataset

# Second stage of the information gain: strict nesting, C = 1.
S2='--stage2-c 1 --main-mode strict'

# EEGNet high-pass per dataset, Hz.
declare -A LOW=([way]=0.1 [thapa]=0.1 [kueper]=0.05)

# Decoder lead slots: the two used to choose the high-pass, then the rest at the chosen one.
DECODER_KEYS='-0.50,+0.00'
DECODER_REST='-1.00,-0.20,-0.10,+0.15,+0.50'

# Thapa participant whose fit cannot run without manually corrected onsets (22 trials left).
NOMANUAL_SKIP=13

# Steps in order. 'clip': run once per --clip setting; 'held': part of the --holdout pipeline;
# 'test': only with --holdout test.
STEPS='
prepare.way.extract
prepare.way.window_auc_dataset
prepare.way.pseudo_online_dataset
prepare.way.long_rt
prepare.way.onsets
prepare.way.onsets_test                      test
prepare.thapa.events
prepare.thapa.datatable
prepare.thapa.split
prepare.thapa.onsets
prepare.thapa.onsets_test                    test
prepare.kueper.inventory
prepare.kueper.split
prepare.way.ica                              held
prepare.thapa.ica                            held
prepare.thapa.eogreg
prepare.kueper.ica                           held
main.way.window_auc
main.way.window_auc_ica
main.kueper.window_auc
main.thapa.tone_latency
main.thapa.window_auc
main.thapa.window_auc_nomanual
main.thapa.window_auc_audit
main.thapa.window_auc_ica
main.thapa.window_auc_eogreg
main.way.timing_model
main.way.timing_model_ica
main.thapa.timing_model
main.thapa.timing_model_ica
main.thapa.timing_model_audit
main.kueper.timing_model
main.kueper.timing_model_ica
main.way.information_gain_fit                held
main.way.information_gain_time               held
main.way.information_gain                    clip held
main.thapa.information_gain_fit              held
main.thapa.information_gain                  clip held
main.thapa.information_gain_audit_fit        held
main.thapa.information_gain_audit            clip held
main.thapa.information_gain_common_fit       held
main.thapa.information_gain_common           clip held
main.kueper.information_gain_fit             held
main.kueper.information_gain                 clip held
main.thapa.injection_fit
main.thapa.injection                         clip
main.kueper.injection_fit
main.kueper.injection                        clip
main.summary.gain_split                      clip held
main.thapa.trial_overlap                     held
main.thapa.gain_split_onsets                 clip held
main.way.conditional_gain                    held
main.thapa.conditional_gain                  held
main.kueper.conditional_gain                 held
main.summary.gain_split_conditional          clip held
main.way.eegnet_fit                          held
main.way.eegnet                              clip held
main.thapa.eegnet_fit                        held
main.thapa.eegnet                            clip held
main.kueper.eegnet_fit                       held
main.kueper.eegnet                           clip held
main.summary.gain_split_eegnet               clip held
main.way.detection_curves                    clip held
main.thapa.detection_curves                  clip held
main.kueper.detection_curves                 clip held
main.way.detection_curves_timing
main.thapa.detection_curves_timing
main.kueper.detection_curves_timing
main.way.pseudo_online_ica
main.thapa.pseudo_online
main.thapa.pseudo_online_audit
main.thapa.pseudo_online_ica
main.thapa.pseudo_online_eogreg
main.way.deconvolution
main.thapa.deconvolution
main.thapa.deconvolution_ica
main.summary.kernel_amplitude
main.summary.measured_amplitude
supplementary.way.decoders_xdawn
supplementary.way.decoders_eegnet
supplementary.thapa.decoders_xdawn
supplementary.thapa.decoders_eegnet
supplementary.kueper.decoders_xdawn
supplementary.kueper.decoders_eegnet
main.summary.decoder_cutoff
supplementary.summary.decoders_rest
supplementary.way.window_auc_all
supplementary.way.pseudo_online
supplementary.way.labels_strict
supplementary.way.window_auc_strict
supplementary.way.pseudo_online_strict
supplementary.way.onset_method
supplementary.way.labels_bk
supplementary.way.window_auc_bk
supplementary.way.pseudo_online_bk
supplementary.way.deconvolution_noica
supplementary.way.window_g
supplementary.way.gao_timer
supplementary.way.riemann
supplementary.way.channel_ablation
supplementary.way.eeg_units
supplementary.way.tobit_check
supplementary.way.slope_twopart
supplementary.way.slope_twopart_bk
supplementary.thapa.slope_twopart
supplementary.thapa.slope_twopart_audit
supplementary.kueper.window_auc_s100
supplementary.way.timing_detector_failure
supplementary.thapa.nominal_vs_actual_rate
supplementary.summary.timer_dilution
supplementary.summary.slope_identifiability
supplementary.summary.slope_identifiability_movement
supplementary.summary.decoders
main.summary.tables                          clip held
main.summary.figures                         clip held
supplementary.summary.supplement             clip
'


main() {
  exec 3>&1
  [ -z "$LIST" ] && held_check
  [ -z "$DRY$LIST" ] && manifest
  local s flags
  while read -r s flags; do
    [ -z "$s" ] && continue
    in_run "$s" "$flags" || continue
    if [ -n "$LIST" ]; then echo "$s${flags:+ ($flags)}"; continue; fi
    run_step "$s"
  done <<< "$STEPS"
}


# Prepare: extraction, onsets and splits.
step_prepare_way_extract() {
  py 2 "$D/run_log.txt" scripts/prepare/way/extract.py "$RAW/WAY-EEG-GAL" "$WAY"
}

step_prepare_way_window_auc_dataset() { way_window --labels dataset; }

step_prepare_way_pseudo_online_dataset() {
  way_online prepare.way.window_auc_dataset --labels dataset
}

step_prepare_way_long_rt() {
  py 2 "$D/run_log.txt" scripts/prepare/way/long_rt.py "$WAY" \
    "$(out_dir prepare.way.pseudo_online_dataset)" --out "$D" || return 1
  need_one trials.csv
}

step_prepare_way_onsets() {
  py 2 "$D/run_log.txt" scripts/prepare/way/onsets.py "$WAY" "$RAW/WAY-EEG-GAL" \
    "$(out_dir prepare.way.long_rt)/trials.csv" --out "$D" || return 1
  need_one onsets_audit.csv
}

step_prepare_way_onsets_test() {
  py 2 "$D/run_log.txt" scripts/prepare/way/onsets.py "$WAY" "$RAW/WAY-EEG-GAL" \
    "$(out_dir prepare.way.long_rt)/trials.csv" --out "$D" --holdout test || return 1
  need_one onsets_audit_test.csv
}

step_prepare_thapa_events() {
  py 2 "$D/run_log.txt" scripts/prepare/thapa/events.py "$RAW/Thapa/Freewill_EEG_Reaching_Grasping.zip" \
    --out "$D" || return 1
  need_one runs.csv
}

step_prepare_thapa_datatable() {
  py 2 "$D/run_log.txt" scripts/prepare/thapa/datatable.py \
    "$RAW/Thapa/Freewill_EEG_Reaching_Grasping.zip" --out "$D" || return 1
  need_one datatable.csv
}

step_prepare_thapa_split() {
  py 2 "$D/run_log.txt" scripts/prepare/thapa/split.py "$(out_dir prepare.thapa.datatable)/datatable.csv" \
    "$(out_dir prepare.thapa.events)/runs.csv" --out "$D" || return 1
  need_one split.csv
}

step_prepare_thapa_onsets() {
  local a="$THAPA $(out_dir prepare.thapa.datatable)/datatable.csv"
  a="$a $(out_dir prepare.thapa.split)/split.csv --out $D"
  each 6 thapa _thapa_onsets_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/prepare/thapa/onsets.py $a --stage summarize || return 1
  need events_sub%02d.csv thapa
}

step_prepare_thapa_onsets_test() {
  # Dev events next to the test events: one folder for both.
  [ -z "$DRY" ] && cp "$(out_dir prepare.thapa.onsets)"/events_sub*.csv "$D/"
  local a="$THAPA $(out_dir prepare.thapa.datatable)/datatable.csv"
  a="$a $(out_dir prepare.thapa.split)/split.csv --out $D --holdout test"
  each 6 thapa _thapa_onsets_one "$a" || return 1
  need events_test_sub%02d.csv thapa
}

_thapa_onsets_one() {
  py 2 "$D/logs/detect_$1.txt" scripts/prepare/thapa/onsets.py $2 --subjects "$1"
}

step_prepare_kueper_inventory() {
  py 2 "$D/run_log.txt" scripts/prepare/kueper/inventory.py "$KUEPER" --out "$D" || return 1
  need_one inventory.csv
}

step_prepare_kueper_split() {
  py 2 "$D/run_log.txt" scripts/prepare/kueper/split.py "$KUEPER" --out "$D" || return 1
  need_one split.csv
}

step_prepare_way_ica()     { ocular way ica; }
step_prepare_thapa_ica()   { ocular thapa ica; }
step_prepare_thapa_eogreg() { ocular thapa regress; }
step_prepare_kueper_ica()  { ocular kueper ica; }

ocular() {
  local ds=$1 a
  a="$(ds_args "$ds") --method $2 --out $D $(holdout_arg "$ds")"
  each 4 "$ds" _ocular_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/prepare/ocular_cleaning.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need diagnostics_{}.csv "$ds"
}

_ocular_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/prepare/ocular_cleaning.py $2 --participants "$1"
}


# Main: window-level AUC and the timing model.
step_main_way_window_auc()     { way_window --labels audit; }
step_main_way_window_auc_ica() { way_window --labels audit --ica "$(out_dir prepare.way.ica)"; }

step_main_kueper_window_auc() {
  kueper_window --onset s22
}

step_main_thapa_tone_latency() {
  py 2 "$D/run_log.txt" scripts/main/thapa/tone_latency.py "$(out_dir prepare.thapa.events)" \
    --out "$D" || return 1
  need_one per_subject.csv
}

step_main_thapa_window_auc()          { thapa_window; }
step_main_thapa_window_auc_nomanual() { SKIP=$NOMANUAL_SKIP thapa_window --exclude-manual; }
step_main_thapa_window_auc_audit()    { thapa_window --labels audit; }
step_main_thapa_window_auc_ica()      { thapa_window --ica "$(out_dir prepare.thapa.ica)"; }
step_main_thapa_window_auc_eogreg()   { thapa_window --ica "$(out_dir prepare.thapa.eogreg)"; }

step_main_way_timing_model()       { timing way && knots way; }
step_main_way_timing_model_ica()   { timing way --ica "$(out_dir prepare.way.ica)"; }
step_main_thapa_timing_model()     { timing thapa --causal-sample && knots thapa --causal-sample; }
step_main_kueper_timing_model()    { timing kueper && knots kueper; }
step_main_kueper_timing_model_ica() { timing kueper --ica "$(out_dir prepare.kueper.ica)"; }

step_main_thapa_timing_model_ica() {
  timing thapa --causal-sample --ica "$(out_dir prepare.thapa.ica)"
}

step_main_thapa_timing_model_audit() {
  timing thapa --causal-sample --labels audit --no-score --models Time,EEG,Time+EEG
}


# Main: information gain, first stage per signal and second stage over the timing model.
step_main_way_information_gain_fit() {
  SLOT=3 fit way 4 --ica "$(out_dir prepare.way.ica)"
}

step_main_way_information_gain_time() {
  SLOT=2 fit way 1 --signals Time --time-clip --scores "$(out_dir main.way.information_gain_fit)"
}

step_main_thapa_information_gain_fit() {
  SLOT=3 fit thapa 3 --ica "$(out_dir prepare.thapa.ica)" --signals Time,EEG --time-clip $S2 \
    --causal-sample
}

step_main_thapa_information_gain_audit_fit() {
  SLOT=3 fit thapa 3 --ica "$(out_dir prepare.thapa.ica)" --signals Time,EEG --time-clip $S2 \
    --causal-sample --labels audit --keys=-0.50,-0.20,-0.10,+0.00
}

step_main_thapa_information_gain_common_fit() {
  SLOT=3 fit thapa 3 --ica "$(out_dir prepare.thapa.ica)" --signals Time,EEG --time-clip $S2 \
    --causal-sample --labels common --keys=-0.50,-0.20,-0.10,+0.00
}

step_main_kueper_information_gain_fit() {
  SLOT=3 fit kueper 4 --ica "$(out_dir prepare.kueper.ica)" --signals Time,EEG --time-clip $S2
}

step_main_way_information_gain() {
  copy_scores "$(out_dir main.way.information_gain_time)"
  local a="way $WAY --out $D --scores $(out_dir main.way.information_gain_fit) $S2 $CLIPFLAG"
  a="$a --participants $(ids_csv way)"
  py 16 "$D/logs/gain.txt" scripts/main/information_gain.py $a --stage gain || return 1
  py 16 "$D/run_log.txt" scripts/main/information_gain.py $a --stage summarize || return 1
  need gain_{}.csv way && need_one group_gain.csv
}

step_main_thapa_information_gain() {
  f1_gain thapa main.thapa.information_gain_fit --signals Time,EEG --time-clip --causal-sample
}

step_main_thapa_information_gain_audit() {
  f1_gain thapa main.thapa.information_gain_audit_fit --signals Time,EEG --time-clip \
    --causal-sample --labels audit --keys=-0.50,-0.20,-0.10,+0.00
}

step_main_thapa_information_gain_common() {
  f1_gain thapa main.thapa.information_gain_common_fit --signals Time,EEG --time-clip \
    --causal-sample --labels common --keys=-0.50,-0.20,-0.10,+0.00
}

step_main_kueper_information_gain() {
  f1_gain kueper main.kueper.information_gain_fit --signals Time,EEG --time-clip
}

step_main_thapa_injection_fit()  { injection_fit thapa 3; }
step_main_kueper_injection_fit() { injection_fit kueper 1; }
step_main_thapa_injection()      { injection_gain thapa; }
step_main_kueper_injection()     { injection_gain kueper; }


# Main: gain split per stratum of task time, into how many trials start and which ones.
step_main_summary_gain_split() {
  local ds ok=0
  for ds in way thapa kueper; do
    gain_split "$ds" || ok=1
  done
  return $ok
}

step_main_thapa_trial_overlap() {
  # Trials valid under the dataset and the kinematic onsets, per run: same trials or not.
  py 1 "$D/run_log.txt" scripts/main/thapa/trial_overlap.py "$(events_dir)" --out "$D" \
    $(holdout_arg thapa) || return 1
  need_one trial_overlap.csv
}

step_main_thapa_gain_split_onsets() {
  # Thapa onset sensitivity: dataset onsets on the trials valid under both onsets, and kinematic
  # onsets on the trials valid under them.
  local labels base=$D ok=0
  for labels in common audit; do
    D=$base/$labels
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    gain_split_onsets "$labels" || ok=1
  done
  D=$base
  return $ok
}


# Main: conditional feature model, the timing logit and all features of a signal in one regression.
step_main_way_conditional_gain()    { conditional way; }
step_main_thapa_conditional_gain()  { conditional thapa --causal-sample; }
step_main_kueper_conditional_gain() { conditional kueper; }

step_main_summary_gain_split_conditional() {
  local ds ok=0
  for ds in way thapa kueper; do
    gain_split_conditional "$ds" || ok=1
  done
  return $ok
}


# Main: EEGNet with inner networks, GPU, one participant at a time.
step_main_way_eegnet_fit()    { eegnet_fit way; }
step_main_thapa_eegnet_fit()  { eegnet_fit thapa; }
step_main_kueper_eegnet_fit() { eegnet_fit kueper; }
step_main_way_eegnet()        { eegnet_gain way; }
step_main_thapa_eegnet()      { eegnet_gain thapa; }
step_main_kueper_eegnet()     { eegnet_gain kueper; }

step_main_summary_gain_split_eegnet() {
  local ds ok=0
  for ds in way thapa kueper; do
    gain_split_eegnet "$ds" || ok=1
  done
  return $ok
}


# Main: detection curves at the actual false-alarm rate; the timing-model source as a record.
step_main_way_detection_curves()    { detection way; }
step_main_thapa_detection_curves()  { detection thapa; }
step_main_kueper_detection_curves() { detection kueper; }

step_main_way_detection_curves_timing()    { detection_timing way; }
step_main_thapa_detection_curves_timing()  { detection_timing thapa --causal-sample; }
step_main_kueper_detection_curves_timing() { detection_timing kueper; }


# Main: pseudo-online scores and the deconvolution of the EEG score.
step_main_way_pseudo_online_ica() {
  way_online main.way.window_auc_ica --labels audit --ica "$(out_dir prepare.way.ica)"
}

step_main_thapa_pseudo_online()       { thapa_online main.thapa.window_auc; }
step_main_thapa_pseudo_online_audit() { thapa_online main.thapa.window_auc_audit --labels audit; }

step_main_thapa_pseudo_online_ica() {
  thapa_online main.thapa.window_auc_ica --ica "$(out_dir prepare.thapa.ica)"
}

step_main_thapa_pseudo_online_eogreg() {
  thapa_online main.thapa.window_auc_eogreg --ica "$(out_dir prepare.thapa.eogreg)"
}

step_main_way_deconvolution() {
  way_deconv main.way.pseudo_online_ica --ica "$(out_dir prepare.way.ica)"
}

step_main_thapa_deconvolution() {
  thapa_deconv main.thapa.pseudo_online supplementary.way.deconvolution_noica
}

step_main_thapa_deconvolution_ica() {
  thapa_deconv main.thapa.pseudo_online_ica main.way.deconvolution \
    --ica "$(out_dir prepare.thapa.ica)"
}


# Main: onset-potential amplitudes and the decoder high-pass rule.
step_main_summary_kernel_amplitude() {
  py 2 "$D/run_log.txt" scripts/main/kernel_amplitude.py \
    --way "$(out_dir supplementary.way.deconvolution_noica)" \
    --way-ica "$(out_dir main.way.deconvolution)" \
    --thapa "$(out_dir main.thapa.deconvolution)" \
    --thapa-ica "$(out_dir main.thapa.deconvolution_ica)" --out "$D" || return 1
  need_one kernel_amplitude.csv
}

step_main_summary_measured_amplitude() {
  py 2 "$D/run_log.txt" scripts/main/measured_amplitude.py --thapa-data "$THAPA" \
    --thapa-events "$(out_dir prepare.thapa.onsets)" --thapa-ica "$(out_dir prepare.thapa.ica)" \
    --kueper-data "$KUEPER" --kueper-events "$(out_dir prepare.kueper.split)/split.csv" \
    --kueper-ica "$(out_dir prepare.kueper.ica)" \
    --kernels "$(out_dir main.summary.kernel_amplitude)/kernel_amplitude.csv" --out "$D" || return 1
  need_one kernel_reference_group.csv
}

step_main_summary_decoder_cutoff() {
  py 2 "$D/run_log.txt" scripts/main/decoder_cutoff.py "$(decoders_template)/low{low}" --out "$D" \
    || return 1
  need_one decoder_lowcut_choice.csv
}


# Supplementary: decoders, label variants, other protocols, slopes.
step_supplementary_way_decoders_xdawn()     { decoders way xdawn; }
step_supplementary_way_decoders_eegnet()    { decoders way eegnet; }
step_supplementary_thapa_decoders_xdawn()   { decoders thapa xdawn; }
step_supplementary_thapa_decoders_eegnet()  { decoders thapa eegnet; }
step_supplementary_kueper_decoders_xdawn()  { decoders kueper xdawn; }
step_supplementary_kueper_decoders_eegnet() { decoders kueper eegnet; }

step_supplementary_way_window_auc_all() { way_window --labels audit --rest all; }
step_supplementary_way_pseudo_online()  { way_online main.way.window_auc --labels audit; }

step_supplementary_way_labels_strict() {
  py 2 "$D/run_log.txt" scripts/supplementary/way/labels_strict.py \
    "$(out_dir prepare.way.onsets)/onsets_audit.csv" "$WAY" --out "$D"
}

step_supplementary_way_window_auc_strict() { way_window --labels audit_strict; }

step_supplementary_way_pseudo_online_strict() {
  way_online supplementary.way.window_auc_strict --labels audit_strict
}

step_supplementary_way_onset_method() {
  local a="$WAY $(out_dir prepare.way.onsets)/onsets_audit.csv --out $D"
  each 4 way _onset_method_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/supplementary/way/onset_method.py $a --stage summarize || return 1
  need_one onsets_bk.csv
}

_onset_method_one() {
  py 2 "$D/logs/estimate_$1.txt" scripts/supplementary/way/onset_method.py $2 --participants "$1"
}

step_supplementary_way_labels_bk() {
  py 2 "$D/run_log.txt" scripts/supplementary/way/labels_bk.py \
    "$(out_dir supplementary.way.onset_method)/onsets_bk.csv" "$WAY" --out "$D"
}

step_supplementary_way_window_auc_bk()    { way_window --labels audit_bk; }
step_supplementary_way_pseudo_online_bk() {
  way_online supplementary.way.window_auc_bk --labels audit_bk
}

step_supplementary_way_deconvolution_noica() { way_deconv supplementary.way.pseudo_online; }

step_supplementary_way_window_g() {
  local o; o=$(out_dir supplementary.way.pseudo_online)
  each 4 way _window_g_one "$o --out $D" || return 1
  py 2 "$D/run_log.txt" scripts/supplementary/way/gao_window.py "$o" --out "$D" --stage summarize
}

_window_g_one() {
  py 2 "$D/logs/evaluate_$1.txt" scripts/supplementary/way/gao_window.py $2 --participants "$1"
}

step_supplementary_way_gao_timer() {
  py 2 "$D/logs/fit.txt" scripts/supplementary/way/gao_timer.py "$WAY" "$RAW/WAY-EEG-GAL" \
    --participants "$(ids_csv way)" --out "$D" || return 1
  py 2 "$D/run_log.txt" scripts/supplementary/way/gao_timer.py "$WAY" "$RAW/WAY-EEG-GAL" --out "$D" \
    --summarize-only
}

step_supplementary_way_riemann() {
  each 4 way _riemann_one "$WAY --labels audit --out $D" || return 1
  py 2 "$D/run_log.txt" scripts/supplementary/way/riemann.py "$WAY" --labels audit --out "$D" \
    --reference "$(out_dir main.way.window_auc)/baseline_auc_folds.csv"
}

_riemann_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/supplementary/way/riemann.py $2 --participants "$1"
}

step_supplementary_way_channel_ablation() {
  local base=$D g ok=0
  for g in central3 occipital frontal; do
    D=$base/$g/baseline
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    way_window --labels audit --eeg-region $g || ok=1
    D=$base/$g/pseudo_online
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    way_online "$base/$g/baseline" --labels audit --eeg-region $g || ok=1
  done
  D=$base
  py 2 "$D/run_log.txt" scripts/supplementary/way/channel_ablation.py \
    --central-baseline "$(out_dir main.way.window_auc)" \
    --central-online "$(out_dir supplementary.way.pseudo_online)" --ablation "$D" --out "$D" || ok=1
  return $ok
}

step_supplementary_way_eeg_units() {
  py 2 "$D/run_log.txt" scripts/supplementary/eeg_units.py --way-data "$WAY" --thapa-data "$THAPA" \
    --thapa-events "$(out_dir prepare.thapa.onsets)/events_dev.csv" --kueper-data "$KUEPER" \
    --kueper-split "$(out_dir prepare.kueper.split)/split.csv" --out "$D"
}

step_supplementary_way_tobit_check() {
  py 2 "$D/run_log.txt" scripts/supplementary/way/tobit_check.py \
    "$(out_dir supplementary.way.pseudo_online)" "$(out_dir prepare.way.onsets)/onsets_audit.csv" \
    --out "$D"
}

step_supplementary_way_slope_twopart()    { slopes way supplementary.way.pseudo_online; }
step_supplementary_way_slope_twopart_bk() { slopes way supplementary.way.pseudo_online_bk; }

step_supplementary_thapa_slope_twopart() {
  slopes thapa main.thapa.pseudo_online --search 6 --rt-map quantile \
    --failure-dir "$(out_dir supplementary.way.pseudo_online)"
}

step_supplementary_thapa_slope_twopart_audit() {
  slopes thapa main.thapa.pseudo_online_audit --search 6 --rt-map quantile \
    --failure-dir "$(out_dir supplementary.way.pseudo_online)"
}

step_supplementary_kueper_window_auc_s100() { kueper_window --onset s100; }

step_supplementary_way_timing_detector_failure() {
  py 2 "$D/run_log.txt" scripts/supplementary/way/timing_detector_failure.py "$WAY" \
    "$(out_dir main.way.timing_model)" --out "$D"
}

step_supplementary_thapa_nominal_vs_actual_rate() {
  py 2 "$D/run_log.txt" scripts/supplementary/nominal_vs_actual_rate.py \
    "$(out_dir main.thapa.detection_curves_timing)/operating_points.csv" --out "$D"
}

step_supplementary_summary_decoders_rest() {
  # The other lead slots at the high-pass each decoder chose.
  local choice ds dec low base=$D ok=0
  choice="$(out_dir main.summary.decoder_cutoff)/decoder_lowcut_choice.csv"
  for ds in way thapa kueper; do
    for dec in xdawn eegnet; do
      low=$([ -n "$DRY" ] && echo '<chosen>' ||
            awk -F, -v d="$ds" -v e="$dec" 'NR > 1 && $1 == d && $2 == e {print $5}' \
              "$choice" | tr -d '\r')
      D=$(out_dir "supplementary.$ds.decoders_$dec")/low$low
      py 2 "$D/run_log_rest.txt" scripts/main/decoder_scores.py $(ds_args "$ds") --decoder "$dec" \
        --ica "$(out_dir "prepare.$ds.ica")" --low "$low" --keys=$DECODER_REST --out "$D" \
        || ok=1
    done
  done
  D=$base
  return $ok
}

step_supplementary_summary_timer_dilution() {
  py 2 "$D/run_log.txt" scripts/supplementary/timer_dilution.py \
    --way "$(out_dir supplementary.way.pseudo_online)/operating_points.csv" \
          "$(out_dir supplementary.way.window_g)/operating_points.csv" \
    --thapa "$(out_dir main.thapa.pseudo_online)/operating_points.csv" \
    --kueper "$(out_dir main.kueper.window_auc)/operating_points.csv" --out "$D" || return 1
  need_one timer_dilution.csv
}

step_supplementary_summary_slope_identifiability()          { slope_ident random; }
step_supplementary_summary_slope_identifiability_movement() { slope_ident movement-locked; }

step_supplementary_summary_decoders() {
  py 2 "$D/run_log.txt" scripts/supplementary/decoder_summary.py "$(decoders_template)/low{low}" \
    --choice "$(out_dir main.summary.decoder_cutoff)/decoder_lowcut_choice.csv" \
    --linear-way "$(out_dir main.way.information_gain_fit)" \
    --linear-thapa "$(out_dir main.thapa.information_gain_fit)" \
    --linear-kueper "$(out_dir main.kueper.information_gain_fit)" \
    --way-time-spec "$(out_dir main.way.information_gain_fit)" \
    --way-time-clip "$(out_dir main.way.information_gain_time)" --out "$D"
}


# Tables and figures from every step's folder.
step_main_summary_tables() {
  local off=''
  [ "$CLIP" = on ] && [ -e "$OUT/steps_off.txt" ] && off="--off $(abspath "$OUT/steps_off.txt")"
  py 16 "$D/run_log.txt" scripts/main/tables.py "$(abspath "$OUT/steps_$CLIP.txt")" $off \
    $([ -n "$HOLDOUT" ] && echo --held) --out "$D" || return 1
  need_one gain.csv && need_one detection.csv
}

step_main_summary_figures() {
  py 16 "$D/run_log.txt" scripts/main/figures.py "$(out_dir main.summary.tables)" --out "$D" || return 1
  need_one gain.pdf
}

step_supplementary_summary_supplement() {
  py 16 "$D/run_log.txt" scripts/supplementary/tables.py "$(abspath "$OUT/steps_$CLIP.txt")" --out "$D"
}


# Shared step bodies.
way_window() {
  local a="$WAY $* --rest matched"
  [[ $* == *--rest* ]] && a="$WAY $*"
  each 4 way _way_window_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/way/window_auc_merge.py "$WAY" "$D" $(_labels_of "$*") \
    $(_rest_of "$a") || return 1
  need P{}/baseline_auc_folds.csv way
}

_way_window_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/way/window_auc.py $2 --participants "$1" --out "$D/P$1"
}

way_online() {
  local b="$1"; shift
  [[ $b == main.* || $b == supplementary.* || $b == prepare.* ]] && b=$(out_dir "$b")
  local a="$WAY $b --out $D"
  each 4 way _way_score_one "$a --target-fp 1.0 $*" || return 1
  each 4 way _way_evaluate_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/way/pseudo_online.py $a --target-fp 1.0 --stage summarize || return 1
  need scores_P{}.npz way
}

_way_score_one() {
  py 2 "$D/logs/score_$1.txt" scripts/main/way/pseudo_online.py $2 --participants "$1" --stage score
}

_way_evaluate_one() {
  py 2 "$D/logs/evaluate_$1.txt" scripts/main/way/pseudo_online.py $2 --participants "$1" \
    --stage evaluate
}

way_deconv() {
  local o; o=$(out_dir "$1"); shift
  local a="$WAY $o --out $D --labels audit --split-onset $*"
  each 4 way _way_deconv_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/way/deconvolution.py $a --stage summarize || return 1
  need_one shares_split.csv
}

_way_deconv_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/way/deconvolution.py $2 --participants "$1"
}

kueper_window() {
  local a="$KUEPER $(out_dir prepare.kueper.split)/split.csv --out $D $*"
  each 4 kueper _kueper_window_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/kueper/window_auc.py $a --participants "$(ids_csv kueper)" \
    --stage summarize || return 1
  need events_{}.csv kueper
}

_kueper_window_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/kueper/window_auc.py $2 --participants "$1"
}

thapa_window() {
  local a="$THAPA $(out_dir prepare.thapa.onsets) --out $D --causal-sample $*"
  each 6 thapa _thapa_window_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/thapa/window_auc.py $a --subjects "$(ids_csv thapa)" \
    --stage summarize --coupling "$(out_dir main.thapa.tone_latency)/per_subject.csv" || return 1
  need folds_sub%02d.csv thapa
}

_thapa_window_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/thapa/window_auc.py $2 --subjects "$1"
}

thapa_online() {
  local b; b=$(out_dir "$1"); shift
  local a="$THAPA $(out_dir prepare.thapa.onsets) $b --out $D"
  each 6 thapa _thapa_score_one "$a --causal-sample $*" || return 1
  each 6 thapa _thapa_evaluate_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/thapa/pseudo_online.py $a --subjects "$(ids_csv thapa)" \
    --stage summarize || return 1
  need scores_P{}.npz thapa && need events_P{}.csv thapa
}

_thapa_score_one() {
  py 2 "$D/logs/score_$1.txt" scripts/main/thapa/pseudo_online.py $2 --subjects "$1" --stage score
}

_thapa_evaluate_one() {
  py 2 "$D/logs/evaluate_$1.txt" scripts/main/thapa/pseudo_online.py $2 --subjects "$1" --stage evaluate
}

thapa_deconv() {
  local o w; o=$(out_dir "$1"); w=$(out_dir "$2"); shift 2
  local a="$THAPA $o --out $D $*"
  each 6 thapa _thapa_deconv_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/thapa/deconvolution.py $a --subjects "$(ids_csv thapa)" \
    --stage summarize --way "$w/shares_split.csv" || return 1
  need shares_split_P{}.csv thapa
}

_thapa_deconv_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/thapa/deconvolution.py $2 --subjects "$1"
}

timing() {
  local ds=$1; shift
  local a="$(ds_args "$ds") --out $D $*"
  each 6 "$ds" _timing_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/timing_model.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need folds_{}.csv "$ds"
}

_timing_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/timing_model.py $2 --participants "$1"
}

knots() {
  local ds=$1 base=$D k ok=0; shift
  for k in 3 8; do
    D=$base/knots$k
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    timing "$ds" "$@" --knots $k --models Time,Time+EEG,Time+EEG-offset --no-score || ok=1
  done
  D=$base
  return $ok
}

fit() {
  local ds=$1 n=$2; shift 2
  local a="$(ds_args "$ds") --out $D $* $(holdout_arg "$ds")"
  each "$n" "$ds" _fit_one "$a" || return 1
  py 1 "$D/run_log.txt" scripts/main/information_gain.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need oos_{}.npz "$ds"
}

_fit_one() {
  py 1 "$D/logs/fit_$1.txt" scripts/main/information_gain.py $2 --participants "$1"
}

f1_gain() {
  local ds=$1 fit; fit=$(out_dir "$2"); shift 2
  copy_scores "$fit"
  local a="$(ds_args "$ds") --out $D $* $S2 $CLIPFLAG"
  each 4 "$ds" _gain_one "$a" || return 1
  py 1 "$D/run_log.txt" scripts/main/information_gain.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need gain_{}.csv "$ds" && need_one group_gain.csv
}

_gain_one() {
  py 1 "$D/logs/gain_$1.txt" scripts/main/information_gain.py $2 --participants "$1" --stage gain
}

conditional() {
  # Timing scores first: WAY's come from the clipped timing fit.
  local ds=$1 s; shift
  s=$(out_dir "main.$ds.information_gain_fit")
  [ "$ds" = way ] && s="$(time_dir way),$s"
  local a="$(ds_args "$ds") --scores $s --ica $(out_dir "prepare.$ds.ica") --out $D $*"
  a="$a $(holdout_arg "$ds")"
  each 6 "$ds" _conditional_one "$a" || return 1
  need conditional_{}.csv "$ds" && need logit_{}.npz "$ds"
}

_conditional_one() {
  py 1 "$D/logs/fit_$1.txt" scripts/main/conditional_gain.py $2 --participants "$1"
}

gain_split() {
  # Second-stage folder first, then WAY's fit folder; the injected potential on dev runs only.
  local ds=$1 s; s=$(out_dir "main.$ds.information_gain")
  [ "$ds" = way ] && s="$s,$(out_dir main.way.information_gain_fit)"
  local a="$(ds_args "$ds") --scores $s --out $D $S2 $CLIPFLAG $(holdout_arg "$ds")"
  if [ -z "$HOLDOUT" ] && [ "$ds" != way ]; then
    a="$a --injected $(out_dir "main.$ds.injection")/A10,$(out_dir "main.$ds.information_gain_fit")"
  fi
  each 4 "$ds" _gain_split_one "$ds" "$a" || return 1
  py 1 "$D/run_log_$ds.txt" scripts/main/gain_split.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need "folds/${ds}_{}.csv" "$ds" && need_one "group_split_$ds.csv"
}

_gain_split_one() {
  py 1 "$D/logs/split_$2_$1.txt" scripts/main/gain_split.py $3 --participants "$1"
}

gain_split_eegnet() {
  # EEGNet's second-stage folder first, then the timing folder its second stage read.
  local ds=$1
  local a="$(ds_args "$ds") --signal EEGNet --scores $(out_dir "main.$ds.eegnet"),$(time_dir "$ds")"
  a="$a --out $D $S2 $CLIPFLAG $(holdout_arg "$ds")"
  each 4 "$ds" _gain_split_one "$ds" "$a" || return 1
  py 1 "$D/run_log_$ds.txt" scripts/main/gain_split.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need "folds/${ds}_{}.csv" "$ds" && need_one "group_split_$ds.csv"
}

gain_split_conditional() {
  # The conditional model's held-out logits; M0 from the folders of the EEG gain split.
  local ds=$1 s; s=$(out_dir "main.$ds.information_gain")
  [ "$ds" = way ] && s="$s,$(out_dir main.way.information_gain_fit)"
  local a="$(ds_args "$ds") --signal conditional --conditional $(out_dir "main.$ds.conditional_gain")"
  a="$a --scores $s --out $D $S2 $CLIPFLAG $(holdout_arg "$ds")"
  each 4 "$ds" _gain_split_one "$ds" "$a" || return 1
  py 1 "$D/run_log_$ds.txt" scripts/main/gain_split.py $a --participants "$(ids_csv "$ds")" \
    --stage summarize || return 1
  need "folds/${ds}_{}.csv" "$ds" && need_one "group_split_$ds.csv"
}

gain_split_onsets() {
  # Second-stage folder of the labels' gain step.
  local a="$(ds_args thapa) --labels $1 --scores $(out_dir "main.thapa.information_gain_$1")"
  a="$a --out $D $S2 $CLIPFLAG $(holdout_arg thapa)"
  each 4 thapa _gain_split_one thapa "$a" || return 1
  py 1 "$D/run_log_thapa.txt" scripts/main/gain_split.py $a --participants "$(ids_csv thapa)" \
    --stage summarize || return 1
  need "folds/thapa_{}.csv" thapa && need_one group_split_thapa.csv
}

injection_fit() {
  local ds=$1 n=$2 base=$D A ok=0
  for A in 2 5 10 20; do
    D=$base/A$A
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    SLOT=3 fit "$ds" "$n" --ica "$(out_dir "prepare.$ds.ica")" --signals Time,EEG --time-clip $S2 \
      --causal-sample --inject $A --keys=-0.50,-0.20,+0.00 \
      --timing-from "$(out_dir "main.$ds.information_gain_fit")" || ok=1
  done
  D=$base
  return $ok
}

injection_gain() {
  local ds=$1 base=$D fit A ok=0
  fit=$(out_dir "main.$ds.injection_fit")
  for A in 2 5 10 20; do
    D=$base/A$A
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    copy_scores "$fit/A$A"
    local a="$(ds_args "$ds") --out $D --signals Time,EEG --time-clip $S2 --causal-sample"
    a="$a --inject $A --keys=-0.50,-0.20,+0.00"
    a="$a --timing-from $(out_dir "main.$ds.information_gain_fit")"
    a="$a $CLIPFLAG"
    each 4 "$ds" _gain_one "$a" || ok=1
    py 1 "$D/run_log.txt" scripts/main/information_gain.py $a --participants "$(ids_csv "$ds")" \
      --stage summarize || ok=1
    need gain_{}.csv "$ds" && need_one group_gain.csv || ok=1
  done
  D=$base
  return $ok
}

eegnet_fit() {
  local ds=$1
  py 2 "$D/run_log.txt" scripts/main/decoder_scores.py $(ds_args "$ds") --decoder eegnet --inner \
    --ica "$(out_dir "prepare.$ds.ica")" --low "${LOW[$ds]}" --keys=-0.50,+0.00,det --out "$D" \
    --participants "$(ids_csv "$ds")" $(holdout_arg "$ds") || return 1
  need oos_{}.npz "$ds"
}

eegnet_gain() {
  local ds=$1
  copy_scores "$(out_dir "main.$ds.eegnet_fit")"
  py 2 "$D/run_log.txt" scripts/main/decoder_scores.py $(ds_args "$ds") --decoder eegnet --inner \
    --ica "$(out_dir "prepare.$ds.ica")" --low "${LOW[$ds]}" --keys=-0.50,+0.00,det --out "$D" \
    --stage gain --timing-from "$(time_dir "$ds")" $S2 $CLIPFLAG \
    --participants "$(ids_csv "$ds")" || return 1
  need gain_{}.csv "$ds"
}

decoders() {
  local ds=$1 dec=$2 base=$D low ok=0
  for low in 0.05 0.1; do
    D=$base/low$low
    [ -z "$DRY" ] && mkdir -p "$D/logs"
    py 2 "$D/run_log.txt" scripts/main/decoder_scores.py $(ds_args "$ds") --decoder "$dec" \
      --ica "$(out_dir "prepare.$ds.ica")" --low $low --keys=$DECODER_KEYS --out "$D" || ok=1
  done
  D=$base
  return $ok
}

detection() {
  local ds=$1 more=''
  [ "$ds" = way ] && more="--scores-extra $(out_dir main.way.information_gain_fit)"
  local a="$(ds_args "$ds") $(time_dir "$ds") --source information_gain $more"
  a="$a --extra EEGNet=$(out_dir "main.$ds.eegnet_fit") --extra-alone $S2"
  a="$a --fp-levels 0.25,0.5,1,2,3,5,8 --out $D $CLIPFLAG $(holdout_arg "$ds")"
  each 4 "$ds" _detection_one "$a" || return 1
  a="$a --participants $(ids_csv "$ds")"
  py 2 "$D/run_log.txt" scripts/main/detection_curves.py $a --stage summarize || return 1
  py 2 "$D/run_log_actual.txt" scripts/main/detection_curves.py $a --stage actual || return 1
  need events_{}.csv "$ds" && need thresholds_{}.csv "$ds"
}

detection_timing() {
  local ds=$1; shift
  local a="$(ds_args "$ds") $(out_dir "main.$ds.timing_model_ica") --source timing_model"
  a="$a --ica $(out_dir "prepare.$ds.ica") --out $D $*"
  each 6 "$ds" _detection_one "$a" || return 1
  py 2 "$D/run_log.txt" scripts/main/detection_curves.py $a --stage summarize || return 1
  py 2 "$D/run_log_actual.txt" scripts/main/detection_curves.py $a --stage actual --from-dir "$D" \
    || return 1
  need events_{}.csv "$ds" && need_one operating_points_actual_group.csv
}

_detection_one() {
  py 2 "$D/logs/fit_$1.txt" scripts/main/detection_curves.py $2 --participants "$1"
}

slopes() {
  local ds=$1 o; o=$(out_dir "$2"); shift 2
  each 6 "$ds" _slope_one "$o --out $D $*" || return 1
  py 2 "$D/run_log.txt" scripts/supplementary/slope_twopart.py "$o" --out "$D" \
    --participants "$(ids_csv "$ds")" --stage summarize || return 1
  need twopart_P{}.csv "$ds"
}

_slope_one() {
  py 2 "$D/logs/compute_$1.txt" scripts/supplementary/slope_twopart.py $2 --participants "$1"
}

slope_ident() {
  py 2 "$D/run_log.txt" scripts/supplementary/slope_identifiability.py \
    --way "$(out_dir supplementary.way.slope_twopart)" \
    --way-bk "$(out_dir supplementary.way.slope_twopart_bk)" \
    --thapa "$(out_dir supplementary.thapa.slope_twopart)" --kind "$1" --out "$D"
}

_labels_of() { [[ $1 =~ (--labels [a-z_]+) ]] && echo "${BASH_REMATCH[1]}"; }
_rest_of()   { [[ $1 =~ (--rest [a-z]+) ]] && echo "${BASH_REMATCH[1]}"; }


# Folders and participants.
out_dir() {
  local s=$1 r=''
  [ -n "$REUSE" ] && r=$(awk -v s="$s" '$1 == s {print $2; exit}' "$REUSE" | tr -d '\r')
  if [ -n "$r" ]; then echo "$r"; return; fi
  local rest=${s#*.} root=$DEV
  held_step "$s" && root=$OUT
  local d="$root/${rest%%.*}/${rest#*.}"
  clipped "$s" && d="$d/$CLIP"
  echo "$d"
}

decoders_template() {
  local r=''
  [ -n "$REUSE" ] && r=$(awk '$1 == "template.decoders" {print $2; exit}' "$REUSE" | tr -d '\r')
  echo "${r:-$DEV/{dataset\}/decoders_{decoder\}}"
}

time_dir() {
  if [ "$1" = way ]; then out_dir main.way.information_gain_time
  else out_dir "main.$1.information_gain_fit"; fi
}

events_dir() {
  if [ "$HOLDOUT" = test ]; then out_dir prepare.thapa.onsets_test
  else out_dir prepare.thapa.onsets; fi
}

ds_args() {
  case $1 in
    way)    echo "way $WAY" ;;
    thapa)  echo "thapa $THAPA --events $(events_dir)" ;;
    kueper) echo "kueper $KUEPER --events $(out_dir prepare.kueper.split)/split.csv" ;;
  esac
}

holdout_arg() {
  case $HOLDOUT in
    '')   ;;
    test) echo '--holdout test' ;;
    *)    echo "--holdout $HOLDOUT/$1.csv" ;;
  esac
}

ids() {
  case $1 in
    way)    seq 1 12 ;;
    thapa)  seq 1 23 ;;
    kueper) tail -n +2 "$(out_dir prepare.kueper.split)/split.csv" | tr -d '\r' | cut -d, -f1 |
              sort -u ;;
  esac | awk -v skip=" ${SKIP:-} " 'index(skip, " " $1 " ") == 0'
}

ids_csv() { ids "$1" | paste -sd, -; }


# Folder of every step for this clip setting, read by the table and figure scripts.
manifest() {
  mkdir -p "$OUT"
  local f=$OUT/steps_$CLIP.txt s flags
  : > "$f"
  [ -n "$REUSE" ] && awk '{print $1}' "$REUSE" | tr -d '\r' | while read -r s; do
    [ -n "$s" ] && [ "$s" != template.decoders ] && echo "$s $(abspath "$(out_dir "$s")")" >> "$f"
  done
  while read -r s flags; do
    [ -z "$s" ] || reused "$s" || echo "$s $(abspath "$(out_dir "$s")")" >> "$f"
  done <<< "$STEPS"
}

# Held-out folder: one holdout only.
held_check() {
  [ -n "$HOLDOUT" ] || return 0
  local s h=test f=$OUT/.holdout
  for s in $([ -n "$REUSE" ] && awk '{print $1}' "$REUSE" | tr -d '\r'); do
    held_step "$s" || continue
    echo "--reuse names $s, which a --holdout run has to run itself" >&2
    exit 2
  done
  [ "$HOLDOUT" = test ] || h=$(abspath "$HOLDOUT")
  if [ -e "$f" ]; then
    [ "$(cat "$f")" = "$h" ] && return 0
    echo "$OUT has the outputs of --holdout $(cat "$f"), not $h" >&2
    exit 2
  fi
  [ -n "$DRY" ] || { mkdir -p "$OUT" && echo "$h" > "$f"; }
}

abspath() {
  local p; p=$(realpath -m "$1")
  command -v cygpath > /dev/null && p=$(cygpath -m "$p")
  echo "$p"
}


# Running.
run_step() {
  local s=$1 tag=$1
  clipped "$s" && tag="$s.$CLIP"
  if reused "$s"; then echo "= $s: reused $(out_dir "$s")"; return; fi
  if [ -e "$OUT/.done/$tag" ]; then echo "= $tag: done"; return; fi
  D=$(out_dir "$s")
  echo "> $tag  $(date '+%F %T')"
  if [ -n "$DRY" ]; then CMDS=/dev/null; "step_${s//./_}"; return; fi
  mkdir -p "$D/logs" "$OUT/.done"
  CMDS=$D/.commands
  : > "$CMDS"
  local t0; t0=$(date '+%F %T')
  if "step_${s//./_}" && clean_logs; then
    run_md "$s" "$t0"
    touch "$OUT/.done/$tag"
    echo "< $tag ok  $(date '+%F %T')"
  else
    echo "! $tag failed, see $D/logs" >&2
    exit 1
  fi
}

in_run() {
  # Steps of this run: picked by pattern; with --holdout only the held steps, test steps only
  # with --holdout test.
  local s=$1 flags=" $2 "
  if [ -n "$HOLDOUT" ]; then
    [[ $flags == *' held '* || ( $flags == *' test '* && $HOLDOUT == test ) ]] || return 1
  else
    [[ $flags == *' test '* ]] && return 1
  fi
  [ ${#PICK[@]} -eq 0 ] && return 0
  local p
  for p in "${PICK[@]}"; do
    # shellcheck disable=SC2053
    [[ $s == $p ]] && return 0
  done
  return 1
}

py() {
  local t=$1 log=$2; shift 2
  printf '%s\t%s\n' "$t" "$*" >> "$CMDS"
  if [ -n "$DRY" ]; then echo "  [threads $t] $*" >&3; return 0; fi
  OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t SLOT_THREADS=${SLOT:-3} \
    "$PY" -W ignore "$@" > "$log" 2>&1
}

each() {
  local n=$1 ds=$2 f=$3; shift 3
  if [ -n "$DRY" ]; then "$f" '<id>' "$@"; return 0; fi
  local id bad=0
  for id in $(ids "$ds"); do
    while [ "$(jobs -rp | wc -l)" -ge "$n" ]; do wait -n || bad=1; done
    "$f" "$id" "$@" &
  done
  while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || bad=1; done
  return $bad
}

copy_scores() {
  if [ -n "$DRY" ]; then echo "  copy oos, labels, c from $1" >&3; return; fi
  local f
  for f in "$1"/oos_*.npz "$1"/labels_*.csv "$1"/c_*.csv; do
    [ -e "$f" ] && cp "$f" "$D/"
  done
  return 0
}

need() {
  [ -n "$DRY" ] && return 0
  local id f bad=0
  for id in $(ids "$2"); do
    if [[ $1 == *%* ]]; then f=$D/$(printf "$1" "$id"); else f=$D/${1//\{\}/$id}; fi
    [ -s "$f" ] || { echo "missing $f" >&2; bad=1; }
  done
  return $bad
}

need_one() {
  [ -n "$DRY" ] || [ -s "$D/$1" ] || { echo "missing $D/$1" >&2; return 1; }
}

clean_logs() {
  local bad
  bad=$(grep -rl 'Traceback' "$D" --include='*.txt' 2>/dev/null)
  [ -z "$bad" ] || { echo "errors in: $bad" >&2; return 1; }
}

run_md() {
  local head dirty
  head=$(git -C "$REPO" rev-parse --short HEAD)
  dirty=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l)
  {
    echo "# $1${CLIPFLAG:+ (score clip on)}${HOLDOUT:+ (held out: $HOLDOUT)}"
    echo
    echo "- Step: \`$1\` of \`reproduce.sh\`, second-stage clip: $CLIP."
    echo "- Code: onset-gain $head$([ "$dirty" -gt 0 ] && echo " plus $dirty uncommitted files," \
         "diff sha1 $(git -C "$REPO" diff | sha1sum | cut -c1-12)"); reproduce.sh sha1" \
         "$(sha1sum "$SELF" | cut -c1-12)."
    echo "- Started $2, finished $(date '+%F %T')."
    echo "- Threads: OMP, OpenBLAS and MKL as listed; inner C search SLOT_THREADS=${SLOT:-3}."
    echo "- Test runs: $([ "$HOLDOUT" = test ] && echo 'scored (unblinding)' || echo 'not read')."
    echo "- Commands (in the repository root, python -W ignore; threads, then arguments):"
    echo
    echo '```'
    cat "$CMDS"
    echo '```'
  } > "$D/RUN.md"
  rm -f "$CMDS"
}

clipped() { grep -Eq "^$1[[:space:]]+(clip|.* clip)( |$)" <<< "$STEPS"; }

held_step() { [ -n "$HOLDOUT" ] && grep -Eq "^$1[[:space:]]+(.* )?(held|test)( |$)" <<< "$STEPS"; }

reused() { [ -n "$REUSE" ] && awk -v s="$1" '$1 == s {f = 1} END {exit !f}' "$REUSE"; }


main
