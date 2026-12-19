# onset-gain

*How much does a movement-onset detector add beyond the timing of the task?*

EEG and EMG detectors are often reported to anticipate the onset of a movement. In cued or paced tasks, though, when a movement will happen is partly predictable from the task's timing alone: the time since a cue, a start tone or the last movement. onset-gain measures what a detector adds beyond that timing. It fits a timing-only baseline, scores the detector's information gain over that baseline at each lead time before onset, and compares detectors at their actual false-alarm rate against a timing detector and a random detector with the same trigger rate.

> **Status:** the development-set analyses of three public datasets are complete. The held-out test sets have not been opened; they will be scored once, after the analysis plan is pre-registered. The code here reproduces the paper. A general evaluation interface for any detector is the next goal (see [Roadmap](#roadmap)).

## Method

All filters and features are causal, and thresholds are set on training runs only.

- **Timing model** ([`timing.py`](src/onset_gain/timing.py)). A discrete-time hazard model on task-timing variables, with restricted cubic splines.
- **Lead slots** ([`slots.py`](src/onset_gain/slots.py)). Slots of 0.1 s that end u = −1.0, −0.75, −0.5, −0.3, −0.2, −0.1 and 0 s before onset.
- **Information gain ΔI(u)** ([`gain.py`](src/onset_gain/gain.py), [`information_gain.py`](scripts/main/information_gain.py)). Each signal (timing, linear EEG, EMG, EEGNet) gives out-of-fold scores; a second-stage logistic regression combines them with the timing scores, strictly nested, with first-stage scores clipped to its training range. The gain is the held-out log-likelihood difference in bits per trial. A paired contrast of a later and an earlier slot ([`tables.py`](scripts/main/tables.py)) tests whether it grows toward onset.
- **Conditional feature model** ([`conditional.py`](src/onset_gain/conditional.py), [`conditional_gain.py`](scripts/main/conditional_gain.py)). A check on the two-stage gain: the timing logit and all features of a signal in one logistic regression, the feature penalty chosen by inner cross-validation and the feature contribution clipped to its training range.
- **Detection** ([`online.py`](src/onset_gain/online.py), [`detection_curves.py`](scripts/main/detection_curves.py)). Pseudo-online triggers with a 1 s refractory period, thresholds set on training runs for each false-alarm budget (never triggering when none fits), hits no later than onset, detectors compared at their actual false-alarm rate. References: the timing detector and a rate-matched random detector.
- **Checks.** A positive control (EMG on WAY-EEG-GAL), synthetic onset potentials of known amplitude injected into the EEG to find the smallest detectable one ([`inject.py`](src/onset_gain/inject.py)), and a causality test: replacing signals and events after t₀ leaves every output at or before t₀ unchanged ([`test_causality.py`](tests/test_causality.py)).

## Data

Three public datasets, from a tightly cued task to a self-paced one:

| Dataset | Task | Participants | Download | Place it at |
| :-- | :-- | :-: | :-- | :-- |
| WAY-EEG-GAL ([Luciw et al., 2014](https://doi.org/10.1038/sdata.2014.47)) | grasp and lift after an LED cue | 12 | [figshare](https://doi.org/10.6084/m9.figshare.988376) | `raw/WAY-EEG-GAL/P1.zip` … `P12.zip` |
| Thapa et al. ([2025](https://doi.org/10.1038/s41597-025-06039-9)) | reach and grasp, timed freely after a start tone | 23 | [figshare](https://doi.org/10.6084/m9.figshare.28632599) | `raw/Thapa/Freewill_EEG_Reaching_Grasping.zip`, and unzipped into `data/thapa/` |
| Kueper et al. ([Zenodo](https://doi.org/10.5281/zenodo.17940098)) | self-paced unilateral movements | 14 | [Zenodo](https://doi.org/10.5281/zenodo.17940098) | `EEG_dataset.zip` unzipped into `data/kueper/` |

`reproduce.sh` looks for `raw/` and `data/` next to the repository (`../raw`, `../data`); `--raw` and `--data` point elsewhere. It extracts the WAY-EEG-GAL archives itself.

## Reproduce

Requires Python 3.12; the EEGNet steps need a CUDA GPU.

```bash
git clone https://github.com/bkding/onset-gain.git
cd onset-gain
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
bash reproduce.sh --raw ../raw --data ../data --out ../results/reproduce
```

`reproduce.sh` runs every step from the raw archives to the tables and figures of the paper, with thread counts fixed per step. A finished step is skipped on the next run, and each step writes a `RUN.md` with its commands and code version. `--list` prints the steps, `--dry-run` prints the commands, and a step name or pattern (`'main.*'`) runs only those steps. `--clip off` gives the version without second-stage clipping.

The held-out test runs are read only with `--holdout test`, which writes to `<out>/held_test/`. It is meant to run once, after the analysis is frozen.

## Repository layout

```
reproduce.sh            raw archives → all tables and figures; --holdout test scores the test sets
src/onset_gain/         the package: methods, and readers for the three datasets
scripts/prepare/        extraction, events, onset labels, dev/test splits, ocular cleaning
scripts/main/           analyses of the paper, then tables.py and figures.py
scripts/supplementary/  supplementary analyses and tables
tests/                  causality, clipping and held-out path tests
```

Scripts used for all three datasets sit at the top of each `scripts/` folder; the others sit in `way/`, `thapa/` or `kueper/`.

| Figure | Scripts in `scripts/main/` |
| :-- | :-- |
| 1. Window-level AUC | `way/window_auc.py`, `way/window_auc_merge.py`, `thapa/window_auc.py`, `kueper/window_auc.py`, `timing_model.py` |
| 2. Information gain | `information_gain.py` (with injection), `decoder_scores.py`, `decoder_cutoff.py` |
| Gain split: when and which trial | `gain_split.py` |
| 3. Detection | `detection_curves.py` |
| 4. Deconvolution | `way/pseudo_online.py`, `thapa/pseudo_online.py`, `thapa/tone_latency.py`, `way/deconvolution.py`, `thapa/deconvolution.py`, `kernel_amplitude.py`, `measured_amplitude.py` |

## Roadmap

- [x] Timing model, information gain, detection and deconvolution on the development sets of all three datasets
- [x] Full reproduction from the raw archives, rehearsed bit for bit
- [ ] Pre-register the analysis and score the held-out test sets once
- [ ] Paper
- [ ] A general tool: any detector's scores and event times in; information gain over timing and detection at actual false-alarm rates out

## License

BSD 3-Clause, see [`LICENSE`](LICENSE).

## Acknowledgements

Data: M. D. Luciw, E. Jarocka and B. B. Edin, "Multi-channel EEG recordings during 3,936 grasp and lift trials with varying weight and friction," *Scientific Data* 1, 140047 (2014), CC BY 4.0. B. R. Thapa, J. Boggess and J. Bae, "A large electroencephalogram database of freewill reaching and grasping tasks for brain machine interfaces," *Scientific Data* 12 (2025). N. Kueper et al., EEG dataset of unilateral and bilateral movement executions, Zenodo, doi:10.5281/zenodo.17940098.
