# BMEN 519 – Shared-autonomy levels on Ninapro EMG (final, revised)

Joshveer Randhawa and Harvir Nijjar. Code, logs, and coding sheets for "Levels of Shared Autonomy for Upper-Limb Prostheses:
A Decision-Point Framework Tested on Ninapro EMG". Requirements: Python 3.10+, numpy, scipy, scikit-learn, pandas,
matplotlib, openpyxl. Run every command from this folder.

## Three analysis versions (kept separate)
| Folder | What it is |
|---|---|
| `logs/archived/`, `logs/archived_corrected/` | The submitted analysis (archived scoring and whole-recording preprocessing), frozen and rule-corrected policies. The frozen logs are preserved unchanged; the rule-corrected logs were regenerated on 29 Nov after R4 was rescoped (see below). |
| `logs/revised/`, `logs/revised_corrected/` | The analysis in the paper: one event-level endpoint for all policies and the oracle (`harness.SCORING = "v2"`) and preprocessing fitted on training repetitions only (`realdata.PREP = "train_only"`). |
| `logs/reproduction/` | Rerun of the archived configuration at rho = 0.8: all 25 600 trials match the archived log (PAL-3 minus user-only +1.0067 DB2, +0.6073 DB3). |

## Checks that need no raw data (seconds)
    python code/test_scoring.py                                  # endpoint unit tests: wrong force, missed release, minimum time 1.4 s
    python code/kappa_check.py                                   # both agreement statistics of the two-coder pilot (32/56, 2/14)
    python code/figs_real.py --data logs/revised --out out_figs  # Figs. 1-3 (+ fig_data.json with every plotted value)
    python code/compare_corrected.py                             # Table IV (rule-corrected rows), Table V -> out_rev/corrected.json
    python code/ablation_summary.py                              # Table IV decomposition rows, arrival-gate test -> out_rev/ablation_summary.json
    python code/release_summary.py                               # release-window decomposition -> out_rev/release_summary.json
    python code/reproduction_check.py                            # compares logs/reproduction with logs/archived
    python code/kappa_round2.py                                  # round-1 agreement + where coders disagree; adds round 2 once the forms are filled
    mkdir -p out_rev && cp logs/revised/blend_check.json logs/revised/trial_log_real.csv.gz out_rev/
    python code/blend_summary.py                                 # Table S10: blend pooled over one window vs. the leaky belief
    python code/padding_check.py                                 # Table S11: padded trials and PAL-3 results without them

Recompute every statistic of the paper from the shipped revised trial log:

    mkdir -p out_rev && cp logs/revised/trial_log_real.csv.gz logs/revised/quality_checks.csv out_rev/
    python code/analyze_real.py out_rev && python code/extra_real.py out_rev && python code/db6_and_boot.py out_rev
    python code/figs_real.py                                     # with no arguments it reads the newest run (out_rev/ first)

The same three analysis scripts with `out` (after copying `logs/archived/` files to `out/`) recompute the archived statistics.

## Full pipeline (needs the Ninapro files)
Place the files as `ninapro/db2/S#_E2_A1.mat`, `ninapro/db3/DB3_s#/S#_E2_A1.mat`, `ninapro/db6/S#_D#_T1.mat`, then:

    python code/run_real.py                                      # revised, frozen policies -> out_rev/trial_log_real.csv.gz (~8 min)
    python code/run_real.py --corrected                          # revised, rule-corrected   -> out_rev_corrected/
    python code/analyze_real.py out_rev; python code/extra_real.py out_rev; python code/db6_and_boot.py out_rev
    python code/figs_real.py --data out_rev --out out_rev; python code/fig_pca.py out_rev
    python code/rule_audit.py; python code/rule_audit.py --corrected            # Table S5 (revised rows)
    python code/compare_corrected.py; python code/refined_r5.py                 # Tables IV and V
    python code/run_ablation.py; python code/run_release_ablation.py            # decomposition and arrival-gate runs
    python code/ablation_summary.py; python code/release_summary.py
    python code/sens.py                                          # Table S7 (one-at-a-time sensitivity, revised)
    python code/blend_check.py; python code/blend_summary.py     # Table S10 (simple-blend pooling check)
    python code/padding_check.py                                 # Table S11 (padded trials)
    python code/qc_files.py                                      # file manifest and quality checks (Table S1)
    # archived analysis: add --analysis archived to run_real.py, rule_audit.py, compare_corrected.py, refined_r5.py, sens.py
    python code/run_real.py --analysis archived --only-rho08 --out out_repro && python code/reproduction_check.py

## Databases used (names and links)
| Database | Link | What was used | Paper to cite |
|---|---|---|---|
| Ninapro DB2 | https://ninapro.hevs.ch/instructions/DB2.html | Participants S1–S10, exercise C (`S#_E2_A1.mat`), intact limb | Atzori et al., *Sci. Data*, 2014, doi: 10.1038/sdata.2014.53 |
| Ninapro DB3 | https://ninapro.hevs.ch/instructions/DB3.html | Participants s2–s11, exercise C; s1 excluded before analysis (3 task grasps missing), transradial amputees | Atzori et al., *Sci. Data*, 2014, doi: 10.1038/sdata.2014.53 |
| Ninapro DB6 | https://ninapro.hevs.ch/instructions/DB6.html | Participants S1–S5, first session of day 4 and day 5 (`S#_D4_T1.mat`, `S#_D5_T1.mat`), drift test only | Palermo et al., *Proc. ICORR*, 2017, doi: 10.1109/ICORR.2017.8009405 |

Files come from https://ninapro.hevs.ch after registration (downloaded November 2026) and are not redistributed here. `logs/archived/file_manifest_qc.csv`
  lists every file with size and SHA-256 checksum.

## What changed in the revision (code)
- `harness.py`: `SCORING = "v2"` – success needs the intended grasp AND force, no opening in the 1.0 s hold, and opening within the
  1.2 s release window; T = closure latency + 1.0 s hold + release latency (oracle and minimum 1.4 s); failures T = 6.0 s.
  `SCORING = "frozen"` reproduces the archived scoring. Authority tags: PAL-1 `UuuU` (u = U*), PAL-3 `BAAB`, fallback `UBBB`.
  `ARRIVAL_OFFSET` and level `PAL2G` (PAL-2 + arrival gate) for the arrival-gate test. `RELEASE_WINDOW_FAILS` for the decomposition.
- `realdata.py`: `PREP = "train_only"` fits the channel mask and amplitude scale on training repetitions and applies them to
  held-out repetitions, shifted copies, and the other DB6 day (DB6 mask from day-4 training repetitions in both conditions).
  The 20–450 Hz band-pass is zero-phase (sosfiltfilt) and offline.
- `db6_and_boot.py`: a crossover that is not observed in rho = 0.5–1.0 is reported as unobserved (the archived code returned 0.5).
- `figs_real.py`: takes `--data`/`--out`, prefers fresh output, adds the oracle to Figs. 2 and 3, writes `fig_data.json`.
- `rule_audit.py`: adds an authority-tag check; R2 and R6 are not testable in the replay.

## Changes after the instructor's comments on the interim report (29 Nov 2026)
- Simple blend: `harness.BLEND_POOL = "logb"` (revised analysis) pools the decoder's leaky belief with the recognizer, as PAL-1/2 do;
  `"window"` reproduces the archived blend, which pooled the posterior of the single firing window. `blend_check.py` runs both.
- R4 (rule-corrected policies and the audit) applies only to closures whose grasp the machine selects or co-selects (selection B or A);
  PAL-1 (selection U*) is outside its scope. Only the rule-corrected runs and the audits changed; frozen policies are untouched.
- `realdata.py` records `padded` and `n_pad` per trial (plateau windows repeated to fill short segments); `run_real.py` logs them.
- `freeze/PAL_models_code.zip`: the simulation-stage package written on 18 Nov 2026 at 19:09 CST, before any Ninapro file was
  downloaded (first folder created 23:39 that day). Its `harness.py` is identical to `code/harness_frozen_v1.py`
  (SHA-256 f98764c4e6eb6c6afda2434813c49f5b91a2be7337c3d1af0fa4fa52ad91ced4; see `freeze/SHA256SUMS.txt`).

## Classification (two-coder pilot)
`classification/coder1.tsv` – Coder 1 (J. Randhawa). `classification/coder2_sheet.xlsx` – Coder 2 (H. Nijjar), coded without seeing
Coder 1's codes; ChatGPT was used only to lay out the sheet. `classification/codebook_and_form.xlsx` – blank form for a second round.
`kappa.json` – agreement statistics (`python code/kappa_check.py` recomputes them).
`classification/round2/coder1_round2_blank.xlsx`, `coder2_round2_blank.xlsx` – blind second-round forms (observable Q1–Q5, page and
quotation required, systems in a different shuffled order for each coder). Each coder fills their own form without opening round 1,
saves it as `coder1_round2.xlsx` / `coder2_round2.xlsx` in the same folder, and `python code/kappa_round2.py` then reports both
rounds, each coder's round-1 versus round-2 consistency, and the code pairs on which the coders disagree (`kappa_rounds.json`).

## Not in this archive
Course harness v1.1 (hidden-shift requirement) – see Appendix C of the supplement.

## AI tools (chatbot, model, version)
- Claude (Anthropic), used through claude.ai in November and December 2026: Claude Opus 5.5 (`claude-opus-5-5`) and, for the
  final checks of 3 December 2026, Claude Fable 5.2 (`claude-fable-5-2`). It drafted and revised the text and wrote and ran the
  code in this archive.
- ChatGPT (OpenAI): used only to lay out the classification coding sheet; no AI tool chose a code.
- The prompts, the outputs used, the revisions, and the checks are in Appendix A of the supplement.
