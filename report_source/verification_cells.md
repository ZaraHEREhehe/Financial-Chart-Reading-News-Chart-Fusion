# Outstanding verification only — no retraining

The report has two open checks: fresh CPU Run All; inspect the exact final ZIP. No test score, threshold, model selection or training flag should be changed.

## 1. Fresh notebook execution

Use the matching Kaggle environment and only files included with the submission. Attach the normal Part 1 raw/chart/finalization/R4-basket inputs and the single Part 2 submission-input bundle, as listed in README. Accelerator: **None**. Keep every `RUN_*` training/refit switch **False**. Restart the session and **Run All** from the first cell in each notebook, then save both executed notebooks. Part 2 cell 66 must now display its full historical efficiency table and have an execution count.

Run this package preflight in a separate setup cell before Run All; it checks the original pins instead of silently changing them:

```python
import importlib.metadata as md
required = {
    'numpy':'2.1.3', 'pandas':'2.3.3', 'scikit-learn':'1.6.1',
    'matplotlib':'3.10.0', 'Pillow':'13.0.0', 'emoji':'2.15.0',
    'langdetect':'1.0.9', 'langid':'1.1.6', 'ultralytics':'8.4.210'
}
problems = []
for package, expected in required.items():
    try:
        actual = md.version(package)
    except md.PackageNotFoundError:
        actual = 'MISSING'
    if actual != expected:
        problems.append((package, actual, expected))
print('Version mismatches:', problems)
assert not problems, 'Use the supplied requirements, restart, then check again.'
import torch, torchvision
assert torch.__version__.split('+')[0] == '2.11.0'
assert torchvision.__version__.split('+')[0] == '0.26.0'
print('PACKAGE_PREFLIGHT_PASSED — no model trained')
```

After Part 2 Run All, this code checks that the previously unexecuted expanded-table step is populated. It is not a substitute for running the preceding cells:

```python
assert clean_eff_table.shape[0] == 6
assert len(clean_eff_trials) == 36
assert clean_eff_trials['date'].nunique() == 12
assert len(clean_eff_checks) == 12
assert clean_eff_checks.filter(regex='_pass$').all().all()
assert not any([
    RUN_RETRAIN_BASELINES, RUN_BILSTM_TRIALS, RUN_REFIT_MARKET,
    RUN_RECOMPUTE_BOOTSTRAP, RUN_REMEASURE_EFFICIENCY
])
display(clean_eff_table)
print('EFFICIENCY_DISPLAY_VERIFIED — historical timings, no retraining')
```

Do not enable optional training simply to get a clean demo marker. The original training implementations and their additional source inputs must remain available for a grader; optional R4 uses `part1_cnn_R4_6000_inputs.zip`, and optional Y1 uses the original Run C package or its supported extracted directory. Their presence in the exact final ZIP still needs verification.

## 2. Exact final submission ZIP

Name the ZIP `Financial-Chart-Reading-News-Chart-Fusion.zip` using the actual campus IDs. Copy the exact saved baseline files from `supporting_checkpoints/part1/cnn_R4/baselines/` into the same path under your final `checkpoints/` folder if they are missing.

With the supplied NumPy dependency available, run:

```bash
python report_source/verify_submission.py /path/to/Financial-Chart-Reading-News-Chart-Fusion.zip
```

The script writes `submission_verification_results.json`. Any TODO must be resolved against the actual ZIP. Extracted input layouts can be valid, but must be checked with the notebook loader/manifests rather than marked missing solely because a ZIP filename is absent. File presence alone cannot certify all weights' semantics, successful Run All or optional GPU execution.
