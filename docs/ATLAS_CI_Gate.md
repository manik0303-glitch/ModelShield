# RAM++ ATLAS-Mapped CI Gate

The headless gate compares a RAM++ candidate checkpoint with a versioned
`EvaluationSnapshot`, evaluates real pixel-space FGSM and PGD tag-suppression
attacks, and attaches MITRE ATLAS mappings and evidence. It does not certify a
model as secure. Results describe only the configured benchmark, checkpoint,
attack budget, and implementation.

## Requirements and local runs

Use Python 3.11, the project runtime dependencies, RAM++ source, and a compatible
checkpoint. The checked-in configuration explicitly allows the official RAM++
loader because the repository's official checkpoint uses upstream checkpoint
keys; use `candidate.mode=checkpoint` for strict custom candidate checkpoints.
Set the checkpoint explicitly or through `MODELSHIELD_RAM_CANDIDATE_CHECKPOINT`.

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
$env:MODELSHIELD_RAM_CANDIDATE_CHECKPOINT = "ram-plus\pretrained\ram_plus_swin_large_14m.pth"
python -m evaluation.ci_gate --config ci/config/rampp_gate.json --dry-run
python -m evaluation.ci_gate --config ci/config/rampp_gate.json
```

The dry run validates strict configuration keys, the registry, baseline snapshot
and provenance, and benchmark images without loading a model. Its report says
`NOT_RUN`; it is not a security verdict. Full runs write
`ci_out/rampp_gate_evidence.json` and `ci_out/rampp_gate_evidence.md`.
Exit codes are `0` for PASS/WARN (unless `fail_on_warn`), `1` for FAIL, and `2`
for configuration, baseline, mapping, checkpoint, or infrastructure errors.

Pull requests run the model-free contract and dry-run checks on GitHub-hosted
runners. The full model evaluation uses the self-hosted runner only when the
workflow is started manually; pull requests do not automatically run code on
that runner. Dispatch only trusted branches: a manual run executes the selected
branch's code on the self-hosted machine.

Before a manual run, prepare the patched RAM++ source and compatible checkpoint
outside the runner's checkout directory. Set the repository variables
`MODELSHIELD_RAM_PLUS_ROOT` to the absolute installation root containing
`upstream/`, and `MODELSHIELD_RAM_CANDIDATE_CHECKPOINT` to the absolute
checkpoint path. Checkout cleanup would otherwise remove untracked model files.

The checked-in baseline measured 8.33% PGD semantic consistency on a
demonstration fixture of eight identical synthetic images. Their filenames are
not object labels. This baseline is only a smoke test, not a representative
security benchmark; replace it with a reviewed, diverse dataset and baseline
before relying on the gate. The configuration treats that known low score as a warning
(75% warning threshold) rather than an absolute failure, while the existing
baseline-relative semantic drop thresholds still fail security regressions.
Do not lower those regression thresholds to make a candidate pass.

## Baseline governance

Generate a baseline only as a reviewed, deliberate operation. The command
refuses to overwrite existing files unless `--force` is provided:

```powershell
python -m evaluation.ci_gate --config ci/config/rampp_gate.json `
  --candidate-checkpoint ram-plus\pretrained\ram_plus_swin_large_14m.pth `
  --write-baseline
```

Review and commit both `ci/baselines/rampp_baseline_snapshot.json` and
`ci/baselines/rampp_baseline_provenance.json`. Provenance binds the snapshot
hash, benchmark fingerprint, attack parameters, ATLAS release, and checkpoint
hash. Baseline or threshold changes must be reviewed as ordinary version-control
diffs. Never regenerate the baseline automatically in CI.

Validate a frozen baseline without loading a model:

```powershell
python -m evaluation.ci_gate --config ci/config/rampp_gate.json --check-baseline
```

## Reading evidence and adding mappings

The gate verdict is produced by the existing regression engine. The additional
ATLAS section identifies executed test keys, technique IDs, statuses, supporting
metric deltas, and limitations. `NOT_RUN` means no evidence was collected for
that test; legacy random-noise evaluation is explicitly not mapped as adversarial
coverage. Unknown configuration keys and unmapped executed tests are errors.

For a single image, the Streamlit **Create an Adversarial Image** workspace
also displays ATLAS mappings after a successful FGSM or PGD attack, alongside
the clean and adversarial tags. This is an attack mapping, not a CI regression
gate verdict: the UI's tag-flipping attack and the gate's tag-suppression
benchmark use different objectives and settings.

To add coverage, add an immutable `AtlasMapping` in
`evaluation/atlas_mapping.py`, include it in `REQUIRED_TEST_KEYS` when the test
must always be represented, and add focused registry/report tests. Use only a
technique ID verified against the pinned ATLAS release. Do not mark future or
unexecuted techniques as tested.

## Limitations

- The default benchmark contains eight copies of one synthetic image. It is
  only a smoke-test fixture, not a representative robustness evaluation.
- FGSM/PGD coverage uses a deterministic start and the configured L-infinity
  budget; adaptive EOT/BPDA is not implemented.
- Hashes provide content identity, not publisher authenticity.
- ATLAS mappings describe test intent and observed evidence; they are not
  certification, attribution, or proof of exploitability.
- The input-quantization mitigation is listed as `NOT_RUN`.
