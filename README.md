# 🛡️ ModelShield: Adaptive Red-Team Mission Lab

ModelShield is an AI security testing and adversarial robustness evaluation platform. It automates adversarial red-teaming for machine learning vision models, moving beyond fixed attack scripts by introducing an **Adaptive Decision Engine**, a **Preflight Integrity Validator**, an interactive TryHackMe-inspired **Adaptive Red-Team Mission Lab**, and an **Evidence-Grounded AI Copilot**.

RAM++ is the primary model and dataset path. CIFAR-10/RobustBench remains an explicitly isolated legacy workflow and is not used as a fallback for RAM++.

---

## 🏛️ System Architecture

```text
                               +-------------------------------------+
                               |   ModelShield Streamlit Dashboard   |
                               |  - Test Your Own Image              |
                               |  - Create Adversarial Image         |
                               |  - Test CIFAR-10 Dataset            |
                               |  - 🛡️ Defense Verification Lab     |
                               |  - ⚔️ Adaptive Red-Team Mission Lab |
                               +------------------+------------------+
                                                  |
                                                  v
                               +-------------------------------------+
                               |      Red-Team Orchestrator          |
                               |        (orchestrator/engine.py)     |
                               +------------------+------------------+
                                                  |
           +-----------------------+--------------+-----------------------+
           |                       |                                      |
           v                       v                                      v
+---------------------+ +----------------------+        +----------------------+
| Preflight Validator | |   Adaptive Decision  |        | Investigation Copilot|
| - Dimensions & dims | |         Policy       |        | - Mission briefing   |
| - Pixel ranges [0,1]| | - Escalation rules   |        | - Decision explainer |
| - Finite check      | | - Budget enforcement |        | - Grounded Q&A       |
+---------------------+ +----------------------+        +----------------------+
           |                       |                                      |
           +-----------------------+--------------------------------------+
                                   |
                                   v
+----------------------------------------------------------------------------------+
|                              Core Evaluation Engine                              |
|  - Fast Gradient Sign Method (FGSM, attacks/fgsm.py)                             |
|  - Projected Gradient Descent (PGD, attacks/pgd.py)                              |
|  - Defense Evaluation (Input Quantization, defenses/defense_methods.py)          |
|  - Trust & Integrity Checks (evaluation/trust_checks.py, trust_flag.py)          |
+----------------------------------------------------------------------------------+
```

---

## 🚀 Key Features

### 1. Independent Workspace Architecture (`app.py`)
All 5 workspaces in ModelShield are completely independent, mutually exclusive top-level routes:
- **`Test Your Own Image`**: Classify arbitrary user images and inspect confidence distributions.
- **`Create an Adversarial Image`**: Synthesize single-instance FGSM/PGD perturbations and inspect noise.
- **`Test CIFAR-10 Dataset`**: Multi-sample batch evaluation with worst-case attack analysis.
- **`🛡️ Defense Verification Lab`**: Independent workspace for empirical defense experimentation (input quantization levels, clean accuracy vs. adversarial recovery trade-offs).
- **`⚔️ Adaptive Red-Team Mission Lab`**: Independent gamified AI security investigation workspace inspired by TryHackMe.

### 2. Adaptive Red-Team Mission Lab (`orchestrator/ui.py`)
An interactive cybersecurity investigation experience:
- **Mission Briefing:** Operational directive, target asset profile (`Carmon2019Unlabeled`), $L_\infty$ perturbation envelope, quota meters, and prominent launch action.
- **Clickable Investigation Map:** Interactive checkpoint nodes (`01 RECON` → `02 BASELINE` → `03 FGSM PROBE` → `04 PGD ESCALATION` → `05 DEFENSE VERIFICATION` → `06 DEBRIEF`). Selecting any checkpoint opens its deep technical dossier.
- **Technical Stage Dossier:** Exact parameters applied, measured metrics, latency, trust checks, and the exact policy condition that triggered the next step.
- **Adaptive Policy Decision Console:** Monospace terminal displaying the audit feed of backend decisions, triggering thresholds, and remaining budget.
- **Mission Milestones & Discoveries:** Real discoveries unlocked strictly when confirmed by empirical measurements:
  - 🎯 *Milestone: Clean Reference Anchored*
  - 💥 *Discovery: First-Order Gradient Leakage Observed*
  - ⚡ *Discovery: Iterative Non-Linear Boundary Exploitation Confirmed*
  - 🛡️ *Discovery: Perturbation Envelope Compliant*
  - 🔒 *Discovery: Defensive Mitigation via Spatial Discretization*
  - 🏁 *Milestone: Mission Protocol Debriefed*
- **Interactive Evidence & Prediction Inspector:** Inspects per-instance classifications (Ground Truth, Clean Pred, FGSM Pred, PGD Pred) and identifies which samples were flipped by the adversarial attack.
- **Mission History & Replay:** Revisit and audit previous mission runs from `results/runs/*.json` with timeline replay.
- **Final Technical Debrief & Defense Lab Handoff:** Executive security verdict, verified findings, scientific limitations, and a direct handoff callout to the independent Defense Verification Lab.

### 3. Adaptive Decision Policy (`orchestrator/policy.py`)
Autonomous, evidence-driven decision layer:
- **Preflight Check:** Validates input tensor dimensions `(N, C, H, W)`, bounds `[0, 1]`, and finite model outputs. Halts with `HALT_INTEGRITY_FAILURE` if checks fail.
- **Clean Baseline:** Benchmark non-adversarial accuracy and prediction distribution.
- **FGSM Probe:** Evaluates single-step linear loss gradient sensitivity.
- **PGD Escalation:** When FGSM reveals a measurable vulnerability (Attack Success Rate $\ge 15\%$), the engine automatically escalates to multi-step iterative PGD to evaluate non-linear gradient robustness.
- **Defense Verification:** Tests whether input quantization mitigates observed vulnerabilities without destroying clean accuracy.
- **Deterministic Budget Enforcement:** Strictly decrements and respects a user-configured evaluation budget ($N$ steps), stopping cleanly with full audit records when the budget is reached.

### 4. Interactive AI Red-Team Copilot (`orchestrator/copilot.py`)
An interactive technical assistant grounded in real run measurements:
- **Mission Briefing:** Explains threat model, scope, capabilities, and scientific boundaries.
- **Decision Explainer:** Explains why each attack or defense was triggered, citing exact numerical evidence.
- **Mathematical Clarifications:** Clearly explains the difference between **Adversarial Accuracy** (overall accuracy on adversarial images) and **Attack Success Rate (ASR)** (percentage of *initially correct* images that were fooled by perturbation).
- **Scientific Honesty:** Transparently flags when data is missing and highlights what attack vectors remain untested (AutoAttack, C&W L2, black-box decision attacks, patch attacks).

---

### 5. AI Model Runtime Monitoring (`monitoring/`)
Observes the deployed RAM++ model for unusual operational or behavioural change (workspace: **`Runtime Monitoring`**).
- **Telemetry:** `monitoring/instrument.py::monitored_predict` wraps `predict_multilabel` and records latency, errors, predicted tags, mean confidence and input statistics. It never alters predictions and telemetry failures never break inference. Currently wired into **Test Your Own Image**.
- **Operational signals:** latency p50/p95, error rate, request volume (spike/drop vs. baseline rate), availability gap.
- **Drift signals:** tag-distribution Jensen-Shannon divergence, shift in tags per image, and input brightness/contrast shift, each compared against a baseline learned from the first `baseline_size` successful requests.
- **Alerts:** configurable thresholds (`MonitorConfig`), per-signal cooldown, JSONL audit log at `results/monitoring/alerts.jsonl`.
- **Incident Response hand-off:** alerts at severities in `forward_severities` (default `high`, `critical`) are appended to `results/monitoring/incident_queue.jsonl` with `status: needs_triage`. Drift alerts are explicitly labelled as signals to triage, **not proof of an attack**.
- **Demo mode:** clearly-labelled synthetic traffic (stable or drifting) uses a separate in-memory monitor and is not forwarded to incident response. Live metrics exclude previously recorded demo events. Existing records are preserved; historical alerts without traffic provenance are excluded from the live alert view, and the historical incident queue may still contain demo-origin alerts.
- **Limits:** input shift is measured against the model's own early traffic, not an external reference dataset; state is stored per process and on local disk.
- **Tests:** `python -m pytest tests/test_runtime_monitoring.py`

---

## 🔬 Scientific Limitations & Threat Model

1. **Threat Model:** $L_\infty$ norm-bounded adversarial perturbations with configurable budget $\epsilon$ (default $\epsilon = 8/255 \approx 0.0314$).
2. **Robustness Scope:** Passing FGSM and PGD demonstrates resistance to first-order gradient attacks under the tested perturbation budget. It does **not** certify complete security against adaptive attackers, AutoAttack, or decision-based black-box attacks.
3. **No Gradient Masking Assumptions:** The orchestrator does not assume defense validity without verifying loss trends. Input quantization can potentially be bypassed by Backward Pass Differentiable Approximation (BPDA).

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11
- PyTorch & Torchvision
- Streamlit
- RAM++ source and pretrained checkpoint (see RAM++ setup below)

### Install Dependencies
```powershell
pip install -r requirements.txt
```

The primary requirements install RAM++ and the ModelShield dashboard. The legacy
CIFAR-10/RobustBench loader is isolated; install `requirements-cifar.txt` in a
separate environment if you need that path. For a local CIFAR-10 checkpoint, use a ResNet-18
`state_dict`; serialized model objects are not loaded. Explicitly pass
`trust_local_checkpoint=True` only after independently verifying its provenance.

### RAM++ setup on Windows

The RAM++ Mission Lab requires Git, Python 3.11, and an approximately 3 GB
checkpoint download. From the project root, run:

```powershell
.\ram-plus\install.ps1
.\ram-plus\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\ram-plus\.venv\Scripts\python.exe -m streamlit run app.py
```

See [the RAM++ setup guide](ram-plus/README.md) for details.

---

## 🖥️ Running the Application

Launch the unified Streamlit dashboard (includes **Adaptive Red-Team Orchestrator**, **Security Passport & Gateway**, and all evaluation workspaces):
```powershell
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

Protected inference in Security Passport & Gateway requires an uploaded PNG,
JPEG, or WebP image. The gateway authorizes the model; it does not guarantee
that its predicted tags are accurate.

Test Your Own Image accepts a single image, multiple images, or an image ZIP.
Batch inputs are processed individually and recorded as live monitoring
requests; failed images are reported separately. ZIP archives are inspected
without extracting them, with a limit of 100 images and 20 MB per image.
Runtime Monitoring also accepts a single image or image ZIP directly in Live requests mode.
Each inference contributes one real request to the live baseline and metrics;
demo traffic remains separate. These metrics do not establish prediction accuracy.

The dashboard uses a dark mission-control layout. Select a workspace in the
sidebar to see its inputs and results; tables scroll to show all result rows.
After updating UI modules or the Streamlit theme configuration, restart the
server if the browser still shows an old version or an import error.

The Gradient Masking Lab defaults to the real RAM++ model and requires the
checkpoint and upstream code from the RAM++ setup above. For an offline
demonstration, explicitly select **Fast Diagnostic Simulation (Offline Mock)**
in its sidebar; its results do not describe the real RAM++ model. If no images
are uploaded, the lab uses the installed upstream demo images. If those are
unavailable, upload images; it does not substitute synthetic inputs.

Gradient-masking reports are heuristic, not proof of robustness or of masking.
All attack comparisons in a report are measured on its capped diagnostic batch,
using the same clean-correct eligibility rule. Skipped checks make an otherwise
clean report inconclusive. Gradient magnitudes depend on the loss scale and
small batches can produce noisy rates. In the multi-label simulation, the
detector uses the quantized model's clean predictions as reference labels, not
ground truth; its random-start PGD is separate from the simulation's
non-random-start attack measurements. The loss ray extends to 1.5 times the
attack epsilon for visualization; points beyond epsilon are outside the
attack budget.

The Dataset Tagging Robustness workspace requires an explicit multi-label
annotated dataset loaded via `TaggedImageDataset` (`annotations.json` + image
directory) and has no synthetic random-noise fallback. JSON must map image
filenames to lists of RAM++ vocabulary tags, for example
`{"sample.jpg": ["dog", "grass"]}`. Every unlisted vocabulary tag is treated as
absent, so exact-match accuracy is meaningful only if annotations are accurate
and exhaustive across the vocabulary. The user must confirm this; the software
cannot independently verify annotation truth or completeness.

The RAM++ regression workspace defaults to a local image directory and also
accepts uploaded image archives. Baseline and candidate checkpoints can be
selected by local server path, avoiding the upload size limit. The installer-pinned
official checkpoint uses the same initialized legacy reweight scale as upstream;
other checkpoint weights remain subject to strict compatibility checks. Changing
selections does not update the displayed result until the gate runs again.
The optional legacy CIFAR-10 image benchmark
(`data/ram_benchmark/`) requires the official CIFAR-10
`data/cifar-10-batches-py/data_batch_1`, checked against
torchvision's published MD5 before loading. Persisted image pixels and metadata
are checked against that batch; a self-declared manifest alone is not proof of
origin. The batch must remain available for verification. Existing unverified
images are preserved and are not used as the standard benchmark. The eight
images provide only a class-synonym smoke check, not full multi-label accuracy.
RAM++ regression evaluation does not run gradient-masking diagnostics
and reports them as `NOT_RUN`; the gate warns rather than treating that check
as passed. Its seeded random sign perturbation is **not an adversarial attack**:
tag agreement and retention measure noise stability, not attack robustness or
accuracy. Clean-only runs omit unmeasured stability scores, and empty tag sets
do not count as perfect stability. Retention averages only over images with
clean tags; Jaccard averages over images with a nonempty clean/noisy union.
Snapshots record both sample counts. New snapshots include ordered image-content
fingerprints and perturbation provenance; re-evaluate older snapshots when
these are missing. Actual RAM++ FGSM/PGD attacks are available in the separate
attack and dataset robustness workspaces.

Regression self-comparisons and simulated tag-drop candidates are controlled
demonstrations, not independent trained candidate models. New snapshots retain
their demonstration provenance, and gate results and exports warn about it.
Older snapshots without model-output provenance cannot establish whether a
demonstration was used. Reusing a saved baseline snapshot requires a separately
loaded candidate: a snapshot does not contain the original model. Provenance
metadata describes the evaluation path; it does not independently verify the
identity or training of an arbitrary model or uploaded snapshot.

Gateway strict mode is opt-in: set `MODELSHIELD_STRICT_GATEWAY=1` to deny
unregistered checkpoints. Registered checkpoints must pass admission regardless
of this setting; issuing a passport requires valid checkpoint-bound evidence.
The shared RAM++ model is reloaded when the configured checkpoint path, size,
or modification time changes. Restart ModelShield after changing the RAM++
source directory, since its Python modules are loaded at process startup.

---

## 🧪 Running the Test Suites

### 1. Orchestrator & Copilot Unit Tests
Runs the test suite for preflight integrity, adaptive decision policy, budget exhaustion, full engine execution, defense quantization, and copilot inquiries:
```powershell
python -m unittest tests/test_orchestrator.py
```

### 2. Teammate Trust Checks & Flag Regression Tests
```powershell
python -m evaluation.test_trust_checks
python -m evaluation.test_trust_flag
python checksetup.py
```

---

## 📂 Repository Structure

```text
ModelShield/
├── app.py                         # Streamlit dashboard entry point (5 independent workspaces)
├── config.py                      # Global evaluation configuration
├── requirements.txt               # RAM++ runtime dependencies
├── requirements-cifar.txt         # Optional isolated legacy CIFAR dependencies
├── attacks/
│   ├── fgsm.py                    # Fast Gradient Sign Method implementation
│   ├── pgd.py                     # Projected Gradient Descent implementation
│   └── ensemble.py                # Multi-attack ensemble evaluation
├── defenses/
│   └── defense_methods.py         # Identity & input quantization defenses
├── evaluation/
│   ├── defense_evaluation.py      # Defense comparison and attack success rate calculation
│   ├── metrics.py                 # Clean accuracy evaluation
│   ├── trust_checks.py            # Perturbation, pixel range, and output finite checks
│   ├── trust_flag.py              # PASS / WARNING / FAIL classification
│   ├── test_trust_checks.py       # Trust checks unit test
│   └── test_trust_flag.py         # Trust flag unit test
├── model/
│   ├── dataset.py                 # RAM++ tagged-data loader; explicit CIFAR helper
│   ├── load_model.py              # RAM++ primary loader and isolated CIFAR loader
│   ├── test_fgsm.py               # FGSM evaluation test
│   ├── test_pgd.py                # PGD evaluation test
│   └── test_model.py              # Model inference test
├── orchestrator/
│   ├── __init__.py                # Package exports
│   ├── types.py                   # Data classes, enums, and schemas
│   ├── preflight.py               # Preflight tensor, pixel, and output validator
│   ├── policy.py                  # Deterministic adaptive decision policy
│   ├── engine.py                  # Orchestrator coordinator & audit persistence
│   ├── copilot.py                 # Grounded AI investigation copilot
│   ├── ui.py                      # Adaptive Red-Team Mission Lab UI
│   └── api.py                     # Optional FastAPI REST endpoints
└── tests/
    ├── __init__.py                # Tests package
    └── test_orchestrator.py       # Full unit test suite (12 tests)
```

## ATLAS-Mapped RAM++ CI Gate

The RAM++ gate reports MITRE ATLAS mappings for adversarial evaluations, and
the image attack workspace shows mappings after an attack. The checked-in gate
baseline uses a synthetic smoke-test fixture; see
[docs/ATLAS_CI_Gate.md](docs/ATLAS_CI_Gate.md) for limitations and setup.
