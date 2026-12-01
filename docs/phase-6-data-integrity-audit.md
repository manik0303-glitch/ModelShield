# Phase 6: RAM++ data integrity audit

Date: 30 November 2026

## Findings

The inspected production RAM++ baseline path calls the loaded model's
`generate_tag(..., return_scores=True)` and returns its tags and scores.
No fabricated prediction fallback was found in that path. This is a source
inspection finding, not proof that predicted tags are correct or that a local
checkpoint has authentic upstream provenance.

Synthetic operations remain intentionally available:

- Offline diagnostic models and unit-test fixtures use generated tensors.
- Regression perturbations use seeded random sign noise; these measure noise
  stability, not adversarial robustness.
- Explicit simulated tag-drop candidates modify outputs for demonstration.
- Candidate loading uses a zero tensor to verify a forward pass; that input
  is not a dataset measurement.

Uploaded or local images feed real evaluation. The dataset robustness path
requires annotations and does not substitute random images. Predicted baseline
tags are reference outputs, not ground truth. Missing or skipped checks must
remain unmeasured or `NOT_RUN`.

## Continuation fixes

- RAM++ comparison charts omit missing tag-count and latency measurements
  instead of manufacturing zero-valued bars.
- Latency charts label the mean as mean.
- New regression snapshots store the arithmetic mean in `mean_latency_ms`
  and preserve the separate `median_latency_ms` value. Older snapshots may
  contain the median under the mean field; re-evaluate them for comparisons.
- The snapshot test checks reported mean and median against recorded timings.

## Validation limits

Full pytest suite in this continuation: **294 passed, 1 skipped** (65.62s).
Six warnings concern Streamlit's use of a deprecated pandas argument.

The previous interrupted session reported a successful comparison with
upstream RAM++ inference on one image. That comparison was not repeated in
this continuation. Unit tests use controlled fixtures and cannot establish
real-model correctness, checkpoint authenticity, or dataset annotation truth.
