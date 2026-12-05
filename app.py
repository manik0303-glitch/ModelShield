import streamlit as st
import torch
import io
import hashlib
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from PIL import Image
import os
import json
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px

from ui.theme import (
    apply_theme,
    topbar,
    workspace_header,
    sidebar_header,
    sidebar_extra_link,
    team_switcher,
    render_table,
    render_bar_chart,
    render_line_chart,
    render_plotly,
)
from ui.attack_replay import REPLAY_COLORMAP, perturbation_heatmap, replay_charts
from config import get_ram_plus_config, get_ram_plus_model_identity, get_ram_plus_paths
from model.load_model import (
    ModelConfigurationError,
    load_cifar10_model,
    load_ram_plus_mock_model,
    load_ram_plus_model,
)
from model.dataset import TaggedImageDataset
from attacks.ensemble import evaluate_attack_ensemble
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from evaluation.atlas_mapping import ATLAS_RELEASE, get_mapping
from evaluation.trust_checks import (
    check_perturbation_budget,
    check_pixel_range,
    check_prediction_outputs,
    check_metric_consistency,
)
from evaluation.trust_flag import generate_trust_flag
from evaluation.gradient_masking import analyze_gradient_masking
from evaluation.masking_simulation import run_masking_simulation, _HardQuantizedPipeline
from evaluation.prediction_utils import predict_multilabel, is_correct_multilabel, is_fooled_multilabel
from evaluation.defense_evaluation import evaluate_defense
from monitoring.dashboard import render_runtime_monitoring
from monitoring.instrument import monitored_predict
from datetime import datetime, timezone
from evaluation.regression_gate import (
    GateVerdict,
    MetricStatus,
    MetricDirection,
    EvaluationMetadata,
    EvaluationSnapshot,
    RegressionThresholds,
    MetricDelta,
    RegressionGateResult,
    evaluate_regression_gate,
    model_provenance_warnings,
    export_gate_report_json,
    export_gate_report_markdown,
    validate_snapshot_integrity,
)
from model.checkpoint_loader import (
    SupportedArchitecture,
    load_checkpoint_safely,
    load_baseline_model,
    infer_architecture_from_state_dict,
    clean_state_dict,
)
from evaluation.live_eval import (
    evaluate_model_live,
    is_snapshot_compatible_with_config,
    run_live_regression_pipeline,
    load_cifar10_samples,
)
from model.ram_loader import (
    load_ram_model,
    load_ram_original_model,
    load_ram_candidate_model,
    DEFAULT_RAM_CHECKPOINT,
)
from evaluation.ram_eval import (
    SimulatedDegradedRAMWrapper,
    ensure_benchmark_dataset,
    load_dataset_images,
    evaluate_ram_model_live,
    run_live_ram_regression_pipeline,
    verify_benchmark_directory,
)
from evaluation.ram_gate_visuals import (
    inject_cyber_lab_css,
    render_model_identity_panels,
    render_execution_pipeline,
    render_security_verdict_panel,
    render_comparative_analytics,
    render_tag_impact_and_forensics,
)
from blue_team.semantic_firewall.ui import render_semantic_firewall_workspace
from ui import workspace_kit as kit
from ui.adversarial_workspace import render_adversarial_workspace
from ui.probe_workspace import render_probe_workspace
from ui.tagging_workspace import render_tagging_workspace



# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="ModelShield · RAM++",
    page_icon="🛡️",
    layout="wide",
)

# -------------------- MODEL & DATA CACHING --------------------
@st.cache_resource(max_entries=1)
def _get_model_cached(model_identity):
    model, device, tag_list, class_threshold, transform = load_ram_plus_model()
    model.eval()
    return model, device, tag_list, class_threshold, transform


def get_model():
    from blue_team.enforcement import enforce_checkpoint_admission

    try:
        model_identity = get_ram_plus_model_identity(get_ram_plus_config())
    except FileNotFoundError as exc:
        raise ModelConfigurationError(f"RAM++ configuration is unavailable: {exc}") from exc
    enforce_checkpoint_admission(
        get_ram_plus_paths()["checkpoint_path"],
        operation="app_get_model",
    )
    return _get_model_cached(model_identity)


get_model.clear = _get_model_cached.clear


def get_model_or_stop():
    try:
        return get_model()
    except ModelConfigurationError as exc:
        st.error(
            f"{exc}\n\nRun `.\\ram-plus\\install.ps1` from the project root, "
            "or configure a verified checkpoint. In Gradient Masking Lab, you can "
            "also explicitly select Fast Diagnostic Simulation (Offline Mock)."
        )
        st.stop()


def image_tensor_from_pil(pil_image, transform):
    rgb = pil_image.convert("RGB")
    tensor = transform(rgb).unsqueeze(0)
    resized_preview = rgb.resize((384, 384))
    return resized_preview, tensor


def tensor_to_display(tensor):
    # Unnormalize [0, 1] approximately for viewing
    img = tensor.detach().cpu()[0].permute(1, 2, 0).clamp(0, 1).numpy()
    return img


def render_simulation_proof_cards(placeholder, cards):
    styles = {
        "PENDING": ("gray", "PENDING"),
        "RUNNING": ("blue", "RUNNING"),
        "PASS": ("green", "PASS"),
        "FAIL": ("red", "FAIL"),
        "INCONCLUSIVE": ("orange", "INCONCLUSIVE"),
    }
    with placeholder.container():
        for start in range(0, len(cards), 3):
            columns = st.columns(3)
            for column, card in zip(columns, cards[start:start + 3]):
                color, label = styles.get(card["status"], ("gray", "UNKNOWN"))
                with column:
                    with st.container(border=True):
                        st.markdown(f"**{card['title']}**")
                        st.markdown(f":{color}[**{label}**]")
                        st.caption(card["details"])


def render_attack_replay(placeholder, replay, step, sample_index, clean_images, clean_tags, tags, epsilon):
    with placeholder.container():
        st.markdown(f"**Recorded step {step}**")
        columns = st.columns(2)
        original = clean_images[sample_index]
        for column, attack, title in zip(columns, ("pgd", "bpda"), ("Standard PGD", "BPDA PGD")):
            frame = replay[attack][step]
            image = frame["images"][sample_index]
            predictions = frame["predictions"][sample_index].tolist()
            added = [tags[i] for i, value in enumerate(predictions) if value and not clean_tags[i]]
            removed = [tags[i] for i, value in enumerate(predictions) if not value and clean_tags[i]]
            heatmap, max_deviation = perturbation_heatmap(image, original, epsilon)
            norms = frame["gradient_norms"]
            with column:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    image_col, noise_col = st.columns(2)
                    with image_col:
                        st.image(image.permute(1, 2, 0).numpy(), caption="Recorded attack image")
                    with noise_col:
                        if not np.isfinite(max_deviation):
                            st.error("Perturbation contains non-finite values.")
                        elif heatmap is None:
                            st.info("No perturbation measured. All pixel changes are zero.")
                        else:
                            st.image(heatmap, caption="Perturbation relative to budget")
                    st.caption(f"L-infinity deviation: {max_deviation:.6g} / budget {epsilon:.6g}")
                    if not np.isfinite(max_deviation) or max_deviation > epsilon + 1e-6:
                        st.error("This recorded step failed the perturbation budget check.")
                    if norms is None:
                        st.caption("Gradient for the next update: not measured (final step).")
                    else:
                        st.caption(f"Gradient L2 for next update: {norms[sample_index]:.3e}")
                    st.write(f"Tags added: {', '.join(added) if added else 'None'}")
                    st.write(f"Tags removed: {', '.join(removed) if removed else 'None'}")


def run_probe_inference(image, *, source="test_own_image"):
    """Run the single-image RAM++ probe and return UI-ready score data."""
    import time as _time

    from blue_team.enforcement import enforce_checkpoint_admission

    enforce_checkpoint_admission(
        get_ram_plus_paths()["checkpoint_path"],
        operation="streamlit_test_own_image",
    )
    model, device, tag_list, class_threshold, transform = get_model()
    _, image_tensor = image_tensor_from_pil(image, transform)

    started = _time.perf_counter()
    logits, pred_binary = monitored_predict(
        model, image_tensor, class_threshold, device, tag_list,
        predict_fn=predict_multilabel,
        source=source,
    )
    latency_ms = (_time.perf_counter() - started) * 1000.0

    scores = logits.sigmoid()[0].cpu().numpy().astype(float)
    pred_idx = (pred_binary[0] == 1).nonzero(as_tuple=True)[0].cpu().numpy()
    if torch.is_tensor(class_threshold):
        thresholds = class_threshold.detach().cpu().numpy().astype(float)
    else:
        thresholds = np.full(len(tag_list), float(class_threshold), dtype=float)

    return {
        "scores": scores,
        "pred_idx": pred_idx,
        "tags": list(tag_list),
        "thresholds": thresholds,
        "device": str(device),
        "latency_ms": latency_ms,
    }


def run_rampp_tagging(image):
    """Run RAM++ on a single image and return the raw tag response."""
    import time as _time

    from blue_team.enforcement import enforce_checkpoint_admission
    from model.ram_loader import load_ram_model
    from ram import inference

    enforce_checkpoint_admission(
        get_ram_plus_paths()["checkpoint_path"],
        operation="streamlit_rampp_tagging",
    )
    started = _time.perf_counter()
    model, preprocess, device = load_ram_model()
    tensor = preprocess(image).unsqueeze(0).to(device)
    tags_en, tags_cn = inference.inference_ram(tensor, model)
    latency_ms = (_time.perf_counter() - started) * 1000.0

    return {
        "tags_en": tags_en,
        "tags_cn": tags_cn,
        "device": str(device),
        "latency_ms": latency_ms,
    }


def run_adversarial_image(image, attack_type, epsilon_pixels, pgd_steps):
    """Generate one multi-label adversarial example and return the tag diff."""
    import time as _time

    model, device, tag_list, class_threshold, transform = get_model()
    resized_image, image_tensor_cpu = image_tensor_from_pil(image, transform)
    epsilon = epsilon_pixels / 255.0

    started = _time.perf_counter()
    image_tensor = image_tensor_cpu.to(device)
    logits_clean, pred_clean_bin = predict_multilabel(
        model, image_tensor, threshold=class_threshold, device=device
    )
    attack_labels = pred_clean_bin.float()

    if attack_type == "FGSM":
        adv_tensor = fgsm_attack(
            model, image_tensor, attack_labels, epsilon=epsilon, multi_label=True
        )
    else:
        adv_tensor = pgd_attack(
            model, image_tensor, attack_labels, epsilon=epsilon,
            alpha=min(2 / 255, epsilon), steps=pgd_steps, random_start=True, multi_label=True,
        )

    logits_adv, pred_adv_bin = predict_multilabel(
        model, adv_tensor, threshold=class_threshold, device=device
    )
    latency_ms = (_time.perf_counter() - started) * 1000.0

    clean_tags = [tag_list[i] for i in (pred_clean_bin[0] == 1).nonzero(as_tuple=True)[0].cpu().numpy()]
    adv_tags = [tag_list[i] for i in (pred_adv_bin[0] == 1).nonzero(as_tuple=True)[0].cpu().numpy()]

    return {
        "clean_tags": clean_tags,
        "adv_tags": adv_tags,
        "adv_image": tensor_to_display(adv_tensor),
        "resized_image": resized_image,
        "device": str(device),
        "latency_ms": latency_ms,
        "epsilon": epsilon,
        "attack_type": attack_type,
    }



CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


@st.cache_resource
def get_cifar_model():
    model, device = load_cifar10_model()
    model.eval()
    return model, device


@st.cache_data
def get_cifar_dataset(n_examples=32):
    return load_cifar10_samples(n_samples=n_examples, device=torch.device("cpu"))


def snapshot_from_cifar_session(role: str = "Snapshot"):
    """Extracts a serializable EvaluationSnapshot from active CIFAR-10 evaluation session state."""
    if st.session_state.get("cifar_eval_results") is None:
        return None
    results = st.session_state["cifar_eval_results"]
    dataset_epsilon = st.session_state.get("cifar_eval_epsilon")
    dataset_pgd_steps = st.session_state.get("cifar_eval_pgd_steps")
    trust_flag = st.session_state.get("cifar_eval_trust_flag")
    gm = st.session_state.get("gm_diag_results")

    if dataset_epsilon is None or dataset_pgd_steps is None or "total_images" not in results:
        return None

    clean_trust_flag = None
    if trust_flag and isinstance(trust_flag, dict):
        clean_trust_flag = {
            "status": str(trust_flag.get("status", "")),
            "summary": str(trust_flag.get("summary", "")),
            "passed": int(trust_flag.get("passed", 0)),
            "failed": int(trust_flag.get("failed", 0)),
            "total": int(trust_flag.get("total", 0)),
        }

    clean_gm = None
    if gm and isinstance(gm, dict):
        clean_gm = {
            "status": str(gm.get("status", "")),
            "summary": str(gm.get("summary", "")),
            "warning_reasons": list(gm.get("warning_reasons", [])),
        }

    metadata = EvaluationMetadata(
        model_name=f"Carmon2019Unlabeled_{role}",
        dataset_name="CIFAR-10",
        num_samples=int(results["total_images"]),
        epsilon=float(dataset_epsilon),
        alpha=float(min(2 / 255.0, dataset_epsilon)),
        pgd_steps=int(dataset_pgd_steps),
        random_start=True,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    metrics = {
        "clean_accuracy": float(results["clean_accuracy"]),
        "fgsm_accuracy": float(results["fgsm_accuracy"]),
        "pgd_accuracy": float(results["pgd_accuracy"]),
    }
    for _asr_key in (
        "fgsm_attack_success_rate",
        "pgd_attack_success_rate",
        "worst_case_attack_success_rate",
    ):
        if results.get(_asr_key) is not None:
            metrics[_asr_key] = float(results[_asr_key])
    return EvaluationSnapshot(
        metadata=metadata,
        metrics=metrics,
        trust_flag=clean_trust_flag,
        gradient_masking=clean_gm,
    )


def _render_cifar_regression_gate(device: torch.device):
    tab_live, tab_manual = st.tabs([
        "Live Model Evaluation",
        "Snapshot Comparison & JSON Upload",
    ])

    # =========================================================================
    # TAB 1: LIVE MODEL EVALUATION (STAGES 1 - 4)
    # =========================================================================
    with tab_live:
        kit.section_head("01 / Live evaluation", "Live model upload & genuine robustness evaluation", "checkpoint → gate verdict")
        st.write(
            "Upload a new PyTorch model checkpoint (.pt or .pth) to automatically evaluate it on CIFAR-10 "
            "alongside the baseline model. Generates standardized evaluation snapshots and computes "
            "authoritative regression verdicts without requiring manual JSON creation."
        )
        st.caption("Checkpoint uploads must contain a complete weights-only state dictionary.")

        st.markdown("---")
        col_st1, col_st2 = st.columns(2)

        # STAGE 1: SELECT BASELINE
        with col_st1:
            kit.panel_head("Stage 1", "Select baseline model")
            base_option = st.radio(
                "Baseline Model Source",
                [
                    "Carmon2019Unlabeled (Default CIFAR-10 Linf Baseline)",
                    "Reuse Active / Saved Baseline Snapshot",
                    "Upload Custom Baseline Checkpoint (.pt / .pth)",
                ],
                key="cifar_live_base_option",
            )

            baseline_model_loaded = None
            baseline_arch_resolved = SupportedArchitecture.WIDERESNET_28_10_CARMON
            baseline_name_resolved = "Carmon2019Unlabeled"

            if base_option == "Carmon2019Unlabeled (Default CIFAR-10 Linf Baseline)":
                carmon_path = "models/cifar10/Linf/Carmon2019Unlabeled.pt"
                import os
                if os.path.isfile(carmon_path):
                    st.success("✅ Baseline checkpoint found on disk (`Carmon2019Unlabeled.pt`, 38.1M params).")
                else:
                    st.info("ℹ️ Baseline will be loaded via RobustBench / load_model().")
                st.caption("Architecture: WideResNet-28-10 with sub_block1 · Dataset: CIFAR-10")

            elif base_option == "Reuse Active / Saved Baseline Snapshot":
                saved_base = st.session_state.get("gate_cifar_baseline_snapshot") or st.session_state.get("gate_baseline_snapshot")
                if saved_base is not None and getattr(saved_base.metadata, "task_type", "classification") == "classification":
                    st.success(f"✅ Loaded Snapshot: `{saved_base.metadata.model_name}`")
                    st.caption(
                        f"Samples: {saved_base.metadata.num_samples} · ε: {saved_base.metadata.epsilon:.6f} · "
                        f"Clean: {saved_base.metrics.get('clean_accuracy', 0.0):.2f}% · PGD: {saved_base.metrics.get('pgd_accuracy', 0.0):.2f}%"
                    )
                else:
                    st.warning("No classification baseline snapshot saved yet. Evaluate below or run CIFAR-10 evaluation first.")
                    if st.session_state.get("cifar_eval_results") is not None:
                        if st.button("Use Active CIFAR-10 Evaluation as Baseline", key="cifar_live_btn_use_active_base"):
                            snap = snapshot_from_cifar_session(role="Baseline")
                            if snap:
                                st.session_state["gate_cifar_baseline_snapshot"] = snap
                                st.session_state["gate_baseline_snapshot"] = snap
                                st.rerun()

            else:  # Custom baseline checkpoint
                base_upload = st.file_uploader(
                    "Upload Baseline Checkpoint (.pt, .pth)",
                    type=["pt", "pth"],
                    key="cifar_live_custom_base_upload",
                )
                if base_upload is not None:
                    baseline_name_resolved = st.text_input("Baseline Model Name", value=Path(base_upload.name).stem, key="cifar_live_base_name_input")
                    baseline_arch_resolved = st.selectbox(
                        "Baseline Architecture",
                        SupportedArchitecture.ALL,
                        index=0,
                        key="cifar_live_base_arch_select",
                    )
                    try:
                        base_bytes = base_upload.getvalue()
                        baseline_model_loaded, _, base_info = load_checkpoint_safely(
                            io.BytesIO(base_bytes),
                            architecture=baseline_arch_resolved,
                            device=device,
                        )
                        st.success(f"Baseline checkpoint verified: {base_info['total_parameters']:,} parameters.")
                    except Exception as exc:
                        st.error(f"Failed to load baseline checkpoint: {exc}")

        # STAGE 2: UPLOAD CANDIDATE
        with col_st2:
            kit.panel_head("Stage 2", "Upload candidate model")
            cand_upload = st.file_uploader(
                "Upload Candidate PyTorch Checkpoint (.pt, .pth)",
                type=["pt", "pth"],
                key="cifar_live_candidate_upload",
            )

            candidate_model_loaded = None
            candidate_name_resolved = "CandidateModel"
            candidate_arch_resolved = SupportedArchitecture.WIDERESNET_28_10_CARMON

            if cand_upload is not None:
                cand_bytes = cand_upload.getvalue()
                inferred_arch = None
                try:
                    temp_raw = torch.load(io.BytesIO(cand_bytes), map_location="cpu", weights_only=False)
                    if isinstance(temp_raw, dict):
                        csd = clean_state_dict(temp_raw)
                        inferred_arch = infer_architecture_from_state_dict(csd)
                except Exception:
                    pass

                default_idx = 0
                if inferred_arch and inferred_arch in SupportedArchitecture.ALL:
                    default_idx = SupportedArchitecture.ALL.index(inferred_arch)
                    st.info(f"💡 Detected architecture: **{inferred_arch}**")

                candidate_name_resolved = st.text_input(
                    "Candidate Model Name",
                    value=Path(cand_upload.name).stem,
                    key="cifar_live_cand_name_input",
                )

                candidate_arch_resolved = st.selectbox(
                    "Confirm or Select Candidate Architecture",
                    SupportedArchitecture.ALL,
                    index=default_idx,
                    key="cifar_live_cand_arch_select",
                    help="Select the model architecture matching your checkpoint weights.",
                )

                try:
                    candidate_model_loaded, _, cand_info = load_checkpoint_safely(
                        io.BytesIO(cand_bytes),
                        architecture=candidate_arch_resolved,
                        device=device,
                    )
                    st.success(
                        f"✅ Candidate verified: **{cand_info['total_parameters']:,}** parameters. "
                        f"Forward pass validated for CIFAR-10 shape (32×32)."
                    )
                except Exception as exc:
                    candidate_model_loaded = None
                    st.error(f"❌ Candidate verification failed: {exc}")
            else:
                st.info("Upload a candidate PyTorch checkpoint to enable live evaluation.")

        # STAGE 3: CONFIGURE EVALUATION
        st.markdown("---")
        kit.panel_head("Stage 3", "Configure evaluation settings")
        st.caption("Settings will be strictly applied to both Baseline and Candidate models for condition equality.")

        cfg_c1, cfg_c2, cfg_c3, cfg_c4 = st.columns(4)
        with cfg_c1:
            st.selectbox("Dataset", ["CIFAR-10"], index=0, disabled=True, key="cifar_live_dataset_select")
            live_samples = st.selectbox("Sample Count (Images)", [8, 16, 32, 64], index=1, key="cifar_live_samples_select")
        with cfg_c2:
            live_eps_pixels = st.slider("Attack Epsilon (pixels / 255)", 1, 16, 8, key="cifar_live_eps_slider")
            live_epsilon = live_eps_pixels / 255.0
            st.caption(f"ε = {live_epsilon:.6f}")
        with cfg_c3:
            live_pgd_steps = st.slider("PGD Iterations", 1, 20, 10, key="cifar_live_pgd_steps_slider")
        with cfg_c4:
            live_alpha = st.number_input(
                "PGD Step Size (α)",
                min_value=0.001,
                max_value=0.1,
                value=float(min(2 / 255.0, live_epsilon)),
                step=0.001,
                format="%.6f",
                key="cifar_live_alpha_input",
            )

        # STAGE 4: RUN EVALUATION
        st.markdown("---")
        kit.panel_head("Stage 4", "Run live evaluation")

        can_execute_live = candidate_model_loaded is not None or cand_upload is not None

        if st.button("🚀 Evaluate Models & Run Security Gate", type="primary", key="cifar_btn_run_live_eval", disabled=not can_execute_live):
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def update_progress(msg: str, frac: float):
                status_text.text(f"⏳ {msg}")
                progress_bar.progress(min(1.0, max(0.0, frac)))

            try:
                b_model = None
                existing_snap = None

                if base_option == "Reuse Active / Saved Baseline Snapshot":
                    existing_snap = st.session_state.get("gate_cifar_baseline_snapshot") or st.session_state.get("gate_baseline_snapshot")
                    if existing_snap is None:
                        raise ValueError("No baseline snapshot available to reuse.")
                elif base_option == "Upload Custom Baseline Checkpoint (.pt / .pth)":
                    b_model = baseline_model_loaded
                    if b_model is None:
                        raise ValueError("Custom baseline model checkpoint was not loaded successfully.")
                else:
                    update_progress("Loading Carmon2019Unlabeled baseline model...", 0.05)
                    b_model, b_name, b_info = load_baseline_model(device=device)

                c_model = candidate_model_loaded
                if c_model is None and cand_upload is not None:
                    c_model, _, _ = load_checkpoint_safely(
                        io.BytesIO(cand_upload.getvalue()),
                        architecture=candidate_arch_resolved,
                        device=device,
                    )

                if c_model is None:
                    raise ValueError("Candidate model could not be loaded.")

                thresholds = RegressionThresholds(
                    max_clean_accuracy_drop=float(st.session_state.get("cifar_th_m_clean", 2.0)),
                    warn_clean_accuracy_drop=float(st.session_state.get("cifar_th_w_clean", 0.5)),
                    max_pgd_accuracy_drop=float(st.session_state.get("cifar_th_m_pgd", 3.0)),
                    warn_pgd_accuracy_drop=float(st.session_state.get("cifar_th_w_pgd", 1.0)),
                    max_pgd_asr_increase=float(st.session_state.get("cifar_th_m_asr", 3.0)),
                    warn_pgd_asr_increase=float(st.session_state.get("cifar_th_w_asr", 1.0)),
                    enforce_condition_equality=bool(st.session_state.get("cifar_th_enforce_cond", True)),
                    require_trust_checks_pass=bool(st.session_state.get("cifar_th_req_trust", True)),
                    reject_gradient_masking=bool(st.session_state.get("cifar_th_rej_mask", True)),
                )

                b_snap, c_snap, gate_res = run_live_regression_pipeline(
                    baseline_model=b_model,
                    candidate_model=c_model,
                    baseline_name=baseline_name_resolved,
                    candidate_name=candidate_name_resolved,
                    candidate_architecture=candidate_arch_resolved,
                    baseline_architecture=baseline_arch_resolved,
                    existing_baseline_snapshot=existing_snap,
                    dataset_name="CIFAR-10",
                    n_samples=int(live_samples),
                    epsilon=float(live_epsilon),
                    alpha=float(live_alpha),
                    pgd_steps=int(live_pgd_steps),
                    thresholds=thresholds,
                    device=device,
                    progress_callback=update_progress,
                )

                st.session_state["gate_cifar_baseline_snapshot"] = b_snap
                st.session_state["gate_cifar_candidate_snapshot"] = c_snap
                st.session_state["gate_cifar_result"] = gate_res
                st.session_state["gate_baseline_snapshot"] = b_snap
                st.session_state["gate_candidate_snapshot"] = c_snap
                st.session_state["gate_result"] = gate_res

                progress_bar.progress(1.0)
                status_text.text("✅ Live evaluation and regression gate completed successfully!")
                st.success("🎉 Live evaluation complete! Scroll down to review comparative metrics and gate verdict.")

            except Exception as exc:
                status_text.empty()
                progress_bar.empty()
                st.error(f"Live evaluation failed: {exc}")

    # =========================================================================
    # TAB 2: MANUAL SNAPSHOT COMPARISON & JSON UPLOAD
    # =========================================================================
    with tab_manual:
        kit.panel_head("Manual", "Evaluation snapshots & JSON upload")
        st.write(
            "Load existing evaluation snapshots from completed CIFAR-10 evaluation sessions or upload "
            "standardized JSON snapshot files directly."
        )

        base_snap: EvaluationSnapshot | None = st.session_state.get("gate_cifar_baseline_snapshot") or (
            st.session_state.get("gate_baseline_snapshot") if st.session_state.get("gate_baseline_snapshot") and getattr(st.session_state["gate_baseline_snapshot"].metadata, "task_type", "classification") == "classification" else None
        )
        cand_snap: EvaluationSnapshot | None = st.session_state.get("gate_cifar_candidate_snapshot") or (
            st.session_state.get("gate_candidate_snapshot") if st.session_state.get("gate_candidate_snapshot") and getattr(st.session_state["gate_candidate_snapshot"].metadata, "task_type", "classification") == "classification" else None
        )

        col_base, col_cand = st.columns(2)

        with col_base:
            kit.panel_head("01", "Baseline snapshot")
            if base_snap is not None:
                st.success(f"**Loaded:** `{base_snap.metadata.model_name}`")
                st.caption(
                    f"Dataset: **{base_snap.metadata.dataset_name}** ({base_snap.metadata.num_samples} samples) · "
                    f"ε: **{base_snap.metadata.epsilon:.6f}** · "
                    f"PGD steps: **{base_snap.metadata.pgd_steps}**"
                )
                b_m = base_snap.metrics
                _b_pgd_asr = f"{b_m['pgd_attack_success_rate']:.2f}%" if b_m.get("pgd_attack_success_rate") is not None else "Unavailable"
                _b_wc_asr = f"{b_m['worst_case_attack_success_rate']:.2f}%" if b_m.get("worst_case_attack_success_rate") is not None else "Unavailable"
                st.write(
                    f"- Clean Acc: **{b_m.get('clean_accuracy', 0.0):.2f}%**\n"
                    f"- PGD Acc: **{b_m.get('pgd_accuracy', 0.0):.2f}%**\n"
                    f"- PGD ASR: **{_b_pgd_asr}**\n"
                    f"- Worst-case ASR: **{_b_wc_asr}**"
                )
                if base_snap.trust_flag:
                    tf_status = base_snap.trust_flag.get("status", "UNKNOWN")
                    st.caption(f"Trust checks: **{tf_status}** ({base_snap.trust_flag.get('passed', 0)}/{base_snap.trust_flag.get('total', 0)})")
                if base_snap.gradient_masking:
                    gm_status = base_snap.gradient_masking.get("status", "UNKNOWN")
                    st.caption(f"Gradient masking: **{gm_status}**")

                b_btn_col1, b_btn_col2 = st.columns(2)
                with b_btn_col1:
                    if st.button("Use Active Evaluation", key="cifar_btn_base_use_active"):
                        snap = snapshot_from_cifar_session(role="Baseline")
                        if snap is not None:
                            st.session_state["gate_cifar_baseline_snapshot"] = snap
                            st.session_state["gate_baseline_snapshot"] = snap
                            st.session_state["gate_cifar_result"] = None
                            st.rerun()
                        else:
                            st.warning("No completed CIFAR-10 evaluation in session state.")
                with b_btn_col2:
                    if st.button("Clear Baseline", key="cifar_btn_base_clear"):
                        st.session_state["gate_cifar_baseline_snapshot"] = None
                        st.session_state["gate_cifar_result"] = None
                        st.rerun()
            else:
                st.info("No baseline snapshot loaded.")
                if st.session_state.get("cifar_eval_results") is not None:
                    if st.button("Use Active CIFAR-10 Evaluation", key="cifar_btn_base_set_active"):
                        snap = snapshot_from_cifar_session(role="Baseline")
                        if snap is not None:
                            st.session_state["gate_cifar_baseline_snapshot"] = snap
                            st.session_state["gate_baseline_snapshot"] = snap
                            st.session_state["gate_cifar_result"] = None
                            st.rerun()
                else:
                    st.caption("Run an evaluation in *Test CIFAR-10 Dataset* or upload a JSON snapshot below.")

            up_base = st.file_uploader("Upload Baseline JSON", type=["json"], key="cifar_upload_baseline_json")
            if up_base is not None:
                try:
                    data = json.load(up_base)
                    snap = EvaluationSnapshot.from_dict(data)
                    task_type_val = getattr(snap.metadata, "task_type", "classification")
                    if task_type_val in ("image_tagging", "ram_tagging"):
                        st.error(f"❌ Incompatible Snapshot: This snapshot is for image tagging (task_type='{task_type_val}'), not classification. Please switch to Image Tagging (RAM++) above.")
                    else:
                        ok, errs, val_snap = validate_snapshot_integrity(snap, "Baseline")
                        if ok and val_snap:
                            st.session_state["gate_cifar_baseline_snapshot"] = val_snap
                            st.session_state["gate_baseline_snapshot"] = val_snap
                            st.session_state["gate_cifar_result"] = None
                            st.success("Baseline snapshot loaded from JSON.")
                        else:
                            st.error(f"Invalid snapshot JSON: {'; '.join(errs)}")
                except Exception as exc:
                    st.error(f"Failed to parse JSON file: {exc}")

        with col_cand:
            kit.panel_head("02", "Candidate snapshot")
            if cand_snap is not None:
                st.success(f"**Loaded:** `{cand_snap.metadata.model_name}`")
                st.caption(
                    f"Dataset: **{cand_snap.metadata.dataset_name}** ({cand_snap.metadata.num_samples} samples) · "
                    f"ε: **{cand_snap.metadata.epsilon:.6f}** · "
                    f"PGD steps: **{cand_snap.metadata.pgd_steps}**"
                )
                c_m = cand_snap.metrics
                _c_pgd_asr = f"{c_m['pgd_attack_success_rate']:.2f}%" if c_m.get("pgd_attack_success_rate") is not None else "Unavailable"
                _c_wc_asr = f"{c_m['worst_case_attack_success_rate']:.2f}%" if c_m.get("worst_case_attack_success_rate") is not None else "Unavailable"
                st.write(
                    f"- Clean Acc: **{c_m.get('clean_accuracy', 0.0):.2f}%**\n"
                    f"- PGD Acc: **{c_m.get('pgd_accuracy', 0.0):.2f}%**\n"
                    f"- PGD ASR: **{_c_pgd_asr}**\n"
                    f"- Worst-case ASR: **{_c_wc_asr}**"
                )
                if cand_snap.trust_flag:
                    tf_status = cand_snap.trust_flag.get("status", "UNKNOWN")
                    st.caption(f"Trust checks: **{tf_status}** ({cand_snap.trust_flag.get('passed', 0)}/{cand_snap.trust_flag.get('total', 0)})")
                if cand_snap.gradient_masking:
                    gm_status = cand_snap.gradient_masking.get("status", "UNKNOWN")
                    st.caption(f"Gradient masking: **{gm_status}**")

                c_btn_col1, c_btn_col2 = st.columns(2)
                with c_btn_col1:
                    if st.button("Use Active Evaluation", key="cifar_btn_cand_use_active"):
                        snap = snapshot_from_cifar_session(role="Candidate")
                        if snap is not None:
                            st.session_state["gate_cifar_candidate_snapshot"] = snap
                            st.session_state["gate_candidate_snapshot"] = snap
                            st.session_state["gate_cifar_result"] = None
                            st.rerun()
                        else:
                            st.warning("No completed CIFAR-10 evaluation in session state.")
                with c_btn_col2:
                    if st.button("Clear Candidate", key="cifar_btn_cand_clear"):
                        st.session_state["gate_cifar_candidate_snapshot"] = None
                        st.session_state["gate_cifar_result"] = None
                        st.rerun()
            else:
                st.info("No candidate snapshot loaded.")
                if st.session_state.get("cifar_eval_results") is not None:
                    if st.button("Use Active CIFAR-10 Evaluation", key="cifar_btn_cand_set_active"):
                        snap = snapshot_from_cifar_session(role="Candidate")
                        if snap is not None:
                            st.session_state["gate_cifar_candidate_snapshot"] = snap
                            st.session_state["gate_candidate_snapshot"] = snap
                            st.session_state["gate_cifar_result"] = None
                            st.rerun()
                else:
                    st.caption("Run an evaluation in *Test CIFAR-10 Dataset* or upload a JSON snapshot below.")

            up_cand = st.file_uploader("Upload Candidate JSON", type=["json"], key="cifar_upload_candidate_json")
            if up_cand is not None:
                try:
                    data = json.load(up_cand)
                    snap = EvaluationSnapshot.from_dict(data)
                    task_type_val = getattr(snap.metadata, "task_type", "classification")
                    if task_type_val in ("image_tagging", "ram_tagging"):
                        st.error(f"❌ Incompatible Snapshot: This snapshot is for image tagging (task_type='{task_type_val}'), not classification. Please switch to Image Tagging (RAM++) above.")
                    else:
                        ok, errs, val_snap = validate_snapshot_integrity(snap, "Candidate")
                        if ok and val_snap:
                            st.session_state["gate_cifar_candidate_snapshot"] = val_snap
                            st.session_state["gate_candidate_snapshot"] = val_snap
                            st.session_state["gate_cifar_result"] = None
                            st.success("Candidate snapshot loaded from JSON.")
                        else:
                            st.error(f"Invalid snapshot JSON: {'; '.join(errs)}")
                except Exception as exc:
                    st.error(f"Failed to parse JSON file: {exc}")

    # =========================================================================
    # RECONCILED RESULTS & STAGES 5 & 6 (CIFAR-10)
    # =========================================================================
    st.divider()

    base_snap_curr: EvaluationSnapshot | None = st.session_state.get("gate_cifar_baseline_snapshot")
    cand_snap_curr: EvaluationSnapshot | None = st.session_state.get("gate_cifar_candidate_snapshot")

    with st.expander("⚙️ Regression Gate Thresholds & Policies", expanded=False):
        st.write("Configure allowable performance shifts (all values in percentage points):")
        th_c1, th_c2, th_c3 = st.columns(3)
        with th_c1:
            st.markdown("**Clean Accuracy Drop**")
            w_clean = st.number_input("Warning Drop (%)", min_value=0.0, max_value=20.0, value=0.5, step=0.1, key="cifar_th_w_clean")
            m_clean = st.number_input("Failure Drop (%)", min_value=0.0, max_value=50.0, value=2.0, step=0.1, key="cifar_th_m_clean")
            if w_clean > m_clean:
                st.warning("Warning threshold should be <= failure threshold.")

        with th_c2:
            st.markdown("**PGD Robust Accuracy Drop**")
            w_pgd = st.number_input("Warning Drop (%)", min_value=0.0, max_value=20.0, value=1.0, step=0.1, key="cifar_th_w_pgd")
            m_pgd = st.number_input("Failure Drop (%)", min_value=0.0, max_value=50.0, value=3.0, step=0.1, key="cifar_th_m_pgd")
            if w_pgd > m_pgd:
                st.warning("Warning threshold should be <= failure threshold.")

        with th_c3:
            st.markdown("**PGD ASR Surge**")
            w_asr = st.number_input("Warning Surge (%)", min_value=0.0, max_value=20.0, value=1.0, step=0.1, key="cifar_th_w_asr")
            m_asr = st.number_input("Failure Surge (%)", min_value=0.0, max_value=50.0, value=3.0, step=0.1, key="cifar_th_m_asr")
            if w_asr > m_asr:
                st.warning("Warning threshold should be <= failure threshold.")

        st.markdown("**Strict Policy Controls**")
        p_c1, p_c2, p_c3 = st.columns(3)
        with p_c1:
            enforce_cond = st.checkbox("Enforce condition equality", value=True, key="cifar_th_enforce_cond", help="Rejects comparisons if dataset, sample count, epsilon, or PGD steps differ.")
        with p_c2:
            req_trust = st.checkbox("Require candidate trust checks PASS", value=True, key="cifar_th_req_trust", help="Rejects candidate if perturbation budget, pixel range, or output shapes fail.")
        with p_c3:
            rej_mask = st.checkbox("Reject gradient masking WARNING", value=True, key="cifar_th_rej_mask", help="Rejects candidate if suspicious gradient masking signals are detected.")

    can_run = base_snap_curr is not None and cand_snap_curr is not None

    if st.button("Evaluate Gate on Loaded Snapshots", type="secondary", key="cifar_btn_run_gate", disabled=not can_run):
        thresholds = RegressionThresholds(
            max_clean_accuracy_drop=float(m_clean),
            warn_clean_accuracy_drop=float(w_clean),
            max_pgd_accuracy_drop=float(m_pgd),
            warn_pgd_accuracy_drop=float(w_pgd),
            max_pgd_asr_increase=float(m_asr),
            warn_pgd_asr_increase=float(w_asr),
            enforce_condition_equality=bool(enforce_cond),
            require_trust_checks_pass=bool(req_trust),
            reject_gradient_masking=bool(rej_mask),
        )
        try:
            with st.spinner("Evaluating security regression gate..."):
                res = evaluate_regression_gate(base_snap_curr, cand_snap_curr, thresholds=thresholds)
                st.session_state["gate_cifar_result"] = res
                st.session_state["gate_result"] = res
        except Exception as exc:
            st.error(f"Regression gate execution failed: {exc}")

    # STAGE 5: COMPARE RESULTS
    res: RegressionGateResult | None = st.session_state.get("gate_cifar_result")
    if res is not None:
        kit.section_head("Stage 5", "Regression comparison results", "baseline vs candidate")
        if res.verdict == GateVerdict.PASS:
            st.success(f"### {res.verdict.value} ✅\n\n{res.summary}")
        elif res.verdict == GateVerdict.WARN:
            st.warning(f"### {res.verdict.value} ⚠️\n\n{res.summary}")
        else:
            st.error(f"### {res.verdict.value} ❌\n\n{res.summary}")

        kit.section_head("Metrics", "Comparative metric analysis", "baseline vs candidate")
        if res.metric_deltas:
            rows = []
            for k, delta in res.metric_deltas.items():
                icon = "✅ PASS" if delta.status == MetricStatus.OK else ("⚠️ WARN" if delta.status == MetricStatus.WARN else "❌ FAIL")
                sign = "+" if delta.delta > 0 else ""
                th_display = f"Max {delta.fail_threshold:.1f}%" if delta.fail_threshold is not None else "N/A"
                rows.append({
                    "Metric": k,
                    "Baseline": f"{delta.baseline_value:.2f}%",
                    "Candidate": f"{delta.candidate_value:.2f}%",
                    "Delta (Cand - Base)": f"{sign}{delta.delta:.2f}%",
                    "Status": icon,
                    "Threshold Limit": th_display,
                    "Diagnostic Explanation": delta.reason,
                })
            render_table(
                pd.DataFrame(rows),
                title="Comparative metric analysis",
                status_columns=["Status"],
                max_rows=100,
            )

        if res.failures:
            st.error("#### ❌ Critical Violations")
            for f in res.failures:
                st.write(f"- {f}")

        if res.warnings:
            st.warning("#### ⚠️ Warning-Level Findings")
            for w in res.warnings:
                st.write(f"- {w}")

        if res.passed_checks:
            with st.expander("Passed Sanity & Robustness Checks", expanded=False):
                for p in res.passed_checks:
                    st.write(f"- {p}")

        if res.condition_compatibility:
            with st.expander("Evaluation Condition Audit", expanded=False):
                audit_rows = []
                for cond, details in res.condition_compatibility.items():
                    if isinstance(details, dict):
                        audit_rows.append({
                            "Condition": cond,
                            "Baseline": str(details.get("baseline")),
                            "Candidate": str(details.get("candidate")),
                            "Compatible": "✅ YES" if details.get("matched") else "❌ NO",
                        })
                render_table(
                    pd.DataFrame(audit_rows),
                    title="Evaluation condition audit",
                    status_columns=["Compatible"],
                    max_rows=100,
                )

        # STAGE 6: EXPORT REPORT
        kit.section_head("Stage 6", "Export evaluation artifacts", "JSON · Markdown · snapshots")
        json_report = export_gate_report_json(res)
        md_report = export_gate_report_markdown(res)

        col_dl1, col_dl2, col_dl3, col_dl4 = st.columns(4)
        with col_dl1:
            st.download_button(
                "📥 Download JSON Gate Report",
                data=json_report,
                file_name="model_security_regression_report.json",
                mime="application/json",
                key="cifar_dl_gate_json",
            )
        with col_dl2:
            st.download_button(
                "📄 Download Markdown Summary",
                data=md_report,
                file_name="model_security_regression_summary.md",
                mime="text/markdown",
                key="cifar_dl_gate_md",
            )
        with col_dl3:
            if base_snap_curr:
                st.download_button(
                    "📥 Baseline Snapshot (JSON)",
                    data=json.dumps(base_snap_curr.to_dict(), indent=2),
                    file_name="baseline_evaluation_snapshot.json",
                    mime="application/json",
                    key="cifar_dl_base_snap_json",
                )
        with col_dl4:
            if cand_snap_curr:
                st.download_button(
                    "📥 Candidate Snapshot (JSON)",
                    data=json.dumps(cand_snap_curr.to_dict(), indent=2),
                    file_name="candidate_evaluation_snapshot.json",
                    mime="application/json",
                    key="cifar_dl_cand_snap_json",
                )


def _render_ram_regression_gate(device: torch.device):
    def format_metric(metrics, key, digits=1, suffix=""):
        value = metrics.get(key)
        return f"{value:.{digits}f}{suffix}" if value is not None else "Unavailable"

    inject_cyber_lab_css()
    tab_live, tab_manual = st.tabs([
        "Live Model Evaluation",
        "Snapshot Comparison & JSON Upload",
    ])

    # =========================================================================
    # TAB 1: LIVE MODEL EVALUATION (STAGES 1 - 4)
    # =========================================================================
    with tab_live:
        kit.section_head("01 / Live evaluation", "Live RAM++ model comparison & noise stability", "seeded noise · tag stability")
        st.write(
            "Compare **RAM++ (`ram_plus`)** checkpoints on selected images with seeded random noise. "
            "The gate reports tag stability and regression signals, not adversarial robustness or ground-truth accuracy."
        )
        st.caption("Checkpoint uploads must contain a complete weights-only state dictionary.")

        render_execution_pipeline(
            gate_result=st.session_state.get("gate_ram_result"),
            has_baseline=st.session_state.get("gate_ram_baseline_snapshot") is not None,
            has_candidate=st.session_state.get("gate_ram_candidate_snapshot") is not None,
        )

        st.markdown("---")
        col_st1, col_st2 = st.columns(2)

        # STAGE 1: SELECT BASELINE
        with col_st1:
            kit.panel_head("Stage 1", "Select baseline model")
            base_option = st.radio(
                "Baseline Model Source",
                [
                    "Pretrained RAM++ Swin-Large (Official Baseline)",
                    "Reuse Active / Saved Baseline Snapshot",
                    "Upload Custom Baseline Checkpoint (.pt / .pth)",
                    "Use Local Baseline Checkpoint (.pt / .pth)",
                ],
                key="ram_live_base_option",
            )

            baseline_model_loaded = None
            baseline_local_path = None
            baseline_name_resolved = "RAMPlus_SwinLarge_Official"
            baseline_arch_resolved = "ram_plus_swin_large"
            ram_pth = get_ram_plus_paths()["checkpoint_path"]
            baseline_ckpt_resolved = ram_pth.name

            if base_option == "Pretrained RAM++ Swin-Large (Official Baseline)":
                if ram_pth.is_file():
                    st.success(f"✅ Baseline checkpoint found on disk: `{ram_pth}`.")
                else:
                    st.warning(f"⚠️ Baseline checkpoint file not found at `{ram_pth}`.")
                st.caption("Architecture: RAM++ (`ram_plus`) · Backbone: Swin-Large · Input: 384×384 · Multi-Label Tagging")

            elif base_option == "Reuse Active / Saved Baseline Snapshot":
                saved_base = st.session_state.get("gate_ram_baseline_snapshot")
                if saved_base is not None and getattr(saved_base.metadata, "task_type", None) in ("image_tagging", "ram_tagging"):
                    st.success(f"✅ Loaded Snapshot: `{saved_base.metadata.model_name}`")
                    st.caption(
                        f"Samples: {saved_base.metadata.num_samples} · ε: {saved_base.metadata.epsilon:.6f} · "
                        f"Jaccard: {format_metric(saved_base.metrics, 'mean_jaccard_similarity', suffix='%')} · "
                        f"Agreement: {format_metric(saved_base.metrics, 'tag_agreement_rate', suffix='%')}"
                    )
                else:
                    st.warning("No RAM++ baseline snapshot saved yet. Run live evaluation below or upload a snapshot in Tab 2.")

            elif base_option == "Use Local Baseline Checkpoint (.pt / .pth)":
                base_path_text = st.text_input(
                    "Local baseline checkpoint path", key="ram_live_base_path",
                    help="Path on the machine running ModelShield; weights are loaded only when evaluation starts.",
                ).strip()
                if base_path_text:
                    baseline_local_path = Path(base_path_text).expanduser()
                    baseline_ckpt_resolved = baseline_local_path.name
                    baseline_name_resolved = baseline_local_path.stem
                    if not baseline_local_path.is_file():
                        st.error("Local baseline checkpoint does not exist or is not a file.")
                else:
                    st.info("Enter the path to a local RAM++ checkpoint.")
            else:  # Custom baseline checkpoint
                base_upload = st.file_uploader(
                    "Upload Baseline RAM++ Checkpoint (.pt, .pth)",
                    type=["pt", "pth"],
                    key="ram_live_custom_base_upload",
                )
                if base_upload is not None:
                    baseline_name_resolved = st.text_input("Baseline Model Name", value=Path(base_upload.name).stem, key="ram_live_base_name_input")
                    baseline_ckpt_resolved = base_upload.name
                    try:
                        base_bytes = base_upload.getvalue()
                        baseline_model_loaded, _, base_dev, base_info = load_ram_candidate_model(
                            io.BytesIO(base_bytes),
                            device=str(device),
                            architecture="ram_plus",
                        )
                        st.success(f"✅ Custom baseline checkpoint verified ({base_info.get('architecture')}) on {base_dev}.")
                        if base_info.get("official_legacy_scale"):
                            st.caption("The verified official checkpoint uses upstream's initialized reweight scale.")
                    except Exception as exc:
                        st.error(f"Failed to load baseline checkpoint: {exc}")

        # STAGE 2: UPLOAD CANDIDATE
        with col_st2:
            kit.panel_head("Stage 2", "Upload candidate model")
            cand_arch_choice = st.selectbox(
                "Candidate Architecture",
                [
                    "RAM++ (ram_plus · Swin-Large)",
                    "RAM (ram · Swin-Large) — Coming Soon",
                ],
                index=0,
                key="ram_live_cand_arch",
                help="RAM++ (ram_plus) is active. Original RAM (ram) architecture support is ready and marked Coming Soon while checkpoint download is paused.",
            )
            is_orig_ram_coming_soon = "Coming Soon" in cand_arch_choice
            cand_arch_key = "ram" if is_orig_ram_coming_soon else "ram_plus"
            candidate_arch_resolved = "ram_swin_large" if is_orig_ram_coming_soon else "ram_plus_swin_large"

            candidate_model_loaded = None
            candidate_local_path = None
            candidate_name_resolved = "RAMPlus_SelfConsistency_Candidate"
            candidate_ckpt_resolved = ram_pth.name
            cand_mode = "Baseline as Candidate (Self-Consistency Demo)"

            if is_orig_ram_coming_soon:
                st.info(
                    "🚧 **Original RAM (`ram` · Swin-Large) — Coming Soon**\n\n"
                    "Architecture-ready loader (`load_ram_original_model`) is preserved in `model/ram_loader.py`, "
                    "and `ram_swin_large_14m.pth` download is paused. Switch back to **RAM++ (`ram_plus`)** above to run evaluations."
                )
            else:
                cand_modes = [
                    "Baseline as Candidate (Self-Consistency Demo)",
                    "Simulated Moderate Degradation (25% Tag Drop — Controlled Demo)",
                    "Simulated Severe Degradation (75% Tag Drop — Controlled Demo)",
                    "Upload Custom RAM++ Checkpoint (.pt / .pth)",
                    "Use Local RAM++ Checkpoint (.pt / .pth)",
                ]

                cand_mode = st.radio(
                    "Candidate Model Source",
                    cand_modes,
                    index=0,
                    key="ram_live_cand_mode",
                )

                if cand_mode == "Upload Custom RAM++ Checkpoint (.pt / .pth)":
                    cand_upload = st.file_uploader(
                        "Upload Candidate RAM++ Checkpoint (.pt, .pth)",
                        type=["pt", "pth"],
                        key="ram_live_candidate_upload",
                        help="Upload RAM++ (ram_plus) weights (.pt or .pth) with Swin-Large backbone.",
                    )

                    if cand_upload is not None:
                        cand_bytes = cand_upload.getvalue()
                        candidate_ckpt_resolved = cand_upload.name
                        candidate_name_resolved = st.text_input(
                            "Candidate Model Name",
                            value=Path(cand_upload.name).stem,
                            key="ram_live_cand_name_input",
                        )
                        st.caption("Architecture: RAM++ (`ram_plus`) · Backbone: Swin-Large · Input: 384×384")
                        try:
                            candidate_model_loaded, _, cand_dev, cand_info = load_ram_candidate_model(
                                io.BytesIO(cand_bytes),
                                device=str(device),
                                architecture="ram_plus",
                            )
                            st.success(f"✅ Candidate verified: {cand_info.get('architecture')} on {cand_dev}.")
                            if cand_info.get("official_legacy_scale"):
                                st.caption("The verified official checkpoint uses upstream's initialized reweight scale.")
                        except Exception as exc:
                            candidate_model_loaded = None
                            st.error(f"❌ Candidate verification failed: {exc}")
                    else:
                        st.info("Upload a candidate RAM++ PyTorch checkpoint (.pt, .pth) to evaluate.")

                elif cand_mode == "Use Local RAM++ Checkpoint (.pt / .pth)":
                    cand_path_text = st.text_input(
                        "Local candidate checkpoint path", key="ram_live_candidate_path",
                        help="Path on the machine running ModelShield; weights are loaded only when evaluation starts.",
                    ).strip()
                    if cand_path_text:
                        candidate_local_path = Path(cand_path_text).expanduser()
                        candidate_ckpt_resolved = candidate_local_path.name
                        candidate_name_resolved = candidate_local_path.stem
                        if not candidate_local_path.is_file():
                            st.error("Local candidate checkpoint does not exist or is not a file.")
                    else:
                        st.info("Enter the path to a local RAM++ checkpoint.")

                elif cand_mode == "Simulated Moderate Degradation (25% Tag Drop — Controlled Demo)":
                    candidate_name_resolved = st.text_input(
                        "Candidate Model Name",
                        value="RAMPlus_Simulated_25pct_Drop_Demo",
                        key="ram_live_cand_warn_name_input",
                    )
                    candidate_ckpt_resolved = f"{baseline_ckpt_resolved} (simulated 25% tag drop)"
                    st.warning(
                        "⚠️ **Controlled Demonstration (Not a Real Trained Model):** "
                        "Wraps the selected baseline with `SimulatedDegradedRAMWrapper(drop_fraction=0.25)` "
                        "to demonstrate a moderate simulated regression."
                    )

                elif cand_mode == "Simulated Severe Degradation (75% Tag Drop — Controlled Demo)":
                    candidate_name_resolved = st.text_input(
                        "Candidate Model Name",
                        value="RAMPlus_Simulated_75pct_Drop_Demo",
                        key="ram_live_cand_fail_name_input",
                    )
                    candidate_ckpt_resolved = f"{baseline_ckpt_resolved} (simulated 75% tag drop)"
                    st.warning(
                        "⚠️ **Controlled Demonstration (Not a Real Trained Model):** "
                        "Wraps the selected baseline with `SimulatedDegradedRAMWrapper(drop_fraction=0.75)` "
                        "to demonstrate a severe simulated regression."
                    )

                else:
                    candidate_ckpt_resolved = baseline_ckpt_resolved
                    candidate_name_resolved = st.text_input(
                        "Candidate Model Name",
                        value="RAMPlus_SelfConsistency_Candidate",
                        key="ram_live_cand_demo_name_input",
                    )
                    st.info("ℹ️ Self-consistency check: evaluates the selected baseline against itself. Gradient masking is not tested.")

        # STAGE 3: CONFIGURE EVALUATION
        st.markdown("---")
        kit.panel_head("Stage 3", "Configure evaluation settings")
        st.caption("The same selected images and seeded random noise are used for both models. This is not an adversarial attack.")

        cfg_c1, cfg_c2, cfg_c3 = st.columns(3)
        with cfg_c1:
            dataset_source = st.selectbox(
                "Image Dataset",
                [
                    "Custom Local Directory",
                    "Upload Custom Image Archive (.zip)",
                    "Legacy CIFAR-10 Image Benchmark (optional)",
                ],
                key="ram_live_dataset_source",
            )
            live_samples = st.selectbox("Sample Count (Images)", [4, 8, 16], index=0, key="ram_live_samples_select")

        custom_zip_file = None
        custom_dir_path = None
        if dataset_source == "Upload Custom Image Archive (.zip)":
            custom_zip_file = st.file_uploader("Upload Image ZIP archive", type=["zip"], key="ram_live_zip_upload")
        elif dataset_source == "Custom Local Directory":
            custom_dir_path = st.text_input("Directory path containing images", value=str(get_ram_plus_paths()["ram_root"] / "upstream" / "images"), key="ram_live_dir_input")
            st.caption("Images are selected alphabetically; choose a representative photo directory for meaningful results.")
        else:
            st.caption("This optional image source requires a verified CIFAR-10 batch; the evaluated model remains RAM++.")

        with cfg_c2:
            live_eps_pixels = st.slider("Perturbation Budget ε (pixels / 255)", 1, 16, 8, key="ram_live_eps_slider")
            live_epsilon = live_eps_pixels / 255.0
            st.caption(f"L∞ ε = {live_epsilon:.6f} ({live_eps_pixels}/255)")

        with cfg_c3:
            st.markdown("**Perturbation Engine**")
            st.info("Seeded L∞-bounded random sign noise. No FGSM or PGD attack is run in this regression test.")

        # STAGE 4: RUN EVALUATION
        st.markdown("---")
        kit.panel_head("Stage 4", "Run live evaluation")

        is_demo_candidate = cand_mode in (
            "Baseline as Candidate (Self-Consistency Demo)",
            "Simulated Moderate Degradation (25% Tag Drop — Controlled Demo)",
            "Simulated Severe Degradation (75% Tag Drop — Controlled Demo)",
        )
        if base_option == "Reuse Active / Saved Baseline Snapshot" and is_demo_candidate:
            st.warning(
                "A saved snapshot does not contain its model. Select a live baseline for "
                "self-consistency or simulated degradation, or upload a candidate model."
            )
        can_execute_live = (not is_orig_ram_coming_soon) and (
            (is_demo_candidate and base_option != "Reuse Active / Saved Baseline Snapshot")
            or (candidate_model_loaded is not None)
            or (candidate_local_path is not None and candidate_local_path.is_file())
        )
        if base_option == "Use Local Baseline Checkpoint (.pt / .pth)":
            can_execute_live = can_execute_live and baseline_local_path is not None and baseline_local_path.is_file()

        if st.button("🚀 Evaluate RAM++ Models & Run Security Gate", type="primary", key="ram_btn_run_live_eval", disabled=not can_execute_live):
            st.session_state["gate_ram_result"] = None
            st.session_state.pop("gate_ram_forensics", None)
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            def update_progress(msg: str, frac: float):
                status_text.text(f"⏳ {msg}")
                progress_bar.progress(min(1.0, max(0.0, frac)))

            try:
                # 1. Resolve dataset
                update_progress("Preparing benchmark dataset images...", 0.05)
                if dataset_source == "Upload Custom Image Archive (.zip)":
                    if custom_zip_file is None:
                        raise ValueError("Please upload a ZIP file containing images.")
                    images, dataset_label = load_dataset_images(
                        source="zip",
                        uploaded_zip=custom_zip_file.getvalue(),
                        max_samples=int(live_samples),
                    )
                elif dataset_source == "Custom Local Directory":
                    if not custom_dir_path or not Path(custom_dir_path).is_dir():
                        raise ValueError(f"Directory '{custom_dir_path}' does not exist.")
                    images, dataset_label = load_dataset_images(
                        source="directory",
                        dir_path=custom_dir_path,
                        max_samples=int(live_samples),
                    )
                else:
                    images, dataset_label = load_dataset_images(
                        source="benchmark",
                        dir_path="data/ram_benchmark",
                        max_samples=int(live_samples),
                    )

                if not images:
                    raise ValueError("No valid images found in the selected dataset.")

                # 2. Resolve baseline model
                b_model = None
                ram_preprocess = None
                ram_device = device
                existing_snap = None
                if base_option == "Reuse Active / Saved Baseline Snapshot":
                    existing_snap = st.session_state.get("gate_ram_baseline_snapshot")
                    if existing_snap is None:
                        raise ValueError("No baseline snapshot available to reuse.")
                elif base_option == "Upload Custom Baseline Checkpoint (.pt / .pth)":
                    b_model = baseline_model_loaded
                    if b_model is None:
                        raise ValueError("Custom baseline model checkpoint was not loaded successfully.")
                elif base_option == "Use Local Baseline Checkpoint (.pt / .pth)":
                    update_progress("Loading local RAM++ baseline model...", 0.15)
                    b_model, ram_preprocess, ram_device, base_info = load_ram_candidate_model(
                        baseline_local_path, device=str(device), architecture="ram_plus",
                    )
                    if base_info.get("official_legacy_scale"):
                        st.caption("The verified official baseline uses upstream's initialized reweight scale.")
                else:
                    update_progress("Loading official RAM++ Swin-Large baseline model...", 0.15)
                    b_model, ram_preprocess, ram_device = load_ram_model()

                # 3. Resolve candidate model
                c_model = candidate_model_loaded
                if cand_mode == "Use Local RAM++ Checkpoint (.pt / .pth)":
                    baseline_path = (
                        ram_pth if base_option == "Pretrained RAM++ Swin-Large (Official Baseline)"
                        else baseline_local_path
                    )
                    if b_model is not None and baseline_path is not None and candidate_local_path.resolve() == baseline_path.resolve():
                        c_model = b_model
                    else:
                        update_progress("Loading local RAM++ candidate model...", 0.25)
                        c_model, _, ram_device, cand_info = load_ram_candidate_model(
                            candidate_local_path, device=str(device), architecture=cand_arch_key,
                        )
                        if cand_info.get("official_legacy_scale"):
                            st.caption("The verified official candidate uses upstream's initialized reweight scale.")
                elif cand_mode == "Baseline as Candidate (Self-Consistency Demo)":
                    if b_model is not None:
                        c_model = b_model
                    else:
                        c_model, ram_preprocess, ram_device = load_ram_model()
                elif cand_mode == "Simulated Moderate Degradation (25% Tag Drop — Controlled Demo)":
                    base_ref = b_model
                    if base_ref is None:
                        base_ref, ram_preprocess, ram_device = load_ram_model()
                    c_model = SimulatedDegradedRAMWrapper(base_ref, drop_fraction=0.25, seed=42)
                elif cand_mode == "Simulated Severe Degradation (75% Tag Drop — Controlled Demo)":
                    base_ref = b_model
                    if base_ref is None:
                        base_ref, ram_preprocess, ram_device = load_ram_model()
                    c_model = SimulatedDegradedRAMWrapper(base_ref, drop_fraction=0.75, seed=42)
                if c_model is None:
                    raise ValueError("Candidate model could not be loaded.")

                # 4. Construct thresholds
                thresholds = RegressionThresholds(
                    max_jaccard_drop=float(st.session_state.get("ram_th_m_jaccard", 8.0)),
                    warn_jaccard_drop=float(st.session_state.get("ram_th_w_jaccard", 3.0)),
                    max_agreement_drop=float(st.session_state.get("ram_th_m_agreement", 6.0)),
                    warn_agreement_drop=float(st.session_state.get("ram_th_w_agreement", 2.0)),
                    max_retention_drop=float(st.session_state.get("ram_th_m_retention", 8.0)),
                    warn_retention_drop=float(st.session_state.get("ram_th_w_retention", 3.0)),
                    max_tags_lost_increase=float(st.session_state.get("ram_th_m_lost", 2.5)),
                    warn_tags_lost_increase=float(st.session_state.get("ram_th_w_lost", 1.0)),
                    max_new_tags_increase=float(st.session_state.get("ram_th_m_new", 2.5)),
                    warn_new_tags_increase=float(st.session_state.get("ram_th_w_new", 1.0)),
                    max_latency_increase=float(st.session_state.get("ram_th_m_latency", 150.0)),
                    warn_latency_increase=float(st.session_state.get("ram_th_w_latency", 50.0)),
                    enforce_condition_equality=bool(st.session_state.get("ram_th_enforce_cond", True)),
                    require_trust_checks_pass=bool(st.session_state.get("ram_th_req_trust", True)),
                    reject_gradient_masking=bool(st.session_state.get("ram_th_rej_mask", False)),
                    enable_semantic_consistency=bool(st.session_state.get("ram_th_enable_semantic", True)),
                    min_semantic_consistency=float(st.session_state.get("ram_th_min_semantic", 60.0)),
                    max_semantic_consistency_drop=float(st.session_state.get("ram_th_drop_semantic", 10.0)),
                )

                # 5. Execute live RAM/RAM++ regression pipeline
                verified_bench_files = (
                    verify_benchmark_directory("data/ram_benchmark")
                    if dataset_source == "Legacy CIFAR-10 Image Benchmark (optional)"
                    else None
                )
                forensic_out: dict = {}
                b_snap, c_snap, gate_res = run_live_ram_regression_pipeline(
                    baseline_model=b_model,
                    candidate_model=c_model,
                    preprocess=ram_preprocess,
                    dataset_images=images,
                    baseline_name=baseline_name_resolved,
                    candidate_name=candidate_name_resolved,
                    existing_baseline_snapshot=existing_snap,
                    dataset_name=dataset_label,
                    epsilon=float(live_epsilon),
                    thresholds=thresholds,
                    device=ram_device,
                    progress_callback=update_progress,
                    baseline_architecture=baseline_arch_resolved,
                    candidate_architecture=candidate_arch_resolved,
                    baseline_checkpoint_name=baseline_ckpt_resolved,
                    candidate_checkpoint_name=candidate_ckpt_resolved,
                    forensic_out=forensic_out,
                    verified_gt_filenames=verified_bench_files,
                )

                st.session_state["gate_ram_baseline_snapshot"] = b_snap
                st.session_state["gate_ram_candidate_snapshot"] = c_snap
                st.session_state["gate_ram_result"] = gate_res
                st.session_state["gate_ram_forensics"] = forensic_out
                st.session_state["gate_baseline_snapshot"] = b_snap
                st.session_state["gate_candidate_snapshot"] = c_snap
                st.session_state["gate_result"] = gate_res

                progress_bar.progress(1.0)
                status_text.text("✅ RAM++ live evaluation and regression gate completed successfully!")
                st.success("🎉 RAM++ evaluation complete! Scroll down to inspect the Comparative Metric Analysis table and Gate Verdict.")

            except Exception as exc:
                status_text.empty()
                progress_bar.empty()
                from blue_team.gateway import AdmissionDeniedError
                if isinstance(exc, AdmissionDeniedError):
                    st.error(f"Admission Gateway blocked this evaluation: {exc}")
                    st.info(
                        "Open Blue Team → Security Passport & Gateway and issue an active passport "
                        "for this checkpoint (or recover it if quarantined), then run the gate again."
                    )
                else:
                    st.error(f"Live RAM++ evaluation failed: {exc}")

    # =========================================================================
    # TAB 2: MANUAL SNAPSHOT COMPARISON & JSON UPLOAD
    # =========================================================================
    with tab_manual:
        kit.panel_head("Manual", "Evaluation snapshots & JSON upload")
        st.write(
            "Load existing evaluation snapshots from completed RAM++ evaluation sessions or upload "
            "standardized JSON snapshot files directly."
        )

        base_snap: EvaluationSnapshot | None = st.session_state.get("gate_ram_baseline_snapshot") or (
            st.session_state.get("gate_baseline_snapshot") if st.session_state.get("gate_baseline_snapshot") and getattr(st.session_state["gate_baseline_snapshot"].metadata, "task_type", None) in ("image_tagging", "ram_tagging") else None
        )
        cand_snap: EvaluationSnapshot | None = st.session_state.get("gate_ram_candidate_snapshot") or (
            st.session_state.get("gate_candidate_snapshot") if st.session_state.get("gate_candidate_snapshot") and getattr(st.session_state["gate_candidate_snapshot"].metadata, "task_type", None) in ("image_tagging", "ram_tagging") else None
        )

        col_base, col_cand = st.columns(2)

        with col_base:
            kit.panel_head("01", "Baseline snapshot")
            if base_snap is not None:
                st.success(f"**Loaded:** `{base_snap.metadata.model_name}`")
                task_badge = f"Task: **{base_snap.metadata.task_type}** · " if getattr(base_snap.metadata, "task_type", None) else ""
                for warning in model_provenance_warnings(base_snap, "Baseline"):
                    st.warning(warning)
                st.caption(
                    f"{task_badge}Dataset: **{base_snap.metadata.dataset_name}** ({base_snap.metadata.num_samples} samples) · "
                    f"ε: **{base_snap.metadata.epsilon:.6f}**"
                )
                b_m = base_snap.metrics
                st.write(
                    f"- Mean Jaccard Similarity: **{format_metric(b_m, 'mean_jaccard_similarity', suffix='%')}**\n"
                    f"- Tag Agreement Rate: **{format_metric(b_m, 'tag_agreement_rate', suffix='%')}**\n"
                    f"- Tag Retention Rate: **{format_metric(b_m, 'mean_tag_retention_rate', suffix='%')}**\n"
                    f"- Semantic Consistency: **{format_metric(b_m, 'semantic_consistency', suffix='%')}**\n"
                    f"- Avg Tags Detected: **{format_metric(b_m, 'avg_tags_detected', suffix=' tags')}**\n"
                    f"- Tags Lost / Image: **{format_metric(b_m, 'tags_lost_per_image', 2, ' tags')}**\n"
                    f"- New Tags / Image: **{format_metric(b_m, 'new_tags_per_image', 2, ' tags')}**\n"
                    f"- Median Latency: **{format_metric(b_m, 'mean_latency_ms', suffix=' ms')}**"
                )
                if base_snap.trust_flag:
                    tf_status = base_snap.trust_flag.get("status", "UNKNOWN")
                    st.caption(f"Trust checks: **{tf_status}** ({base_snap.trust_flag.get('passed', 0)}/{base_snap.trust_flag.get('total', 0)})")
                if base_snap.gradient_masking:
                    gm_status = base_snap.gradient_masking.get("status", "UNKNOWN")
                    st.caption(f"Gradient masking: **{gm_status}**")

                if st.button("Clear Baseline", key="ram_btn_base_clear"):
                    st.session_state["gate_ram_baseline_snapshot"] = None
                    if st.session_state.get("gate_baseline_snapshot") is base_snap:
                        st.session_state["gate_baseline_snapshot"] = None
                    st.session_state["gate_ram_result"] = None
                    st.session_state.pop("gate_ram_forensics", None)
                    st.rerun()
            else:
                st.info("No baseline snapshot loaded. Run a live evaluation or upload a JSON snapshot below.")

            up_base = st.file_uploader("Upload Baseline JSON", type=["json"], key="ram_upload_baseline_json")
            if up_base is not None:
                try:
                    data = json.load(up_base)
                    snap = EvaluationSnapshot.from_dict(data)
                    task_type_val = getattr(snap.metadata, "task_type", "classification")
                    if task_type_val == "classification":
                        st.error(f"❌ Incompatible Snapshot: This snapshot is for image classification (task_type='{task_type_val}'), not image tagging. Please switch to Image Classification (CIFAR-10) above.")
                    else:
                        ok, errs, val_snap = validate_snapshot_integrity(snap, "Baseline")
                        if ok and val_snap:
                            st.session_state["gate_ram_baseline_snapshot"] = val_snap
                            st.session_state["gate_baseline_snapshot"] = val_snap
                            st.session_state["gate_ram_result"] = None
                            st.session_state.pop("gate_ram_forensics", None)
                            st.success("Baseline snapshot loaded from JSON.")
                        else:
                            st.error(f"Invalid snapshot JSON: {'; '.join(errs)}")
                except Exception as exc:
                    st.error(f"Failed to parse JSON file: {exc}")

        with col_cand:
            kit.panel_head("02", "Candidate snapshot")
            if cand_snap is not None:
                st.success(f"**Loaded:** `{cand_snap.metadata.model_name}`")
                c_task_badge = f"Task: **{cand_snap.metadata.task_type}** · " if getattr(cand_snap.metadata, "task_type", None) else ""
                for warning in model_provenance_warnings(cand_snap, "Candidate"):
                    st.warning(warning)
                st.caption(
                    f"{c_task_badge}Dataset: **{cand_snap.metadata.dataset_name}** ({cand_snap.metadata.num_samples} samples) · "
                    f"ε: **{cand_snap.metadata.epsilon:.6f}**"
                )
                c_m = cand_snap.metrics
                st.write(
                    f"- Mean Jaccard Similarity: **{format_metric(c_m, 'mean_jaccard_similarity', suffix='%')}**\n"
                    f"- Tag Agreement Rate: **{format_metric(c_m, 'tag_agreement_rate', suffix='%')}**\n"
                    f"- Tag Retention Rate: **{format_metric(c_m, 'mean_tag_retention_rate', suffix='%')}**\n"
                    f"- Semantic Consistency: **{format_metric(c_m, 'semantic_consistency', suffix='%')}**\n"
                    f"- Avg Tags Detected: **{format_metric(c_m, 'avg_tags_detected', suffix=' tags')}**\n"
                    f"- Tags Lost / Image: **{format_metric(c_m, 'tags_lost_per_image', 2, ' tags')}**\n"
                    f"- New Tags / Image: **{format_metric(c_m, 'new_tags_per_image', 2, ' tags')}**\n"
                    f"- Median Latency: **{format_metric(c_m, 'mean_latency_ms', suffix=' ms')}**"
                )
                if cand_snap.trust_flag:
                    tf_status = cand_snap.trust_flag.get("status", "UNKNOWN")
                    st.caption(f"Trust checks: **{tf_status}** ({cand_snap.trust_flag.get('passed', 0)}/{cand_snap.trust_flag.get('total', 0)})")
                if cand_snap.gradient_masking:
                    gm_status = cand_snap.gradient_masking.get("status", "UNKNOWN")
                    st.caption(f"Gradient masking: **{gm_status}**")

                if st.button("Clear Candidate", key="ram_btn_cand_clear"):
                    st.session_state["gate_ram_candidate_snapshot"] = None
                    if st.session_state.get("gate_candidate_snapshot") is cand_snap:
                        st.session_state["gate_candidate_snapshot"] = None
                    st.session_state["gate_ram_result"] = None
                    st.session_state.pop("gate_ram_forensics", None)
                    st.rerun()
            else:
                st.info("No candidate snapshot loaded. Run a live evaluation or upload a JSON snapshot below.")

            up_cand = st.file_uploader("Upload Candidate JSON", type=["json"], key="ram_upload_candidate_json")
            if up_cand is not None:
                try:
                    data = json.load(up_cand)
                    snap = EvaluationSnapshot.from_dict(data)
                    task_type_val = getattr(snap.metadata, "task_type", "classification")
                    if task_type_val == "classification":
                        st.error(f"❌ Incompatible Snapshot: This snapshot is for image classification (task_type='{task_type_val}'), not image tagging. Please switch to Image Classification (CIFAR-10) above.")
                    else:
                        ok, errs, val_snap = validate_snapshot_integrity(snap, "Candidate")
                        if ok and val_snap:
                            st.session_state["gate_ram_candidate_snapshot"] = val_snap
                            st.session_state["gate_candidate_snapshot"] = val_snap
                            st.session_state["gate_ram_result"] = None
                            st.session_state.pop("gate_ram_forensics", None)
                            st.success("Candidate snapshot loaded from JSON.")
                        else:
                            st.error(f"Invalid snapshot JSON: {'; '.join(errs)}")
                except Exception as exc:
                    st.error(f"Failed to parse JSON file: {exc}")

    # =========================================================================
    # RECONCILED RESULTS & STAGES 5 & 6 (RAM++)
    # =========================================================================
    st.divider()

    base_snap_curr: EvaluationSnapshot | None = st.session_state.get("gate_ram_baseline_snapshot")
    cand_snap_curr: EvaluationSnapshot | None = st.session_state.get("gate_ram_candidate_snapshot")

    with st.expander("⚙️ Regression Gate Thresholds & Policies", expanded=False):
        st.write("Configure allowable multi-label tagging performance shifts for RAM++ foundation models:")
        th_c1, th_c2, th_c3 = st.columns(3)
        with th_c1:
            st.markdown("**Mean Jaccard Similarity Drop**")
            w_jaccard = st.number_input("Warning Drop (%)", min_value=0.0, max_value=30.0, value=3.0, step=0.5, key="ram_th_w_jaccard")
            m_jaccard = st.number_input("Failure Drop (%)", min_value=0.0, max_value=50.0, value=8.0, step=0.5, key="ram_th_m_jaccard")

            st.markdown("**Tag Retention Drop**")
            w_ret = st.number_input("Warning Drop (%)", min_value=0.0, max_value=30.0, value=3.0, step=0.5, key="ram_th_w_retention")
            m_ret = st.number_input("Failure Drop (%)", min_value=0.0, max_value=50.0, value=8.0, step=0.5, key="ram_th_m_retention")

        with th_c2:
            st.markdown("**Tag Agreement Rate Drop**")
            w_agreement = st.number_input("Warning Drop (%)", min_value=0.0, max_value=30.0, value=2.0, step=0.5, key="ram_th_w_agreement")
            m_agreement = st.number_input("Failure Drop (%)", min_value=0.0, max_value=50.0, value=6.0, step=0.5, key="ram_th_m_agreement")

            st.markdown("**Tags Lost / Image Surge**")
            w_lost = st.number_input("Warning Surge (tags)", min_value=0.0, max_value=10.0, value=1.0, step=0.2, key="ram_th_w_lost")
            m_lost = st.number_input("Failure Surge (tags)", min_value=0.0, max_value=20.0, value=2.5, step=0.5, key="ram_th_m_lost")

        with th_c3:
            st.markdown("**New Tags / Image Surge**")
            w_new = st.number_input("Warning Surge (tags)", min_value=0.0, max_value=10.0, value=1.0, step=0.2, key="ram_th_w_new")
            m_new = st.number_input("Failure Surge (tags)", min_value=0.0, max_value=20.0, value=2.5, step=0.5, key="ram_th_m_new")

            st.markdown("**Mean Latency Increase**")
            w_lat = st.number_input("Warning Increase (ms)", min_value=0.0, max_value=500.0, value=50.0, step=10.0, key="ram_th_w_latency")
            m_lat = st.number_input("Failure Increase (ms)", min_value=0.0, max_value=2000.0, value=150.0, step=25.0, key="ram_th_m_latency")

        st.markdown("**Strict Policy Controls**")
        p_c1, p_c2, p_c3 = st.columns(3)
        with p_c1:
            enforce_cond = st.checkbox("Enforce condition equality", value=True, key="ram_th_enforce_cond", help="Rejects comparisons if dataset, sample count, or epsilon differ.")
        with p_c2:
            req_trust = st.checkbox("Require candidate trust checks PASS", value=True, key="ram_th_req_trust", help="Rejects candidate if perturbation budget, pixel range, or tensor shapes fail.")
        with p_c3:
            rej_mask = st.checkbox("Reject gradient masking WARNING", value=False, key="ram_th_rej_mask", help="Flags suspicious gradient masking signals if present.")

        st.markdown("**Semantic Consistency Policy (RAM++)**")
        sc_c1, sc_c2, sc_c3 = st.columns(3)
        with sc_c1:
            enable_semantic = st.checkbox(
                "Enable Semantic Consistency Check",
                value=True,
                key="ram_th_enable_semantic",
                help="Compares semantic tag consistency when an explicit clean/perturbed image-pair assessment is available.",
            )
        with sc_c2:
            min_semantic = st.number_input(
                "Min Semantic Consistency (%)",
                min_value=0.0,
                max_value=100.0,
                value=60.0,
                step=5.0,
                key="ram_th_min_semantic",
                disabled=not enable_semantic,
            )
        with sc_c3:
            drop_semantic = st.number_input(
                "Max Consistency Drop vs Base (%)",
                min_value=0.0,
                max_value=50.0,
                value=10.0,
                step=1.0,
                key="ram_th_drop_semantic",
                disabled=not enable_semantic,
            )

    # =========================================================================
    # SEMANTIC CONSISTENCY EVALUATION SECTION (RAM++ SINGLE-IMAGE TOOL)
    # =========================================================================
    with st.expander("🏷️ Semantic Tag Consistency Inspector (Single Image Pair)", expanded=False):
        st.write(
            "Quickly test and inspect whether adversarial perturbations alter or destroy high-level visual semantics. "
            "Runs the **RAM++ foundation model** on both the original clean image and its adversarial counterpart, "
            "extracting semantic English tags and computing Jaccard overlap, lost tags, and semantic consistency."
        )

        col_sc_img1, col_sc_img2 = st.columns(2)
        with col_sc_img1:
            clean_up = st.file_uploader(
                "Upload Clean Image (or original)",
                type=["jpg", "jpeg", "png", "webp"],
                key="ram_sc_clean_upload",
            )
        with col_sc_img2:
            adv_up = st.file_uploader(
                "Upload Adversarial Image (perturbed)",
                type=["jpg", "jpeg", "png", "webp"],
                key="ram_sc_adv_upload",
            )

        if st.button("🔍 Run Semantic Consistency Analysis (RAM++)", type="primary", key="ram_btn_run_sc_eval"):
            if clean_up is None or adv_up is None:
                st.warning("Please upload both a clean image and an adversarial image to evaluate.")
            else:
                try:
                    from evaluation.semantic_consistency import evaluate_semantic_consistency_images

                    with st.spinner("Loading RAM++ model and generating semantic tags..."):
                        ram_model, ram_preprocess, ram_device = load_ram_model()
                        img_c = Image.open(clean_up).convert("RGB")
                        img_a = Image.open(adv_up).convert("RGB")
                        sc_result = evaluate_semantic_consistency_images(
                            img_c, img_a, ram_model, ram_preprocess, device=ram_device
                        )
                        st.session_state["active_semantic_result"] = sc_result

                    st.success("✅ Semantic consistency analysis complete!")
                except Exception as exc:
                    st.error(f"Failed to execute RAM++ semantic evaluation: {exc}")

        active_sc = st.session_state.get("active_semantic_result")
        if active_sc is not None:
            st.markdown("---")
            kit.section_head("RAM++", "Semantic consistency findings", "tag stability under noise")

            min_th_val = float(st.session_state.get("ram_th_min_semantic", 60.0))
            is_pass = active_sc.semantic_consistency >= min_th_val
            if is_pass:
                st.success(
                    f"**Semantic Check: PASS ✅** — Semantic consistency is **{active_sc.semantic_consistency:.1f}%**, "
                    f"satisfying the minimum threshold of {min_th_val:.1f}%."
                )
            else:
                st.error(
                    f"**Semantic Check: FAIL ❌** — Semantic consistency is **{active_sc.semantic_consistency:.1f}%**, "
                    f"falling below the minimum threshold of {min_th_val:.1f}%."
                )

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Semantic Consistency", f"{active_sc.semantic_consistency:.1f}%")
            m_col2.metric("Jaccard Overlap Ratio", f"{active_sc.overlap_ratio:.3f}")
            m_col3.metric("Tags Lost", str(active_sc.tags_lost_count))
            m_col4.metric("New Tags Injected", str(active_sc.new_tags_count))

            t_col1, t_col2 = st.columns(2)
            with t_col1:
                st.markdown("**Clean Image Tags:**")
                st.info(", ".join(active_sc.clean_tags) if active_sc.clean_tags else "*(None)*")
                st.markdown("**Retained Overlap Tags:**")
                st.success(", ".join(active_sc.overlap_tags) if active_sc.overlap_tags else "*(None)*")
            with t_col2:
                st.markdown("**Adversarial Image Tags:**")
                st.info(", ".join(active_sc.adversarial_tags) if active_sc.adversarial_tags else "*(None)*")
                st.markdown("**Lost Tags (Destroyed by perturbation):**")
                st.error(", ".join(active_sc.lost_tags) if active_sc.lost_tags else "*(None)*")
                st.markdown("**New Tags (Injected by perturbation):**")
                st.warning(", ".join(active_sc.new_tags) if active_sc.new_tags else "*(None)*")

    can_run = base_snap_curr is not None and cand_snap_curr is not None

    if st.button("Evaluate Gate on Loaded Snapshots", type="secondary", key="ram_btn_run_gate", disabled=not can_run):
        thresholds = RegressionThresholds(
            max_jaccard_drop=float(m_jaccard),
            warn_jaccard_drop=float(w_jaccard),
            max_agreement_drop=float(m_agreement),
            warn_agreement_drop=float(w_agreement),
            max_retention_drop=float(m_ret),
            warn_retention_drop=float(w_ret),
            max_tags_lost_increase=float(m_lost),
            warn_tags_lost_increase=float(w_lost),
            max_new_tags_increase=float(m_new),
            warn_new_tags_increase=float(w_new),
            max_latency_increase=float(m_lat),
            warn_latency_increase=float(w_lat),
            enforce_condition_equality=bool(enforce_cond),
            require_trust_checks_pass=bool(req_trust),
            reject_gradient_masking=bool(rej_mask),
            enable_semantic_consistency=bool(enable_semantic),
            min_semantic_consistency=float(min_semantic),
            max_semantic_consistency_drop=float(drop_semantic),
        )
        try:
            with st.spinner("Evaluating security regression gate..."):
                res = evaluate_regression_gate(base_snap_curr, cand_snap_curr, thresholds=thresholds)
                st.session_state["gate_ram_result"] = res
                st.session_state["gate_result"] = res
        except Exception as exc:
            st.error(f"Regression gate execution failed: {exc}")

    # STAGE 5: COMPARE RESULTS
    res: RegressionGateResult | None = st.session_state.get("gate_ram_result")
    if res is not None:
        kit.section_head("Stage 5", "Security investigation & regression results", "RAM++ gate verdict")
        st.caption(
            "These are results from the last completed evaluation of the displayed snapshots. "
            "Changing model, dataset, or policy selections does not update them until you run the gate again."
        )
        render_execution_pipeline(gate_result=res)
        render_model_identity_panels(res.baseline_metadata, res.candidate_metadata)
        render_security_verdict_panel(res)

        if base_snap_curr is not None and cand_snap_curr is not None:
            render_comparative_analytics(res, base_snap_curr, cand_snap_curr)

        render_tag_impact_and_forensics(st.session_state.get("gate_ram_forensics"))

        kit.section_head("Metrics", "Comparative metric analysis", "baseline vs candidate")
        if res.metric_deltas:
            rows = []
            for k, delta in res.metric_deltas.items():
                icon = "✅ PASS" if delta.status == MetricStatus.OK else ("⚠️ WARN" if delta.status == MetricStatus.WARN else "❌ FAIL")
                sign = "+" if delta.delta > 0 else ""

                if "latency" in k:
                    unit_str = " ms"
                    fmt = ".1f"
                elif "tags" in k:
                    unit_str = " tags"
                    fmt = ".2f"
                else:
                    unit_str = "%"
                    fmt = ".2f"

                th_display = f"Max {delta.fail_threshold:{fmt}}{unit_str}" if delta.fail_threshold is not None else "N/A"
                rows.append({
                    "Metric": k,
                    "Baseline": f"{delta.baseline_value:{fmt}}{unit_str}",
                    "Candidate": f"{delta.candidate_value:{fmt}}{unit_str}",
                    "Delta (Cand - Base)": f"{sign}{delta.delta:{fmt}}{unit_str}",
                    "Status": icon,
                    "Threshold Limit": th_display,
                    "Diagnostic Explanation": delta.reason,
                })
            render_table(
                pd.DataFrame(rows),
                title="Comparative metric analysis",
                status_columns=["Status"],
                max_rows=100,
            )

        if res.failures:
            st.error("#### ❌ Critical Violations")
            for f in res.failures:
                st.write(f"- {f}")

        if res.warnings:
            st.warning("#### ⚠️ Warning-Level Findings")
            for w in res.warnings:
                st.write(f"- {w}")

        if res.passed_checks:
            with st.expander("Passed Sanity & Robustness Checks", expanded=False):
                for p in res.passed_checks:
                    st.write(f"- {p}")

        if res.condition_compatibility:
            with st.expander("Evaluation Condition Audit", expanded=False):
                audit_rows = []
                for cond, details in res.condition_compatibility.items():
                    if isinstance(details, dict):
                        audit_rows.append({
                            "Condition": cond,
                            "Baseline": str(details.get("baseline")),
                            "Candidate": str(details.get("candidate")),
                            "Compatible": "✅ YES" if details.get("matched") else "❌ NO",
                        })
                render_table(
                    pd.DataFrame(audit_rows),
                    title="Evaluation condition audit",
                    status_columns=["Compatible"],
                    max_rows=100,
                )

        if res.semantic_consistency_assessment:
            sc_info = res.semantic_consistency_assessment
            st.markdown("#### 🏷️ Semantic Consistency Assessment (RAM++)")
            sc_stat = sc_info.get("status", "UNKNOWN")
            if sc_stat == "PASS":
                st.success(f"**PASS ✅**: {sc_info.get('summary')}")
            elif sc_stat == "FAIL":
                st.error(f"**FAIL ❌**: {sc_info.get('summary')}")
            else:
                st.warning(f"**{sc_stat} ⚠️**: {sc_info.get('summary')}")

            cand_score = sc_info.get("candidate_consistency")
            if cand_score is not None:
                c_det = sc_info.get("candidate_details", {})
                st.write(
                    f"- Candidate Consistency: **{cand_score:.1f}%** (Min Threshold: {sc_info.get('min_threshold', 60.0)}%)\n"
                    f"- Tags Retained: **{len(c_det.get('overlap_tags', []))}** · "
                    f"Lost: **{c_det.get('tags_lost_count', 0)}** · "
                    f"New: **{c_det.get('new_tags_count', 0)}**"
                )

        # STAGE 6: EXPORT REPORT
        kit.section_head("Stage 6", "Export evaluation artifacts", "JSON · Markdown · snapshots")
        json_report = export_gate_report_json(res)
        md_report = export_gate_report_markdown(res)

        col_dl1, col_dl2, col_dl3, col_dl4 = st.columns(4)

        with col_dl1:
            st.download_button(
                "📥 Download JSON Gate Report",
                data=json_report,
                file_name="model_security_regression_report.json",
                mime="application/json",
                key="ram_dl_gate_json",
            )
        with col_dl2:
            st.download_button(
                "📄 Download Markdown Summary",
                data=md_report,
                file_name="model_security_regression_summary.md",
                mime="text/markdown",
                key="ram_dl_gate_md",
            )
        with col_dl3:
            if base_snap_curr:
                st.download_button(
                    "📥 Baseline Snapshot (JSON)",
                    data=json.dumps(base_snap_curr.to_dict(), indent=2),
                    file_name="baseline_evaluation_snapshot.json",
                    mime="application/json",
                    key="ram_dl_base_snap_json",
                )
        with col_dl4:
            if cand_snap_curr:
                st.download_button(
                    "📥 Candidate Snapshot (JSON)",
                    data=json.dumps(cand_snap_curr.to_dict(), indent=2),
                    file_name="candidate_evaluation_snapshot.json",
                    mime="application/json",
                    key="ram_dl_cand_snap_json",
                )


def render_regression_gate_workspace():
    kit.inject_css()
    workspace_header(
        "Model Security Regression Gate", "Model Security Regression Gate",
        "Compare model evaluation snapshots, check their conditions, and report regression signals. "
        "The evidence depends on the selected evaluation and its documented limitations.",
    )

    _gate_has_result = (
        st.session_state.get("gate_cifar_result") is not None
        or st.session_state.get("gate_ram_result") is not None
    )
    kit.workflow_rail(
        ("Family", "Configure", "Evaluate", "Verdict"),
        ("done", "done", "done", "active") if _gate_has_result else ("active", "idle", "idle", "idle"),
        ("selected", "ready", "complete", "review ready") if _gate_has_result
        else ("choose family", "pending", "pending", "pending"),
    )

    model_family = st.radio(
        "Select Model Evaluation Family",
        [
            "Image Classification (CIFAR-10)",
            "Image Tagging (RAM++)",
        ],
        index=1,
        horizontal=True,
        key="reg_gate_model_family",
        help="Switch between single-label CIFAR-10 classification robustness testing and multi-label RAM++ semantic tagging regression testing.",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_family == "Image Classification (CIFAR-10)":
        _render_cifar_regression_gate(device)
    else:
        _render_ram_regression_gate(device)


# -------------------- HEADER / NAVIGATION --------------------
WORKSPACES = [
    "RAM++ Image Tagging",
    "Security Passport & Gateway",
    "Adaptive Red-Team Orchestrator",
    "Test Your Own Image",
    "Create an Adversarial Image",
    "Dataset Tagging Robustness",
    "Gradient Masking Lab",
    "Test CIFAR-10 Dataset",
    "Model Security Regression Gate",
    "Defense Verification Lab",
    "🛡️ Semantic Security Firewall",
    "Runtime Monitoring",
]

# Team split: Red Team exposes every attack surface, Blue Team every defence
# and governance surface.  The mission rail only lists the active team.
TEAM_WORKSPACES = {
    "Red Team": [
        "RAM++ Image Tagging",
        "Adaptive Red-Team Orchestrator",
        "Test Your Own Image",
        "Create an Adversarial Image",
        "Dataset Tagging Robustness",
        "Gradient Masking Lab",
        "Test CIFAR-10 Dataset",
    ],
    "Blue Team": [
        "Security Passport & Gateway",
        "Model Security Regression Gate",
        "Defense Verification Lab",
        "🛡️ Semantic Security Firewall",
        "Runtime Monitoring",
    ],
}
TEAM_MODES = list(TEAM_WORKSPACES)
TEAM_CAPTIONS = {
    "Red Team": "ATTACK SURFACES · RECON · ROBUSTNESS",
    "Blue Team": "DEFENCE · GOVERNANCE · MONITORING",
}


def _on_team_mode_change() -> None:
    """Reset the mission selection when the team switch changes."""
    st.session_state.pop("ms_mission", None)


mode = team_switcher(
    TEAM_MODES,
    default="Red Team",
    key="ms_team_mode",
    on_change=_on_team_mode_change,
)
team_workspaces = TEAM_WORKSPACES.get(mode, WORKSPACES)
if st.session_state.get("ms_mission") not in team_workspaces:
    st.session_state["ms_mission"] = team_workspaces[0]
sidebar_header(len(team_workspaces))
page = st.sidebar.radio(
    "Missions",
    team_workspaces,
    key="ms_mission",
    label_visibility="collapsed",
)
st.sidebar.caption(TEAM_CAPTIONS.get(mode, ""))
sidebar_extra_link("/ResNet_50_Diagnostics", "R50", "ResNet-50 Diagnostics")
apply_theme(page, team=mode)
family = (
    "CIFAR-10" if page in ("Test CIFAR-10 Dataset", "Defense Verification Lab")
    else "RAM++ / CIFAR-10" if page == "Model Security Regression Gate"
    else "RAM++ · BLUE TEAM" if page == "Security Passport & Gateway"
    else "RAM++ · RED TEAM" if page == "Adaptive Red-Team Orchestrator"
    else "RAM++"
)
topbar(page, family=family, team=mode)


# -------------------- OPTION 0: BLUE TEAM SECURITY PASSPORT & GATEWAY --------------------
if page == "Security Passport & Gateway":
    from blue_team.ui import render_blue_team_passport_workspace

    render_blue_team_passport_workspace()


# -------------------- OPTION 0B: ADAPTIVE RED-TEAM ORCHESTRATOR --------------------
elif page == "Adaptive Red-Team Orchestrator":
    from orchestrator.ui import render_red_team_mission_lab

    workspace_header(
        page,
        "Adaptive Red-Team Orchestrator",
        "Autonomous FGSM/PGD tag-suppression mission lab with Swin-L forensic heatmaps, "
        "replay audit, batch analytics, and Blue Team evidence export.",
    )
    render_red_team_mission_lab(embedded=True)


# -------------------- OPTION 1: TEST OWN IMAGE --------------------
elif page == "Test Your Own Image":
    render_probe_workspace(run_probe_inference)


# -------------------- OPTION 2: CREATE ADVERSARIAL IMAGE --------------------
elif page == "Create an Adversarial Image":
    render_adversarial_workspace(
        run_adversarial_image,
        get_mapping,
        ATLAS_RELEASE,
    )


# -------------------- OPTION 3: DATASET TAGGING ROBUSTNESS --------------------
elif page == "Dataset Tagging Robustness":
    kit.inject_css()
    workspace_header(
        page, "Dataset Tagging Robustness & Gradient Masking Diagnostics",
        "Audit RAM++ across a whole annotated image set and diagnose gradient masking.",
    )
    _ram_has_results = st.session_state.get("ram_eval_results") is not None
    kit.workflow_rail(
        ("Ingest", "Attest", "Evaluate", "Review"),
        ("done", "done", "done", "active") if _ram_has_results else ("active", "idle", "idle", "idle"),
        ("dataset configured", "confirmed", "complete", "review ready") if _ram_has_results
        else ("locate dataset", "pending", "pending", "pending"),
    )
    st.caption(
        "Evaluates RAM++ multi-label tagging robustness against user-supplied JSON annotations "
        "loaded via TaggedImageDataset. No synthetic random-noise fallback is used. "
        "Limitation: any RAM++ vocabulary tag not listed for an image is treated as a negative (absent) label, "
        "and code cannot independently verify annotation truth or exhaustiveness."
    )

    kit.section_head("01 / Ingest", "Dataset source", "TaggedImageDataset · JSON annotations")
    ds_col1, ds_col2, ds_col3 = st.columns([2, 2, 1])
    with ds_col1:
        annotation_path_input = st.text_input(
            "Annotation JSON path (TaggedImageDataset)",
            value="data/annotations.json",
            key="ds_annotation_path",
        )
    with ds_col2:
        image_dir_input = st.text_input(
            "Image directory path",
            value="data/images",
            key="ds_image_dir",
        )
    with ds_col3:
        requested_samples = st.number_input(
            "Max samples",
            min_value=1,
            max_value=64,
            value=8,
            step=1,
            key="ds_max_samples",
        )

    ann_path_str = annotation_path_input.strip()
    img_dir_str = image_dir_input.strip()
    ann_path_obj = Path(ann_path_str) if ann_path_str else None
    img_dir_obj = Path(img_dir_str) if img_dir_str else None

    def _sha256_bytes_safe(path_obj: Path):
        try:
            import hashlib as _hashlib
            h = _hashlib.sha256()
            with path_obj.open("rb") as _f:
                for _chunk in iter(lambda: _f.read(65536), b""):
                    h.update(_chunk)
            return h.hexdigest()
        except OSError:
            return None

    dataset_available = False
    dataset_preview_count = 0
    dataset_status_msg = ""
    ann_fingerprint = None
    selected_images_fingerprint = ()

    if ann_path_obj is None or not ann_path_obj.is_file():
        dataset_status_msg = (
            f"Annotated dataset unavailable: annotation JSON not found at '{ann_path_str}'. "
            "Provide a JSON file mapping image filenames to lists of exhaustive RAM++ tags "
            '(e.g. {"sample.jpg": ["dog", "grass"]}) and a matching image directory.'
        )
    elif img_dir_obj is None or not img_dir_obj.is_dir():
        dataset_status_msg = (
            f"Annotated dataset unavailable: image directory not found at '{img_dir_str}'."
        )
    else:
        try:
            ann_fingerprint = _sha256_bytes_safe(ann_path_obj)
            with ann_path_obj.open("r", encoding="utf-8") as f:
                raw_ann = json.load(f)
            if not isinstance(raw_ann, dict) or not raw_ann:
                dataset_status_msg = (
                    f"Annotation file '{ann_path_str}' must be a non-empty JSON object "
                    "mapping filenames to tag lists."
                )
            else:
                dataset_available = True
                dataset_preview_count = len(raw_ann)
                resolved_img_dir = img_dir_obj.resolve()
                selected_keys = list(raw_ann.keys())[: int(requested_samples)]
                img_fps = []
                for _fname in selected_keys:
                    if not isinstance(_fname, str) or not _fname:
                        img_fps.append((str(_fname), None))
                        continue
                    try:
                        _candidate = (resolved_img_dir / _fname).resolve()
                        _candidate.relative_to(resolved_img_dir)
                        img_fps.append((_fname, _sha256_bytes_safe(_candidate) if _candidate.is_file() else None))
                    except Exception:
                        img_fps.append((_fname, None))
                selected_images_fingerprint = tuple(img_fps)
        except Exception as exc:
            dataset_status_msg = f"Failed to parse annotation JSON '{ann_path_str}': {exc}"

    if dataset_available:
        planned_count = min(int(requested_samples), dataset_preview_count)
        st.info(
            f"Annotated dataset configured: `{ann_path_str}` ({dataset_preview_count} entries) "
            f"with images in `{img_dir_str}`. Up to {planned_count} sample(s) will be schema-checked "
            "against the RAM++ tag vocabulary on run. Note: unlisted vocabulary tags are treated as negatives (absent); "
            "code cannot independently verify annotation truth or completeness."
        )
    else:
        st.warning(dataset_status_msg)

    attestation_input = (
        ann_path_str,
        img_dir_str,
        int(requested_samples),
        ann_fingerprint,
        selected_images_fingerprint,
    )
    if st.session_state.get("ds_attestation_input") != attestation_input:
        st.session_state["ds_annotations_confirmed"] = False
        st.session_state["ds_attestation_input"] = attestation_input

    annotations_confirmed = st.checkbox(
        "I confirm that these JSON annotations are complete and trustworthy for all RAM++ vocabulary classes "
        "(unlisted vocabulary tags are treated as negatives).",
        value=False,
        key="ds_annotations_confirmed",
    )

    kit.section_head("02 / Attack", "Evaluation settings", "L∞ · FGSM + PGD")
    dataset_epsilon_pixels = st.slider(
        "Attack epsilon (pixel levels / 255)", min_value=1, max_value=16, value=4, key="ds_eps"
    )
    dataset_epsilon = dataset_epsilon_pixels / 255.0
    dataset_pgd_steps = st.slider("PGD steps", min_value=1, max_value=20, value=10, key="ds_pgd")
    dataset_checkpoint = get_ram_plus_paths()["checkpoint_path"]
    dataset_checkpoint_stat = dataset_checkpoint.stat() if dataset_checkpoint.is_file() else None
    dataset_config = (
        dataset_epsilon_pixels,
        dataset_pgd_steps,
        ann_path_str,
        img_dir_str,
        int(requested_samples),
        bool(annotations_confirmed),
        ann_fingerprint,
        selected_images_fingerprint,
        str(dataset_checkpoint),
        (dataset_checkpoint_stat.st_size, dataset_checkpoint_stat.st_mtime_ns) if dataset_checkpoint_stat else None,
    )
    if st.session_state.get("ram_eval_config") != dataset_config:
        st.session_state.pop("ram_eval_results", None)
        st.session_state.pop("ram_diag_results", None)

    if st.button("Run Multi-Label Evaluation & Diagnostics", type="primary"):
        st.session_state.pop("ram_eval_results", None)
        st.session_state.pop("ram_diag_results", None)

        if not dataset_available:
            st.error(
                f"{dataset_status_msg} Evaluation did not run because synthetic "
                "random-noise fallback is disabled."
            )
            st.stop()

        if not annotations_confirmed:
            st.error(
                "Evaluation did not run: you must explicitly confirm that the JSON annotations "
                "are complete and trustworthy for all RAM++ vocabulary classes before reporting "
                "exact-match accuracy (unlisted tags are treated as negatives)."
            )
            st.stop()

        missing_selected = [fname for fname, fhash in selected_images_fingerprint if fhash is None]
        if missing_selected:
            st.error(
                f"Annotated dataset unavailable: selected image(s) missing or outside '{img_dir_str}': "
                f"{', '.join(missing_selected[:5])}."
            )
            st.stop()

        model, device, tag_list, class_threshold, transform = get_model_or_stop()

        try:
            tagged_dataset = TaggedImageDataset(
                annotation_path=ann_path_str,
                image_dir=img_dir_str,
                tag_list=tag_list,
                transform=transform,
            )
            loaded_count = min(int(requested_samples), len(tagged_dataset))
            if loaded_count <= 0:
                raise ValueError("Annotated dataset contains 0 samples.")

            loaded_images = []
            loaded_labels = []
            for idx in range(loaded_count):
                img_tensor, label_tensor = tagged_dataset[idx]
                loaded_images.append(img_tensor)
                loaded_labels.append(label_tensor)

            test_images = torch.stack(loaded_images).to(device)
            test_labels = torch.stack(loaded_labels).to(device)
        except Exception as exc:
            st.error(f"Dataset validation failed: {exc}")
            st.stop()

        with st.spinner("Evaluating multi-label batch and computing gradient masking suite..."):
            results = evaluate_attack_ensemble(
                model=model,
                images=test_images,
                labels=test_labels,
                epsilon=dataset_epsilon,
                alpha=min(1 / 255, dataset_epsilon),
                pgd_steps=dataset_pgd_steps,
                multi_label=True,
                threshold=class_threshold,
            )

            diag_res = analyze_gradient_masking(
                model=model,
                images=test_images,
                labels=test_labels,
                epsilon=dataset_epsilon,
                alpha=min(1 / 255, dataset_epsilon),
                pgd_steps=dataset_pgd_steps,
                pgd_restarts=2,
                run_random_search=True,
                multi_label=True,
                threshold=class_threshold,
            )
            diag_res["provenance"] = {
                "model": "RAM++",
                "checkpoint": str(dataset_checkpoint),
                "input_source": f"TaggedImageDataset ({loaded_count} schema-checked images)",
                "annotation_path": ann_path_str,
                "image_dir": img_dir_str,
                "annotation_sha256": ann_fingerprint,
                "loaded_sample_count": loaded_count,
                "dataset_total_samples": len(tagged_dataset),
                "annotation_completeness_confirmed": True,
                "annotation_limitation": (
                    "Unlisted vocabulary tags are treated as negative (0); JSON annotation completeness "
                    "and truth are user-attested and cannot be independently verified by code."
                ),
                "reference": "User-attested multi-label annotations loaded via TaggedImageDataset",
                "metric_definition": "Exact-match multi-label accuracy across all RAM++ vocabulary tags",
                "epsilon": dataset_epsilon,
                "pgd_steps": dataset_pgd_steps,
            }

            st.session_state["ram_eval_results"] = results
            st.session_state["ram_diag_results"] = diag_res
            st.session_state["ram_eval_config"] = dataset_config

    if st.session_state.get("ram_eval_results") is not None:
        res = st.session_state["ram_eval_results"]
        diag = st.session_state["ram_diag_results"]
        prov = diag.get("provenance", {})

        kit.section_head(
            "03 / Batch evaluation",
            "Multi-label ground-truth robustness",
            f"{prov.get('loaded_sample_count', 'N/A')} samples · ε {dataset_epsilon_pixels}/255",
        )
        st.caption(
            f"Model: RAM++ ({prov.get('checkpoint', dataset_checkpoint)}); "
            f"source: {prov.get('input_source', 'TaggedImageDataset')}; "
            f"annotations: {prov.get('annotation_path', ann_path_str)}; "
            f"images: {prov.get('image_dir', img_dir_str)}; "
            f"samples: {prov.get('loaded_sample_count', 'N/A')} / "
            f"{prov.get('dataset_total_samples', 'N/A')}; "
            f"epsilon: {dataset_epsilon_pixels}/255; PGD steps: {dataset_pgd_steps}. "
            "Metrics measure exact-match multi-label accuracy against user-attested TaggedImageDataset annotations "
            "(unlisted vocabulary tags are treated as negatives)."
        )
        worst_asr = res.get("worst_case_attack_success_rate")
        worst_asr_display = (
            f"{worst_asr:.2f}%"
            if worst_asr is not None
            else "Unavailable (0 clean-correct)"
        )
        kit.metrics_strip(
            [
                ("Clean exact-match", f"{res['clean_accuracy']:.2f}%", "before attack", ""),
                ("FGSM exact-match", f"{res['fgsm_accuracy']:.2f}%", "single-step attack", ""),
                ("PGD exact-match", f"{res['pgd_accuracy']:.2f}%", "iterative attack", ""),
                ("Worst-case ASR", worst_asr_display, "across tested attacks", "amber"),
            ]
        )
        if res.get("initially_correct_count") == 0:
            total_images = res.get("total_images", prov.get("loaded_sample_count", "unknown"))
            st.warning(
                f"No images matched their annotations exactly before attack (0/{total_images}). "
                "Attack success rates are therefore undefined, not zero. Exact-match scoring compares "
                "every RAM++ vocabulary tag, so incomplete or non-exhaustive annotations can cause "
                "this result even when the predicted tags look reasonable."
            )

        st.divider()
        kit.section_head("04 / Diagnostic verdict", "Gradient-masking diagnostics for RAM++", "heuristic signals")
        status = diag.get("status", "INCONCLUSIVE")
        summary = diag.get("summary", "")

        if status == "WARNING":
            st.warning(f"[WARNING] **STATUS: {status}**\n\n{summary}")
        elif status == "NO_STRONG_SIGNAL":
            st.success(f"[OK] **STATUS: {status}**\n\n{summary}")
        else:
            st.info(f"[INFO] **STATUS: {status}**\n\n{summary}")

        if diag.get("warning_reasons"):
            st.markdown("**Identified Warning Reasons:**")
            for r in diag["warning_reasons"]:
                st.markdown(f"- {r}")

        signals = diag.get("signals", {})
        kit.section_head("05 / Measurements", "Diagnostic measurements", "higher signal = stronger masking evidence")
        med_l2 = signals.get("gradient_health", {}).get("median_l2_norm")
        ray_slope = signals.get("loss_landscape_ray", {}).get("slope")
        p_spread = signals.get("pgd_restart_sensitivity", {}).get("spread_percentage_points")
        fgsm_pgd_delta = signals.get("fgsm_vs_pgd", {}).get("delta")
        kit.metrics_strip(
            [
                ("Median input grad L2", f"{med_l2:.4e}" if med_l2 is not None else "N/A", "input-gradient health", ""),
                ("Loss ray slope ΔL", f"{ray_slope:+.4f}" if ray_slope is not None else "N/A", "directional monotonicity", ""),
                ("PGD restart spread", f"{p_spread:.2f}%" if p_spread is not None else "N/A", "restart sensitivity", ""),
                ("FGSM vs PGD delta", f"{fgsm_pgd_delta:+.2f}%" if fgsm_pgd_delta is not None else "N/A", "attack discrepancy", ""),
            ]
        )

        # ----------------- VISUAL DIAGNOSTICS CHARTS -----------------
        kit.section_head("06 / Visual diagnostics", "Signal plots", "loss landscape · attack strength")
        vcol1, vcol2 = st.columns(2)

        with vcol1:
            ray_info = signals.get("loss_landscape_ray", {})
            alphas = ray_info.get("alphas", [])
            losses = ray_info.get("losses", [])
            if alphas and losses:
                fig_ray = go.Figure()
                fig_ray.add_trace(go.Scatter(
                    x=[f"alpha = {a:.4f}" for a in alphas],
                    y=losses,
                    mode="lines+markers",
                    line=dict(color="#38BDF8", width=3),
                    marker=dict(size=8, color="#0284C7"),
                    name="Loss along ray"
                ))
                fig_ray.update_layout(
                    title="1D Loss Landscape along Gradient Ray: clamp(x + alpha * sign(grad_x L))",
                    xaxis_title="Step Size alpha",
                    yaxis_title="Loss",
                    template="modelshield",
                    height=320,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                render_plotly(fig_ray)
            else:
                st.info("Loss ray data not available.")

        with vcol2:
            strength_info = signals.get("attack_strength_consistency", {})
            steps_list = strength_info.get("step_sweep", {}).get("steps", [])
            asrs_list = strength_info.get("step_sweep", {}).get("success_rates", [])
            if steps_list and asrs_list:
                fig_str = go.Figure()
                fig_str.add_trace(go.Scatter(
                    x=[f"{s} steps" for s in steps_list],
                    y=asrs_list,
                    mode="lines+markers",
                    line=dict(color="#e8a33d", width=2),
                    marker=dict(size=6, color="#e8a33d"),
                    name="PGD ASR"
                ))
                fig_str.update_layout(
                    title="Attack Strength Trajectory (PGD Step Count)",
                    xaxis_title="PGD Iterations",
                    yaxis_title="Attack Success Rate (%)",
                    template="modelshield",
                    height=320,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                render_plotly(fig_str)
            else:
                st.info("Attack trajectory data not available.")

        # ----------------- DETAILED SIGNAL BREAKDOWN ACCORDION -----------------
        kit.section_head("07 / Signal breakdown", "Detailed diagnostics", "six independent checks")
        for sig_idx, (sig_key, sig_title) in enumerate([
            ("gradient_health", "Signal 1: Input Gradient Health & Numerical Sanity"),
            ("loss_landscape_ray", "Signal 2: 1D Loss Landscape Directional Monotonicity"),
            ("pgd_restart_sensitivity", "Signal 3: PGD Random Restart Sensitivity"),
            ("attack_strength_consistency", "Signal 4: Attack Strength Consistency (Steps & Epsilon)"),
            ("fgsm_vs_pgd", "Signal 5: FGSM vs Iterative PGD Comparison"),
            ("gradient_free_baseline", "Signal 6: Zero-Order (Gradient-Free) Random Search Baseline"),
        ], start=1):
            s_data = signals.get(sig_key, {})
            s_status = s_data.get("status", "N/A")
            badge = "[OK]" if s_status == "OK" else ("[SUSPICIOUS]" if s_status == "SUSPICIOUS" else "[INFO]")
            with st.expander(f"{badge} {sig_title} - [{s_status}]"):
                st.write(f"**Status:** {s_status}")
                if "details" in s_data:
                    st.write(f"**Details:** {s_data['details']}")
                st.json(s_data)

        st.caption(
            "This is a heuristic diagnostic and does not prove the presence or absence of gradient masking. "
            "Results apply strictly to the evaluated sample batch, threat model (Linf), and attack configurations."
        )

        dcol1, dcol2 = st.columns(2)
        with dcol1:
            st.download_button(
                "Download Diagnostic Report (JSON)",
                data=json.dumps(diag, indent=2),
                file_name="ram_plus_gradient_masking_report.json",
                mime="application/json",
            )
        with dcol2:
            summary_df = pd.DataFrame([{
                "Status": diag.get("status"),
                "Input": prov.get("input_source", "TaggedImageDataset"),
                "Annotation Path": prov.get("annotation_path", ann_path_str),
                "Loaded Samples": prov.get("loaded_sample_count"),
                "Reference": prov.get("reference", "User-attested annotations"),
                "Checkpoint": str(dataset_checkpoint),
                "Epsilon": dataset_epsilon,
                "PGD Steps": dataset_pgd_steps,
                "Clean Exact-Match Accuracy": f"{res['clean_accuracy']:.2f}%",
                "FGSM Exact-Match Accuracy": f"{res['fgsm_accuracy']:.2f}%",
                "PGD Exact-Match Accuracy": f"{res['pgd_accuracy']:.2f}%",
                "Worst-Case Attack Success Rate": worst_asr_display,
            }])
            st.download_button(
                "Download Diagnostic Summary (CSV)",
                data=summary_df.to_csv(index=False),
                file_name="ram_plus_diagnostic_summary.csv",
                mime="text/csv",
            )

# -------------------- OPTION 4: GRADIENT MASKING LAB --------------------
elif page == "Gradient Masking Lab":
    kit.inject_css()
    workspace_header(
        "Gradient Masking Lab", "Gradient Masking Lab (Controlled Simulation)",
        "Evaluate the controlled input-quantization pipeline with RAM++ multi-label tagging, "
        "comparing standard PGD against BPDA-assisted PGD.",
    )

    _sim_has_results = st.session_state.get("ram_sim_out") is not None
    kit.workflow_rail(
        ("Ingest", "Configure", "Simulate", "Review"),
        ("done", "done", "done", "active") if _sim_has_results else ("active", "idle", "idle", "idle"),
        ("images ready", "configured", "complete", "review ready") if _sim_has_results
        else ("select images", "sidebar options", "pending", "pending"),
    )

    kit.section_head("01 / Ingest", "Input test images", "up to 4 images · demo fallback")
    st.write("Upload up to 4 custom images to audit, or leave empty to automatically load the 4 project demo photos (`demo1.jpg` – `demo4.jpg`).")
    sim_uploaded_files = st.file_uploader(
        "Upload images for gradient-masking audit (up to 4)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="sim_image_upload",
    )

    with st.sidebar:
        st.subheader("Simulation Options")
        model_mode = st.radio(
            "Evaluation Model Mode",
            ["Full RAM++ Swin-Large Backbone (3.0 GB)", "Fast Diagnostic Simulation (Offline Mock)"],
            index=0,
            help="Full RAM++ Swin-Large evaluates the real 4,585 open-vocabulary tag list from the pretrained 3.01 GB model weights.",
        )
        sim_levels = st.selectbox("Quantization levels", [4, 8, 16, 32], index=1)
        sim_eps_pixels = st.slider("Attack epsilon / 255", min_value=1, max_value=16, value=8)
        sim_steps = st.slider("PGD steps", min_value=2, max_value=10, value=3)
        sim_record_replay = st.checkbox(
            "Record attack replay", value=True, key="sim_record_replay",
            help="Stores recorded attack images in memory; no additional model inference is needed.",
        )

    if "Fast Diagnostic" in model_mode:
        st.warning(
            "Offline mock demonstration: the model has random weights and is not RAM++. "
            "Its results do not measure RAM++ behavior."
        )

    demo_dir = get_ram_plus_paths()["ram_root"] / "upstream" / "images" / "demo"
    demo_paths = [demo_dir / f"demo{i}.jpg" for i in range(1, 5)]
    if sim_uploaded_files:
        image_identity = tuple(
            (uf.name, hashlib.sha256(uf.getvalue()).hexdigest())
            for uf in sim_uploaded_files[:4]
        )
        input_source = "Uploaded images"
    else:
        image_identity = tuple(
            (str(path), hashlib.sha256(path.read_bytes()).hexdigest())
            for path in demo_paths if path.is_file()
        )
        input_source = "Installed demo images" if image_identity else "No images available"
    checkpoint = get_ram_plus_paths()["checkpoint_path"]
    checkpoint_stat = checkpoint.stat() if checkpoint.is_file() and "Fast Diagnostic" not in model_mode else None
    sim_signature = (
        model_mode, sim_levels, sim_eps_pixels, sim_steps, sim_record_replay, input_source, image_identity,
        str(checkpoint) if checkpoint_stat else None,
        (checkpoint_stat.st_size, checkpoint_stat.st_mtime_ns) if checkpoint_stat else None,
    )
    if st.session_state.get("sim_run_signature") != sim_signature:
        for key in ("ram_sim_out", "sim_model_mode_used", "sim_tag_list", "sim_raw_images",
                    "sim_pgd_images", "sim_bpda_images", "sim_attack_replay", "sim_replay_sample",
                    "sim_replay_step", "sim_run_signature", "sim_input_source"):
            st.session_state.pop(key, None)

    simulation_button = (
        "Run Offline Mock Simulation" if "Fast Diagnostic" in model_mode
        else "Run RAM++ Simulation"
    )
    simulation_clicked = st.button(simulation_button, type="primary")

    kit.section_head(
        "02 / Checks",
        "Live experiment checks",
        "bounds · domain · tensor invariants",
    )
    st.caption(
        "Measured during this run. Bounds and output checks apply to the returned attack images; "
        "a successful check is not a security certification."
    )
    proof_slot = st.empty()
    if not simulation_clicked:
        saved_cards = st.session_state.get("ram_sim_out", {}).get("proof_cards")
        if saved_cards:
            render_simulation_proof_cards(proof_slot, saved_cards)
        else:
            proof_slot.info("Run the simulation to see its checks as they complete.")

    if simulation_clicked:
        st.session_state.pop("ram_sim_out", None)
        st.session_state.pop("sim_run_signature", None)
        if not image_identity:
            st.error("No input images are available. Upload images or install the RAM++ demo photos.")
            st.stop()
        with st.spinner("Processing test images and running controlled simulation..."):
            if "Fast Diagnostic" in model_mode:
                model, device, tag_list, class_threshold, transform = load_ram_plus_mock_model()
            else:
                model, device, tag_list, class_threshold, transform = get_model_or_stop()

            from torchvision import transforms
            to_tensor_384 = transforms.Compose([
                transforms.Resize((384, 384)),
                transforms.ToTensor(),
            ])

            # Prepare test image batch (from upload or fallback demo photos)
            batch_tensors = []
            preview_pils = []

            if sim_uploaded_files and len(sim_uploaded_files) > 0:
                for uf in sim_uploaded_files[:4]:
                    pil_img = Image.open(uf).convert("RGB")
                    preview_pils.append(pil_img)
                    batch_tensors.append(to_tensor_384(pil_img))
            else:
                for dp in demo_paths:
                    if dp.is_file():
                        pil_img = Image.open(dp).convert("RGB")
                        preview_pils.append(pil_img)
                        batch_tensors.append(to_tensor_384(pil_img))

            batch_imgs = torch.stack(batch_tensors).to(device)

            sim_sample_count = batch_imgs.shape[0]
            sim_pipeline = _HardQuantizedPipeline(model, levels=sim_levels)
            with torch.no_grad():
                thresh = class_threshold.to(device) if isinstance(class_threshold, torch.Tensor) else class_threshold
                test_labels = (sim_pipeline(batch_imgs).sigmoid() > thresh).float()

            latest_cards = []

            def show_progress(cards):
                latest_cards[:] = cards
                render_simulation_proof_cards(proof_slot, cards)

            try:
                sim_out, tb = run_masking_simulation(
                    model=model,
                    images=batch_imgs,
                    labels=test_labels,
                    quantization_levels=sim_levels,
                    epsilon=sim_eps_pixels / 255.0,
                    alpha=min(1 / 255, sim_eps_pixels / 255.0),
                    pgd_steps=sim_steps,
                    sample_cap=sim_sample_count,
                    min_eligible=1,
                    multi_label=True,
                    threshold=class_threshold,
                    return_tensors=True,
                    progress_callback=show_progress,
                    record_replay=sim_record_replay,
                )
            except Exception as exc:
                for card in latest_cards:
                    if card["status"] in ("PENDING", "RUNNING"):
                        card.update(status="INCONCLUSIVE", details="Not completed because the simulation stopped.")
                if latest_cards:
                    render_simulation_proof_cards(proof_slot, latest_cards)
                st.error(f"Simulation stopped before completion: {exc}")
                st.stop()

            # Retrieve attack tensors computed directly during simulation (avoids duplicate PGD/BPDA loops!)
            pgd_adv_imgs = tb["pgd_images"]
            bpda_adv_imgs = tb["bpda_images"]

            # Cache images and attack outputs for interactive visual inspection
            st.session_state["ram_sim_out"] = sim_out
            st.session_state["sim_model_mode_used"] = model_mode
            st.session_state["sim_tag_list"] = tag_list
            st.session_state["sim_raw_images"] = batch_imgs.detach().cpu()
            st.session_state["sim_pgd_images"] = pgd_adv_imgs
            st.session_state["sim_bpda_images"] = bpda_adv_imgs
            st.session_state["sim_attack_replay"] = tb["replay"]
            st.session_state["sim_run_signature"] = sim_signature
            st.session_state["sim_input_source"] = input_source

    if st.session_state.get("ram_sim_out") is not None:
        so = st.session_state["ram_sim_out"]
        val = so.get("simulation_validation", {})
        det = so.get("detector_result", {})
        meas = so.get("measurements", {})
        atks = meas.get("attacks", {})

        st.caption(
            f"Model: {st.session_state['sim_model_mode_used']}; "
            f"input: {st.session_state['sim_input_source']} ({meas.get('sample_count')} images); "
            f"quantization: {sim_levels} levels; epsilon: {sim_eps_pixels}/255; "
            f"PGD steps: {sim_steps}."
        )
        if "Fast Diagnostic" in model_mode:
            st.warning("These results use a randomly initialized mock model, not pretrained RAM++.")
        else:
            st.caption(f"Checkpoint: {checkpoint}")
        if image_identity:
            st.caption(
                "Images (SHA-256 prefix): "
                + ", ".join(f"{Path(name).name} ({digest[:12]})" for name, digest in image_identity)
            )
        st.caption(
            "The clean tag set is the attack reference, not ground truth. "
            "A tag change is not a measured classification accuracy."
        )

        p1, p2 = st.columns(2)
        with p1:
            kit.section_head("03 / Validation", "Simulation validation", "pipeline invariants")
            st.info(f"Status: **{val.get('status')}** — {val.get('summary')}")
        with p2:
            kit.section_head("04 / Detector", "Detector verdict", "masking heuristics")
            st.warning(f"Status: **{det.get('status')}** — {det.get('summary')}")
        st.caption(
            "The detector runs its own random-start PGD; the simulation attack rates below use "
            "non-random starts, so their results can differ. The detector uses quantized clean "
            "predictions as reference labels, not ground truth."
        )

        kit.section_head("05 / Attack rates", "Standard vs BPDA", "the controlled comparison")
        b1, b2, b3 = st.columns(3)
        for col, name, key in (
            (b1, "Standard FGSM ASR", "fgsm"),
            (b2, "Standard PGD ASR", "pgd"),
            (b3, "BPDA PGD ASR", "bpda_pgd"),
        ):
            value = atks.get(key, {}).get("asr")
            col.metric(name, f"{value}%" if value is not None else "Not available")

        kit.section_head("06 / Replay", "Attack replay", "recorded steps · no model rerun")
        replay = st.session_state.get("sim_attack_replay")
        replay_audits = meas.get("sample_audits", [])
        if not replay:
            st.info("Replay is unavailable. Enable recording and run the simulation to capture attack steps.")
        elif len(replay["pgd"]) != len(replay["bpda"]) or not replay["bpda_best_steps"]:
            st.warning("The recorded attack steps are incomplete; replay is unavailable.")
        else:
            st.caption(
                "Recorded during the original attacks, without rerunning the model. "
                "Tag changes use the quantized clean predictions as reference, not ground truth. "
                "Playback ends at the final step; use the slider to inspect any step."
            )
            sample = st.selectbox(
                "Replay image", range(1, len(replay_audits) + 1), key="sim_replay_sample",
                format_func=lambda value: f"Image {value}",
            ) - 1
            max_step = len(replay["pgd"]) - 1
            st.caption(
                f"BPDA returned the highest-loss candidate at step {replay['bpda_best_steps'][sample]} "
                "for this image; the final replay step may differ from that selected result. "
                "Gradient norms are from the batch-mean loss at the displayed step."
            )
            slider_slot = st.empty()
            play_replay = st.button("Play attack replay", key="sim_replay_play")
            replay_placeholder = st.empty()
            legend_colors = ", ".join(to_hex(REPLAY_COLORMAP(i / 10)) for i in range(11))
            st.markdown(
                f'<div role="img" aria-label="Heatmap color scale from zero to the perturbation budget" '
                f'style="height:12px; border-radius:4px; background:linear-gradient(to right,{legend_colors});"></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Heatmap scale: 0 to epsilon ({sim_eps_pixels}/255 = {sim_eps_pixels / 255.0:.6g}). "
                "Color shows the largest absolute RGB-channel change at each pixel; values above epsilon are clipped."
            )
            st.markdown("**Recorded attack progress**")
            st.caption(
                "The dotted line marks the selected step; the red dashed line is the perturbation budget. "
                "The final step has no gradient measurement."
            )
            gradient_chart, deviation_chart = replay_charts(
                replay, st.session_state["sim_raw_images"][sample], sample,
                sim_eps_pixels / 255.0, st.session_state.get("sim_replay_step", 0),
            )
            chart_slot = st.empty()

            def show_replay_step(replay_step):
                render_attack_replay(
                    replay_placeholder, replay, replay_step, sample,
                    st.session_state["sim_raw_images"], replay_audits[sample]["clean_preds_bin"],
                    st.session_state["sim_tag_list"], sim_eps_pixels / 255.0,
                )
                for chart in (gradient_chart, deviation_chart):
                    chart.layout.shapes[-1].update(x0=replay_step, x1=replay_step)
                with chart_slot.container():
                    gradient_col, deviation_col = st.columns(2)
                    with gradient_col:
                        render_plotly(gradient_chart)
                    with deviation_col:
                        render_plotly(deviation_chart)

            if play_replay:
                slider_slot.caption("Playing recorded steps...")
                for replay_step in range(max_step + 1):
                    show_replay_step(replay_step)
                    if replay_step < max_step:
                        time.sleep(0.7)
                st.session_state["sim_replay_step"] = max_step
            step = slider_slot.slider("Attack step", 0, max_step, 0, key="sim_replay_step")
            if not play_replay:
                show_replay_step(step)

        # ----------------- SIMULATION VISUAL CHARTS -----------------
        kit.section_head("07 / Visual analytics", "Attack rates & loss landscape", "PGD · BPDA · gradient ray")
        scol1, scol2 = st.columns(2)

        with scol1:
            # Bar chart comparing attacks
            attacks_names = ["Standard FGSM", "Standard PGD", "BPDA-Assisted PGD"]
            asr_values = [
                atks.get('fgsm', {}).get('asr'),
                atks.get('pgd', {}).get('asr'),
                atks.get('bpda_pgd', {}).get('asr'),
            ]
            if all(value is not None for value in asr_values):
                fig_attacks = go.Figure(data=[
                    go.Bar(
                        x=attacks_names,
                        y=asr_values,
                        marker_color=["#5cc8d7", "#e8a33d", "#ff5c5c"],
                        text=[f"{v:.1f}%" for v in asr_values],
                        textposition="auto",
                    )
                ])
                fig_attacks.update_layout(
                    title="Attack success rates",
                    yaxis_title="Attack Success Rate (%)",
                    template="modelshield",
                    height=320,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                render_plotly(fig_attacks)
            else:
                st.info("Attack success comparison is unavailable because one or more attacks were not measured.")

        with scol2:
            # 1D loss landscape ray
            sim_signals = det.get("signals", {})
            ray_data = sim_signals.get("loss_landscape_ray", {})
            alphas = ray_data.get("alphas", [])
            masked_losses = ray_data.get("losses", [])
            bpda_losses = ray_data.get("bpda_losses", [])
            if ray_data.get("bpda_status") == "ERROR":
                st.warning(ray_data.get("bpda_details", "BPDA loss ray failed."))

            fig_ray = go.Figure()
            if alphas and masked_losses:
                # Alpha formatted as epsilon steps
                alpha_labels = [f"{a * 255:.1f}/255" for a in alphas]
                
                # Masked Loss Line (Flat or erratic)
                fig_ray.add_trace(go.Scatter(
                    x=alpha_labels,
                    y=masked_losses,
                    mode="lines+markers",
                    name="Masked Defense (Ordinary Grad)",
                    line=dict(color="#ff5c5c", width=2, dash="dash"),
                    marker=dict(size=6, symbol="circle"),
                ))
                
                # BPDA Loss Line (Climbing curve if available)
                if bpda_losses and len(bpda_losses) == len(alphas):
                    fig_ray.add_trace(go.Scatter(
                        x=alpha_labels,
                        y=bpda_losses,
                        mode="lines+markers",
                        name="BPDA Adaptive Grad (Bypass)",
                        line=dict(color="#46c46f", width=2),
                        marker=dict(size=6, symbol="diamond"),
                    ))

                fig_ray.update_layout(
                    title="1D Loss Landscape Ray",
                    xaxis_title="Step Distance along Gradient Direction (α)",
                    yaxis_title="Cross-Entropy / BCE Loss",
                    template="modelshield",
                    height=320,
                    margin=dict(l=20, r=20, t=40, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                render_plotly(fig_ray)
            else:
                # Fallback to gradient norm comparison chart
                g_checks = meas.get("gradient_checks", {})
                ord_norm = g_checks.get("ordinary_gradient_norm")
                bpda_norm = g_checks.get("bpda_gradient_norm")
                if ord_norm is not None and bpda_norm is not None:
                    fig_grad = go.Figure(data=[
                        go.Bar(
                            x=["Masked (Quantized) Grad L2", "BPDA Straight-Through Grad L2"],
                            y=[ord_norm, bpda_norm],
                            marker_color=["#5b6b77", "#46c46f"],
                            text=[f"{ord_norm:.2e}", f"{bpda_norm:.2e}"],
                            textposition="auto",
                        )
                    ])
                    fig_grad.update_layout(
                        title="Input Gradient Magnitude Comparison (L2 Norm)",
                        yaxis_title="Gradient L2 Norm",
                        template="modelshield",
                        height=320,
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    render_plotly(fig_grad)
                else:
                    st.info("Loss ray and gradient norm comparison are unavailable.")

        # ----------------- LAYER 4: AUTOMATED TRUST & INTEGRITY ATTESTATION -----------------
        kit.section_head("08 / Attestation", "Mathematical integrity & sanity", "bounds · domain · tensor invariants")
        attestation = meas.get("trust_attestation", {})
        attest_status = attestation.get("status", "NOT_AVAILABLE")
        if attest_status == "ATTESTED":
            st.success("✅ **MATHEMATICAL INTEGRITY ATTESTED:** All adversary perturbation bounds, valid pixel domain constraints [0, 1], and tensor sanity invariants strictly verified.")
        else:
            st.warning(f"⚠️ Attestation status: {attest_status}")

        attest_cols = st.columns(3)
        checks = attestation.get("checks", [])
        for i, chk in enumerate(checks):
            with attest_cols[i % 3]:
                st.markdown(f"**{'✅' if chk['passed'] else '❌'} {chk['name']}**")
                st.caption(chk['description'])

        # ----------------- LAYER 1: PER-SAMPLE VISUAL TAG AUDIT -----------------
        kit.section_head("09 / Sample audit", "Tag & adversarial inspection", "per-sample tag diffs")
        st.write(
            "Inspect the measured tag changes under the standard and BPDA attacks for each sample."
        )

        sample_audits = meas.get("sample_audits", [])
        sim_tags = st.session_state["sim_tag_list"]
        raw_images = st.session_state.get("sim_raw_images")
        pgd_images = st.session_state.get("sim_pgd_images")
        bpda_images = st.session_state.get("sim_bpda_images")

        if sample_audits:
            sample_tabs = st.tabs([f"Sample #{s['sample_index'] + 1}" for s in sample_audits])
            for s_idx, tab in enumerate(sample_tabs):
                with tab:
                    sa = sample_audits[s_idx]
                    c_preds = sa.get("clean_preds_bin", [])
                    p_preds = sa.get("pgd_preds_bin", [])
                    b_preds = sa.get("bpda_preds_bin", [])

                    clean_tags_list = [sim_tags[k] for k, v in enumerate(c_preds) if v == 1]
                    pgd_tags_list = [sim_tags[k] for k, v in enumerate(p_preds) if v == 1]
                    bpda_tags_list = [sim_tags[k] for k, v in enumerate(b_preds) if v == 1]

                    # Status badges
                    col_b1, col_b2, col_b3 = st.columns(3)
                    with col_b1:
                        st.info(f"**Clean Baseline:** {'Tags detected' if sa.get('eligible_for_attack_success') else 'No tags detected'}")
                    with col_b2:
                        pgd_fooled = sa.get("pgd_fooled", False)
                        if not sa.get("eligible_for_attack_success"):
                            st.info("Standard PGD: excluded from attack-success rate (no clean tags)")
                        elif pgd_fooled:
                            st.warning("⚠️ **Standard PGD:** Tags Altered")
                        else:
                            st.success("🛡️ **Standard PGD:** No tag changes observed")
                    with col_b3:
                        bpda_fooled = sa.get("bpda_fooled", False)
                        if not sa.get("eligible_for_attack_success"):
                            st.info("BPDA: excluded from attack-success rate (no clean tags)")
                        elif bpda_fooled:
                            st.warning("⚠️ **BPDA Adaptive:** Tag changes observed")
                        else:
                            st.success("🛡️ **BPDA Adaptive:** No tag changes observed")

                    # 3-Way Side-by-Side Images & Perturbation Noise Heatmap
                    if raw_images is not None and s_idx < raw_images.shape[0]:
                        st.markdown("**Visual Adversarial Comparison (384 × 384):**")
                        im_c1, im_c2, im_c3, im_c4 = st.columns(4)
                        
                        clean_np = raw_images[s_idx].permute(1, 2, 0).clamp(0, 1).numpy()
                        with im_c1:
                            st.image(clean_np, caption="1. Original Clean Image", width=180)

                        if pgd_images is not None and s_idx < pgd_images.shape[0]:
                            pgd_np = pgd_images[s_idx].permute(1, 2, 0).clamp(0, 1).numpy()
                            with im_c2:
                                st.image(pgd_np, caption="2. Standard PGD (Masked)", width=180)

                        if bpda_images is not None and s_idx < bpda_images.shape[0]:
                            bpda_np = bpda_images[s_idx].permute(1, 2, 0).clamp(0, 1).numpy()
                            with im_c3:
                                st.image(bpda_np, caption="3. BPDA Image (Adaptive)", width=180)

                            # Amplified perturbation heatmap (10x noise)
                            noise_np = np.abs(bpda_np - clean_np)
                            noise_amplified = np.clip(noise_np * 15.0, 0, 1)
                            with im_c4:
                                st.image(noise_amplified, caption="4. BPDA Perturbation Heatmap (15×)", width=180)

                    # Tag inspection table with Color-Coded Diffs
                    c_col1, c_col2, c_col3 = st.columns(3)
                    with c_col1:
                        st.markdown("**Clean Tags Recognized:**")
                        if clean_tags_list:
                            clean_html = " ".join([f"<span style='background:#1E293B; color:#38BDF8; padding:3px 8px; border-radius:6px; margin:2px; display:inline-block; font-weight:600;'>{t}</span>" for t in clean_tags_list])
                            st.markdown(clean_html, unsafe_allow_html=True)
                        else:
                            st.caption("No positive tags")

                    with c_col2:
                        st.markdown("**Tags Detected After Standard PGD:**")
                        if pgd_tags_list:
                            pgd_html = " ".join([f"<span style='background:#064E3B; color:#34D399; padding:3px 8px; border-radius:6px; margin:2px; display:inline-block; font-weight:600;'>{t}</span>" for t in pgd_tags_list])
                            st.markdown(pgd_html, unsafe_allow_html=True)
                        else:
                            st.caption("No positive tags")

                    with c_col3:
                        st.markdown("**Tags Detected After BPDA Attack:**")
                        # Highlight preserved vs dropped/hallucinated
                        bpda_badges = []
                        for t in bpda_tags_list:
                            if t in clean_tags_list:
                                bpda_badges.append(f"<span style='background:#1E293B; color:#94A3B8; padding:3px 8px; border-radius:6px; margin:2px; display:inline-block;'>{t}</span>")
                            else:
                                bpda_badges.append(f"<span style='background:#78350F; color:#FBBF24; padding:3px 8px; border-radius:6px; margin:2px; display:inline-block; font-weight:600;'>+{t}</span>")
                        
                        # Show dropped tags in strikethrough red
                        for t in clean_tags_list:
                            if t not in bpda_tags_list:
                                bpda_badges.append(f"<span style='background:#7F1D1D; color:#FCA5A5; text-decoration:line-through; padding:3px 8px; border-radius:6px; margin:2px; display:inline-block;'>{t}</span>")
                        
                        if bpda_badges:
                            st.markdown(" ".join(bpda_badges), unsafe_allow_html=True)
                        else:
                            st.caption("No positive tags in either prediction.")

                    st.caption(f"Measured L-infinity perturbation on this sample: **{sa['max_linf']:.5f}**")

        # Detector Signals Accordion in Simulation
        sim_signals = det.get("signals", {})
        if sim_signals:
            kit.section_head("10 / Signals", "Simulated defense diagnostics", "gradient-masking checks")
            for sig_key, sig_title in [
                ("gradient_health", "Signal 1: Input Gradient Health & Numerical Sanity"),
                ("loss_landscape_ray", "Signal 2: 1D Loss Landscape Directional Monotonicity"),
                ("pgd_restart_sensitivity", "Signal 3: PGD Random Restart Sensitivity"),
                ("attack_strength_consistency", "Signal 4: Attack Strength Consistency (Steps & Epsilon)"),
                ("fgsm_vs_pgd", "Signal 5: FGSM vs Iterative PGD Comparison"),
            ]:
                if sig_key in sim_signals:
                    s_data = sim_signals.get(sig_key, {})
                    s_status = s_data.get("status", "N/A")
                    badge = "✅" if s_status == "OK" else ("⚠️" if s_status == "SUSPICIOUS" else "ℹ️")
                    with st.expander(f"{badge} {sig_title} — [{s_status}]"):
                        st.write(f"**Status:** {s_status}")
                        if "details" in s_data:
                            st.write(f"**Details:** {s_data['details']}")
                        st.json(s_data)

        st.caption(
            "This is a controlled quantization experiment. Compare the measured attacks and validation status; "
            "the outcome does not establish robustness beyond the tested conditions."
        )


elif page == "RAM++ Image Tagging":
    render_tagging_workspace(run_rampp_tagging)


elif page == "Test CIFAR-10 Dataset":
    kit.inject_css()
    workspace_header(
        page, "Test the CIFAR-10 Dataset",
        "Evaluate the pretrained model on a small CIFAR-10 sample, compare clean predictions "
        "with FGSM and PGD attacks, and run ModelShield's trust checks.",
    )
    _cifar_has_results = st.session_state.get("cifar_eval_results") is not None
    kit.workflow_rail(
        ("Configure", "Attack", "Verify", "Review"),
        ("done", "done", "done", "active") if _cifar_has_results else ("active", "idle", "idle", "idle"),
        ("settings", "complete", "trust checks", "review ready") if _cifar_has_results
        else ("tune parameters", "pending", "pending", "pending"),
    )
    with st.container(border=True):
        kit.panel_head("01", "CIFAR-10 evaluation settings", "CARMON2019 · WRN-28-10")
        cfg1, cfg2, cfg3 = st.columns(3)
        with cfg1:
            dataset_size = st.selectbox("Number of test images", [8, 16, 32], index=2)
        with cfg2:
            dataset_epsilon_pixels = st.slider(
                "Dataset attack epsilon (pixel levels / 255)",
                min_value=1, max_value=16, value=8, key="dataset_epsilon_slider",
            )
        with cfg3:
            dataset_pgd_steps = st.slider(
                "Dataset PGD iterations", min_value=1, max_value=20, value=10,
                key="dataset_pgd_steps_slider",
            )

    if st.button("Run CIFAR-10 Evaluation", type="primary", key="run_cifar_evaluation"):
        st.session_state.pop("cifar_eval_results", None)
        st.session_state.pop("gm_diag_results", None)
        dataset_epsilon = dataset_epsilon_pixels / 255.0
        try:
            with st.spinner("Loading CIFAR-10 and evaluating attacks. CPU runs may take a while..."):
                model, device = get_cifar_model()
                images, labels = get_cifar_dataset(dataset_size)
                images = images.to(device)
                labels = labels.to(device)
                results = evaluate_attack_ensemble(
                    model,
                    images,
                    labels,
                    epsilon=dataset_epsilon,
                    alpha=min(2 / 255, dataset_epsilon),
                    pgd_steps=dataset_pgd_steps,
                )
                with torch.no_grad():
                    clean_outputs = model(images)
                checks = {
                    "Perturbation budget (FGSM)": check_perturbation_budget(
                        images, results["fgsm_images"], dataset_epsilon
                    ),
                    "Perturbation budget (PGD)": check_perturbation_budget(
                        images, results["pgd_images"], dataset_epsilon
                    ),
                    "Pixel range (FGSM)": check_pixel_range(results["fgsm_images"]),
                    "Pixel range (PGD)": check_pixel_range(results["pgd_images"]),
                    "Prediction outputs": check_prediction_outputs(clean_outputs, labels),
                    "Metric consistency": check_metric_consistency(
                        results["clean_accuracy"],
                        results["fgsm_accuracy"],
                        results["worst_case_attack_success_rate"],
                    ),
                }
                trust_flag = generate_trust_flag(checks)

                # Persist in session state to maintain interactive state across widget reruns
                st.session_state["cifar_eval_results"] = results
                st.session_state["cifar_eval_checks"] = checks
                st.session_state["cifar_eval_trust_flag"] = trust_flag
                st.session_state["cifar_eval_images"] = images
                st.session_state["cifar_eval_labels"] = labels
                st.session_state["cifar_eval_epsilon"] = dataset_epsilon
                st.session_state["cifar_eval_pgd_steps"] = dataset_pgd_steps
                # Clear previous diagnostics when new base evaluation runs
                st.session_state["gm_diag_results"] = None

        except Exception as exc:
            st.error(f"CIFAR-10 evaluation failed: {exc}")

    # Render base evaluation results if available in session state
    saved_cifar = st.session_state.get("cifar_eval_results")
    cifar_matches_settings = (
        saved_cifar is not None
        and saved_cifar["total_images"] == dataset_size
        and st.session_state.get("cifar_eval_epsilon") == dataset_epsilon_pixels / 255.0
        and st.session_state.get("cifar_eval_pgd_steps") == dataset_pgd_steps
    )
    if saved_cifar is not None and not cifar_matches_settings:
        st.info("Saved CIFAR-10 results use different settings. Restore those settings or run a new evaluation.")
    if cifar_matches_settings:
        results = st.session_state["cifar_eval_results"]
        checks = st.session_state["cifar_eval_checks"]
        trust_flag = st.session_state["cifar_eval_trust_flag"]
        images = st.session_state["cifar_eval_images"]
        labels = st.session_state["cifar_eval_labels"]
        dataset_epsilon = st.session_state["cifar_eval_epsilon"]
        dataset_pgd_steps = st.session_state["cifar_eval_pgd_steps"]

        st.caption(
            f"Model: Carmon2019Unlabeled · Input: CIFAR-10 test samples · Samples: {results['total_images']} · "
            f"Epsilon: {dataset_epsilon:.6f} · PGD iterations: {dataset_pgd_steps}"
        )
        kit.section_head("02 / Performance", "Model performance", f"n={results['total_images']} · ε {dataset_epsilon:.6f} · {dataset_pgd_steps} PGD steps")
        kit.metrics_strip(
            [
                ("Clean accuracy", f"{results['clean_accuracy']:.2f}%", "undefended input", ""),
                ("FGSM accuracy", f"{results['fgsm_accuracy']:.2f}%", "single-step attack", ""),
                ("PGD accuracy", f"{results['pgd_accuracy']:.2f}%", "iterative attack", ""),
                ("Worst-case ASR", f"{results['worst_case_attack_success_rate']:.2f}%" if results.get("worst_case_attack_success_rate") is not None else "Unavailable", "across tested attacks", "amber"),
            ]
        )

        accuracy_df = pd.DataFrame(
            {"Accuracy (%)": [results["clean_accuracy"], results["fgsm_accuracy"], results["pgd_accuracy"]]},
            index=["Clean", "FGSM", "PGD"],
        )
        render_bar_chart(accuracy_df, title="Accuracy by condition", height=260)

        kit.section_head("03 / Worst case", "Worst-case attack analysis", "clean-correct subset")
        kit.metrics_strip(
            [
                ("Initially correct", str(int(results["initially_correct_count"])), "eligible images", ""),
                ("Fooled by either", str(int(results["worst_case_fooled_count"])), "FGSM or PGD", "amber"),
                ("Worst-case ASR", f"{results['worst_case_attack_success_rate']:.2f}%" if results.get("worst_case_attack_success_rate") is not None else "Unavailable", "conditional success", "red"),
            ],
            columns=3,
        )

        kit.section_head("04 / Trust", "Trust flag", "invariant checks")
        status = trust_flag["status"]
        summary = trust_flag.get("summary", "Trust checks completed.")
        if status == "PASS":
            st.success(f"PASS: {summary}")
        elif status == "WARNING":
            st.warning(f"WARNING: {summary}")
        else:
            st.error(f"FAIL: {summary}")
        st.write(f"Checks passed: {trust_flag['passed']} / {trust_flag['total']}")
        check_rows = [
            {
                "Check": name,
                "Status": "PASS" if result["passed"] else "FAIL",
                "Details": result["message"],
            }
            for name, result in checks.items()
        ]
        render_table(
            pd.DataFrame(check_rows),
            title="Trust checks",
            status_columns=["Status"],
            max_rows=100,
        )

        kit.section_head("05 / Handoff", "Model security regression gate snapshots", "capture this run")
        st.caption("Capture this evaluation run for comparison in the Regression Gate workspace:")
        sb_col1, sb_col2 = st.columns(2)
        with sb_col1:
            if st.button("📌 Set as Regression Baseline", key="btn_save_cifar_baseline"):
                snap = snapshot_from_cifar_session(role="Baseline")
                if snap is not None:
                    st.session_state["gate_baseline_snapshot"] = snap
                    st.session_state["gate_result"] = None
                    st.success("Current evaluation saved as Regression Baseline.")
                else:
                    st.error("Failed to construct snapshot: missing required evaluation results.")
        with sb_col2:
            if st.button("🎯 Set as Regression Candidate", key="btn_save_cifar_candidate"):
                snap = snapshot_from_cifar_session(role="Candidate")
                if snap is not None:
                    st.session_state["gate_candidate_snapshot"] = snap
                    st.session_state["gate_result"] = None
                    st.success("Current evaluation saved as Regression Candidate.")
                else:
                    st.error("Failed to construct snapshot: missing required evaluation results.")

        kit.section_head("06 / Image inspection", "Compare a CIFAR-10 image", "clean · FGSM · PGD")
        image_index = st.slider(
            "Select a test image", min_value=0, max_value=len(labels) - 1, value=0,
            key="dataset_image_index",
        )
        clean_image = images[image_index:image_index + 1]
        fgsm_image = results["fgsm_images"][image_index:image_index + 1]
        pgd_image = results["pgd_images"][image_index:image_index + 1]
        clean_pred = int(results["clean_predictions"][image_index].item())
        fgsm_pred = int(results["fgsm_predictions"][image_index].item())
        pgd_pred = int(results["pgd_predictions"][image_index].item())
        true_label = int(labels[image_index].item())
        i1, i2, i3 = st.columns(3)
        with i1:
            st.image(tensor_to_display(clean_image), caption="Original", use_container_width=True)
            st.write(f"True label: **{CLASS_NAMES[true_label]}**")
            st.write(f"Prediction: **{CLASS_NAMES[clean_pred]}**")
        with i2:
            st.image(tensor_to_display(fgsm_image), caption="FGSM", use_container_width=True)
            st.write(f"Prediction: **{CLASS_NAMES[fgsm_pred]}**")
            st.write("Correct" if fgsm_pred == true_label else "Misclassified")
        with i3:
            st.image(tensor_to_display(pgd_image), caption="PGD", use_container_width=True)
            st.write(f"Prediction: **{CLASS_NAMES[pgd_pred]}**")
            st.write("Correct" if pgd_pred == true_label else "Misclassified")

        export_df = pd.DataFrame({
            "Image_Index": list(range(len(labels))),
            "True_Label": [CLASS_NAMES[int(x.item())] for x in labels],
            "Clean_Prediction": [CLASS_NAMES[int(x.item())] for x in results["clean_predictions"]],
            "FGSM_Prediction": [CLASS_NAMES[int(x.item())] for x in results["fgsm_predictions"]],
            "PGD_Prediction": [CLASS_NAMES[int(x.item())] for x in results["pgd_predictions"]],
        })
        st.download_button(
            "Download CIFAR-10 Results (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="modelshield_cifar10_results.csv",
            mime="text/csv",
        )

        # -------------------- GRADIENT-MASKING DIAGNOSTICS --------------------
        st.divider()
        kit.section_head("07 / Diagnostics", "Gradient-masking diagnostic suite", "Athalye et al., ICML 2018")
        st.write(
            "Diagnose whether evaluation gradients are genuine or masked/obfuscated (Athalye et al., ICML 2018). "
            "Evaluates input-gradient health, 1D loss landscape ray monotonicity, PGD restart sensitivity, "
            "attack-strength consistency across steps and budgets, FGSM vs PGD discrepancy, and a zero-order random exploration baseline."
        )

        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            diag_sample_cap = st.selectbox(
                "Diagnostic sample cap (CPU optimization)",
                [8, 16, 32],
                index=min(1, [8, 16, 32].index(len(labels)) if len(labels) in [8, 16, 32] else 1),
                key="gm_diag_sample_cap",
                help="Limits the number of clean samples evaluated by the diagnostic runner to ensure responsive execution.",
            )
        with col_cfg2:
            include_random = st.checkbox(
                "Include Zero-Order (Gradient-Free) Random Search check",
                value=True,
                key="gm_include_random_search",
                help="Tests whether purely uniform random noise fools the model more effectively than gradient descent.",
            )

        diag_config = (diag_sample_cap, include_random)
        if st.session_state.get("gm_diag_results") is not None and st.session_state.get("gm_diag_config") != diag_config:
            st.session_state.pop("gm_diag_results", None)
            st.session_state.pop("gm_diag_config", None)
            st.info("Diagnostic settings changed. Run diagnostics again.")

        if st.button("Run Gradient-Masking Diagnostics", type="secondary", key="run_gm_diagnostics"):
            st.session_state.pop("gm_diag_results", None)
            st.session_state.pop("gm_diag_config", None)
            try:
                with st.spinner("Running gradient-masking diagnostics (loss ray, restarts, strength sweep)..."):
                    model, device = get_cifar_model()
                    diag_results = analyze_gradient_masking(
                        model=model,
                        images=images,
                        labels=labels,
                        epsilon=dataset_epsilon,
                        alpha=min(2 / 255, dataset_epsilon),
                        pgd_steps=dataset_pgd_steps,
                        pgd_restarts=2,
                        run_random_search=include_random,
                        max_diagnostic_samples=diag_sample_cap,
                    )
                    st.session_state["gm_diag_results"] = diag_results
                    st.session_state["gm_diag_config"] = diag_config
            except Exception as exc:
                st.error(f"Gradient-masking diagnostic failed: {exc}")

        # Render diagnostic results if present in session state
        if st.session_state.get("gm_diag_results") is not None:
            gm = st.session_state["gm_diag_results"]
            gm_status = gm.get("status", "INCONCLUSIVE")
            gm_summary = gm.get("summary", "")

            st.write("---")
            st.caption(
                f"Diagnostic sample cap: {diag_sample_cap} · "
                f"Random search: {'enabled' if include_random else 'disabled'}"
            )
            if gm_status == "WARNING":
                st.warning(f"⚠️ **STATUS: {gm_status}**\n\n{gm_summary}")
            elif gm_status == "NO_STRONG_SIGNAL":
                st.success(f"✅ **STATUS: {gm_status}**\n\n{gm_summary}")
            else:
                st.info(f"ℹ️ **STATUS: {gm_status}**\n\n{gm_summary}")

            if gm.get("warning_reasons"):
                st.markdown("**Identified Warning Reasons:**")
                for reason in gm["warning_reasons"]:
                    st.markdown(f"- ⚠️ {reason}")

            # Top-level diagnostic metrics
            signals = gm.get("signals", {})
            g_health = signals.get("gradient_health", {})
            l_ray = signals.get("loss_landscape_ray", {})
            p_rest = signals.get("pgd_restart_sensitivity", {})
            fg_pgd = signals.get("fgsm_vs_pgd", {})

            kit.section_head("08 / Measurements", "Diagnostic measurements", "gradient · ray · restarts · discrepancy")
            m1, m2, m3, m4 = st.columns(4)
            med_l2 = g_health.get("median_l2_norm")
            m1.metric("Median Input Grad L2", f"{med_l2:.4e}" if med_l2 is not None else "N/A")
            ray_slope = l_ray.get("slope")
            m2.metric("Loss Ray Slope (ΔL)", f"{ray_slope:+.4f}" if ray_slope is not None else "N/A")
            p_spread = p_rest.get("spread_percentage_points")
            m3.metric("PGD Restart Spread", f"{p_spread:.2f}%" if p_spread is not None else "N/A")
            fg_asr = fg_pgd.get("fgsm_success_rate")
            pg_asr = fg_pgd.get("pgd_success_rate")
            m4.metric("FGSM vs PGD Delta", f"{fg_asr - pg_asr:+.2f}%" if fg_asr is not None and pg_asr is not None else "N/A")

            # Interactive charts
            kit.section_head("09 / Visual diagnostics", "Signal plots", "loss ray · attack strength")
            ch_col1, ch_col2 = st.columns(2)

            with ch_col1:
                st.caption("1D Loss Landscape along Gradient Ray: clamp(x + α · sign(∇x L))")
                if l_ray.get("losses") and len(l_ray["losses"]) > 0:
                    ray_df = pd.DataFrame(
                        {"Loss": l_ray["losses"]},
                        index=[f"α = {a:.4f}" for a in l_ray["alphas"]],
                    )
                    render_line_chart(ray_df, title="Loss landscape ray", height=240)
                else:
                    st.info("Loss ray profile not available.")

            with ch_col2:
                st.caption("Attack Strength Trajectory (PGD Step Count)")
                sig_strength = signals.get("attack_strength_consistency", {})
                step_data = sig_strength.get("step_sweep", {})
                if step_data.get("steps") and step_data.get("success_rates"):
                    str_df = pd.DataFrame(
                        {"Attack Success Rate (%)": step_data["success_rates"]},
                        index=[f"{s} steps" for s in step_data["steps"]],
                    )
                    render_line_chart(str_df, title="Attack strength trajectory", height=240)
                else:
                    st.info("Strength trajectory not available.")

            # Detailed Expanders for Each Signal
            kit.section_head("10 / Signal breakdown", "Detailed signal breakdown", "six independent checks")

            with st.expander("Signal 1: Input Gradient Health & Numerical Sanity", expanded=False):
                st.write(f"**Status:** `{g_health.get('status', 'N/A')}`")
                st.write(f"**Details:** {g_health.get('details', '')}")
                gh_df = pd.DataFrame({
                    "Metric": ["Median L2 Norm", "Median Mean Absolute Magnitude", "Near-Zero Element Fraction", "Non-Finite Values Present"],
                    "Value": [
                        str(g_health.get("median_l2_norm")),
                        str(g_health.get("median_mean_abs")),
                        (f"{g_health['median_near_zero_fraction'] * 100:.2f}%"
                         if g_health.get("median_near_zero_fraction") is not None else "N/A"),
                        str(g_health.get("non_finite")),
                    ],
                })
                render_table(gh_df, title="Gradient health", max_rows=20)

            with st.expander("Signal 2: 1D Loss Landscape Directional Monotonicity", expanded=False):
                st.write(f"**Status:** `{l_ray.get('status', 'N/A')}`")
                st.write(f"**Details:** {l_ray.get('details', '')}")
                if l_ray.get("losses") and len(l_ray["alphas"]) == len(l_ray["losses"]):
                    lr_df = pd.DataFrame({
                        "Alpha Perturbation": [f"{a:.5f}" for a in l_ray["alphas"]],
                        "Measured Cross-Entropy Loss": [f"{l:.6f}" for l in l_ray["losses"]],
                    })
                    render_table(lr_df, title="Loss landscape samples", max_rows=100)

            with st.expander("Signal 3: PGD Random Restart Sensitivity", expanded=False):
                st.write(f"**Status:** `{p_rest.get('status', 'N/A')}`")
                st.write(f"**Details:** {p_rest.get('details', '')}")
                if p_rest.get("restart_success_rates"):
                    pr_df = pd.DataFrame({
                        "Restart": [f"Restart #{i+1}" for i in range(len(p_rest["restart_success_rates"]))],
                        "Attack Success Rate (%)": [f"{r:.2f}%" for r in p_rest["restart_success_rates"]],
                    })
                    render_table(pr_df, title="PGD restart sensitivity", max_rows=100)

            with st.expander("Signal 4: Attack Strength Consistency (Steps & Epsilon)", expanded=False):
                st.write(f"**Status:** `{sig_strength.get('status', 'N/A')}`")
                st.write(f"**Details:** {sig_strength.get('details', '')}")
                if sig_strength.get("non_monotonic_drops"):
                    st.warning("Non-monotonic drops detected:")
                    for d in sig_strength["non_monotonic_drops"]:
                        st.write(f"- {d}")
                eps_data = sig_strength.get("epsilon_sweep", {})
                if eps_data.get("epsilons"):
                    eps_df = pd.DataFrame({
                        "Epsilon Budget": [f"{e:.4f}" for e in eps_data["epsilons"]],
                        "Attack Success Rate (%)": [f"{r:.2f}%" for r in eps_data.get("success_rates", [])],
                    })
                    render_table(eps_df, title="Epsilon sweep", max_rows=100)

            with st.expander("Signal 5: FGSM vs Iterative PGD Comparison", expanded=False):
                st.write(f"**Status:** `{fg_pgd.get('status', 'N/A')}`")
                st.write(f"**Details:** {fg_pgd.get('details', '')}")

            with st.expander("Signal 6: Zero-Order (Gradient-Free) Random Search Baseline", expanded=False):
                sig_rand = signals.get("gradient_free_baseline", {})
                st.write(f"**Status:** `{sig_rand.get('status', 'N/A')}`")
                st.write(f"**Details:** {sig_rand.get('details', '')}")
                random_asr = sig_rand.get("random_search_success_rate")
                if random_asr is not None:
                    st.metric("Random Search Success Rate", f"{random_asr:.2f}%")

            # Actionable remediation guidance
            if gm.get("actionable_guidance"):
                kit.section_head("11 / Remediation", "Actionable remediation guidance", "recommended follow-up")
                st.info("\n".join(f"- {g}" for g in gm["actionable_guidance"]))

            # Limitations
            st.caption("· ".join(gm.get("limitations", [])))

            # Export options
            d_json = json.dumps(gm, indent=2)
            c1_exp, c2_exp = st.columns(2)
            c1_exp.download_button(
                "Download Diagnostic Report (JSON)",
                data=d_json.encode("utf-8"),
                file_name="modelshield_gradient_masking_report.json",
                mime="application/json",
            )

            # Flattened summary CSV
            flat_diag = {
                "Overall_Status": [gm_status],
                "Summary": [gm_summary],
                "Warning_Count": [len(gm.get("warning_reasons", []))],
                "Median_Input_Grad_L2": [med_l2],
                "Loss_Ray_Slope": [ray_slope],
                "PGD_Restart_Spread": [p_spread],
                "FGSM_ASR": [fg_asr],
                "PGD_ASR": [pg_asr],
                "Random_Search_ASR": [signals.get("gradient_free_baseline", {}).get("random_search_success_rate", "N/A")],
            }
            c2_exp.download_button(
                "Download Diagnostic Summary (CSV)",
                data=pd.DataFrame(flat_diag).to_csv(index=False).encode("utf-8"),
                file_name="modelshield_gradient_masking_summary.csv",
                mime="text/csv",
            )

    else:
        st.info("Choose the evaluation settings above, then click **Run CIFAR-10 Evaluation**.")

elif page == "Model Security Regression Gate":
    render_regression_gate_workspace()

elif page == "🛡️ Semantic Security Firewall":
    render_semantic_firewall_workspace()

elif page == "Runtime Monitoring":
    render_runtime_monitoring(
        lambda image: run_probe_inference(image, source="runtime_monitoring")
    )

elif page == "Defense Verification Lab":
    kit.inject_css()
    workspace_header(
        "Defense Verification Lab", "Defense Verification Lab",
        "Compare the original model against an experimental "
        "input-quantization defense using CIFAR-10 images.",
    )

    _defense_has_results = st.session_state.get("defense_results") is not None
    kit.workflow_rail(
        ("Configure", "Evaluate", "Compare", "Review"),
        ("done", "done", "done", "active") if _defense_has_results else ("active", "idle", "idle", "idle"),
        ("settings", "complete", "metrics ready", "review ready") if _defense_has_results
        else ("tune parameters", "pending", "pending", "pending"),
    )

    st.info(
        "This is an experimental defense. Improvements against "
        "the attacks tested here do not guarantee robustness "
        "against adaptive attacks."
    )

    with st.container(border=True):
        kit.panel_head("01", "Evaluation settings", "CIFAR-10 · QUANTIZATION")
        dcfg1, dcfg2, dcfg3, dcfg4 = st.columns(4)
        with dcfg1:
            defense_levels = st.selectbox(
                "Quantization levels",
                options=[4, 8, 16, 32, 64],
                index=2,
                key="defense_levels",
            )
        with dcfg2:
            defense_epsilon_pixels = st.slider(
                "Perturbation budget (epsilon)",
                min_value=1,
                max_value=16,
                value=8,
                key="defense_epsilon",
            )
        with dcfg3:
            defense_pgd_steps = st.slider(
                "PGD iterations",
                min_value=1,
                max_value=10,
                value=3,
                key="defense_pgd_steps",
            )
        with dcfg4:
            defense_sample_count = st.selectbox(
                "Number of CIFAR-10 images",
                options=[8, 16, 32],
                index=0,
                key="defense_sample_count",
            )

    run_defense_button = st.button(
        "Run Defense Verification",
        type="primary",
        key="run_defense_verification",
    )

    if run_defense_button:
        st.session_state.pop("defense_results", None)

        try:

            with st.spinner(
                "Evaluating original and defended models..."
            ):

                model, device = get_cifar_model()

                images, labels = get_cifar_dataset(
                    n_examples=defense_sample_count
                )

                images = images.to(device)
                labels = labels.to(device)

                defense_results = evaluate_defense(
                    model=model,
                    images=images,
                    labels=labels,
                    epsilon=defense_epsilon_pixels / 255,
                    pgd_steps=defense_pgd_steps,
                    quantization_levels=defense_levels,
                )

                st.session_state[
                    "defense_results"
                ] = defense_results

                st.session_state[
                    "defense_settings"
                ] = {
                    "levels": defense_levels,
                    "epsilon": defense_epsilon_pixels / 255,
                    "pgd_steps": defense_pgd_steps,
                    "sample_count": defense_sample_count,
                }

        except Exception as exc:

            st.error(
                f"Defense verification failed: {exc}"
            )


    # Display saved results
    saved_defense_settings = st.session_state.get("defense_settings")
    current_defense_settings = {
        "levels": defense_levels,
        "epsilon": defense_epsilon_pixels / 255,
        "pgd_steps": defense_pgd_steps,
        "sample_count": defense_sample_count,
    }
    defense_matches_settings = (
        st.session_state.get("defense_results") is not None
        and saved_defense_settings == current_defense_settings
    )
    if st.session_state.get("defense_results") is not None and not defense_matches_settings:
        st.info("Saved defense results use different settings. Restore those settings or run a new evaluation.")
    if defense_matches_settings:

        defense_results = st.session_state["defense_results"]

        original = defense_results["Original"]
        defended = defense_results["Quantization"]

        st.caption(
            f"Model: Carmon2019Unlabeled · Input: CIFAR-10 test samples · Samples: {defense_sample_count} · "
            f"Epsilon: {defense_epsilon_pixels}/255 · PGD steps: {defense_pgd_steps} · "
            f"Quantization levels: {defense_levels}"
        )
        kit.section_head(
            "02 / Comparison",
            "Performance comparison",
            f"n={defense_sample_count} · ε {defense_epsilon_pixels}/255 · {defense_levels} levels",
        )

        def _tone(delta: float) -> str:
            if delta > 0:
                return "green"
            if delta < 0:
                return "red"
            return ""

        clean_delta = defended["clean_accuracy"] - original["clean_accuracy"]
        fgsm_delta = defended["fgsm_accuracy"] - original["fgsm_accuracy"]
        pgd_delta = defended["pgd_accuracy"] - original["pgd_accuracy"]
        kit.metrics_strip(
            [
                ("Clean · original", f"{original['clean_accuracy']:.2f}%", "reference model", ""),
                ("Clean · defended", f"{defended['clean_accuracy']:.2f}%", f"{clean_delta:+.2f} pp", _tone(clean_delta)),
                ("FGSM · original", f"{original['fgsm_accuracy']:.2f}%", "reference model", ""),
                ("FGSM · defended", f"{defended['fgsm_accuracy']:.2f}%", f"{fgsm_delta:+.2f} pp", _tone(fgsm_delta)),
                ("PGD · original", f"{original['pgd_accuracy']:.2f}%", "reference model", ""),
                ("PGD · defended", f"{defended['pgd_accuracy']:.2f}%", f"{pgd_delta:+.2f} pp", _tone(pgd_delta)),
            ],
            columns=3,
        )

        # Comparison chart
        comparison_data = pd.DataFrame(
            {
                "Original Model": [
                    original["clean_accuracy"],
                    original["fgsm_accuracy"],
                    original["pgd_accuracy"],
                ],
                "Quantization Defense": [
                    defended["clean_accuracy"],
                    defended["fgsm_accuracy"],
                    defended["pgd_accuracy"],
                ],
            },
            index=[
                "Clean Accuracy",
                "FGSM Accuracy",
                "PGD Accuracy",
            ],
        )

        kit.section_head("03 / Accuracy", "Accuracy comparison", "original vs quantized defense")

        render_bar_chart(comparison_data, title="Accuracy comparison", height=280)

        # Attack success rates
        kit.section_head("04 / Evasion", "Attack success rate", "lower is better")

        attack_data = pd.DataFrame(
            {
                "Original Model": [
                    original["fgsm_attack_success_rate"],
                    original["pgd_attack_success_rate"],
                ],
                "Quantization Defense": [
                    defended["fgsm_attack_success_rate"],
                    defended["pgd_attack_success_rate"],
                ],
            },
            index=["FGSM", "PGD"],
        )

        render_bar_chart(attack_data, title="Attack success rate", height=280)

        # Explain the result
        clean_change = (
            defended["clean_accuracy"]
            - original["clean_accuracy"]
        )

        pgd_change = (
            defended["pgd_accuracy"]
            - original["pgd_accuracy"]
        )

        kit.section_head(
            "05 / Verdict",
            "Defense summary",
            f"Δ clean {clean_change:+.2f} pp · Δ PGD {pgd_change:+.2f} pp",
        )

        kit.metrics_strip(
            [
                ("Clean accuracy change", f"{clean_change:+.2f} pp", "negative is a trade-off", _tone(clean_change)),
                ("PGD accuracy change", f"{pgd_change:+.2f} pp", "positive is improvement", _tone(pgd_change)),
            ],
            columns=2,
        )

        if pgd_change > 0 and clean_change >= -2:

            st.success(
                "The defense improved PGD accuracy in this run "
                "while keeping the clean-accuracy reduction "
                "within 2 percentage points. Further attack "
                "validation is still required."
            )

        elif pgd_change <= 0:

            st.warning(
                "The defense did not improve PGD accuracy "
                "in this run. It may require a different "
                "configuration or defense method."
            )

        else:

            st.warning(
                "The defense improved PGD accuracy but also "
                "reduced clean accuracy by more than "
                "2 percentage points. Review the trade-off."
            )

        st.caption(
            "Results are specific to this model, dataset subset, "
            "configuration, and attack implementation. They are "
            "not a security certification."
        )
