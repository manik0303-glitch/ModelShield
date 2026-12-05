from pathlib import Path
import zipfile
from unittest.mock import patch

import pytest
import torch
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"

BLUE_TEAM_WORKSPACES = {
    "Security Passport & Gateway",
    "Model Security Regression Gate",
    "Defense Verification Lab",
    "🛡️ Semantic Security Firewall",
    "Runtime Monitoring",
}


def select_workspace(app, workspace: str, timeout: int = 60):
    """Select a mission, switching the team rail when the mission belongs to it."""
    if workspace in BLUE_TEAM_WORKSPACES:
        app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=timeout)
    else:
        app.sidebar.button_group(key="ms_team_mode").set_value("Red Team").run(timeout=timeout)
    app.sidebar.radio[0].set_value(workspace).run(timeout=timeout)
    return app


@pytest.fixture
def isolated_ram_model_cache(tmp_path, monkeypatch):
    import streamlit as st

    checkpoint = tmp_path / "model.pth"
    checkpoint.touch()
    monkeypatch.setenv("MODELSHIELD_RAM_PLUS_ROOT", str(tmp_path))
    monkeypatch.setenv("MODELSHIELD_RAM_PLUS_CHECKPOINT", str(checkpoint))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def simulation_demo_images(tmp_path, monkeypatch):
    from PIL import Image

    demo_dir = tmp_path / "ram-plus" / "upstream" / "images" / "demo"
    demo_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(demo_dir / "demo1.jpg")
    monkeypatch.setenv("MODELSHIELD_RAM_PLUS_ROOT", str(tmp_path / "ram-plus"))


def test_dashboard_exposes_ram_and_cifar_workspaces():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)

    assert not app.exception
    red_workspaces = app.sidebar.radio[0].options
    assert "Dataset Tagging Robustness" in red_workspaces
    assert "Gradient Masking Lab" in red_workspaces
    assert "Test CIFAR-10 Dataset" in red_workspaces
    assert "Model Security Regression Gate" not in red_workspaces
    assert "Defense Verification Lab" not in red_workspaces

    app.sidebar.button_group(key="ms_team_mode").set_value("Blue Team").run(timeout=60)
    assert not app.exception
    blue_workspaces = app.sidebar.radio[0].options
    assert "Model Security Regression Gate" in blue_workspaces
    assert "Defense Verification Lab" in blue_workspaces
    assert "Dataset Tagging Robustness" not in blue_workspaces


def test_probe_accepts_uploaded_image_and_displays_prediction(tmp_path, monkeypatch, isolated_ram_model_cache):
    from PIL import Image
    from monitoring.monitor import MonitorConfig, RuntimeMonitor

    image_path = tmp_path / "photo.png"
    Image.new("RGB", (4, 4)).save(image_path)
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: str(image_path))
    monkeypatch.setattr(
        "model.load_model.load_ram_plus_model",
        lambda: (torch.nn.Identity(), torch.device("cpu"), ["cat", "dog"], 0.5,
                 lambda image: torch.zeros(3, 4, 4)),
    )
    monkeypatch.setattr(
        "evaluation.prediction_utils.predict_multilabel",
        lambda *args, **kwargs: (torch.tensor([[2.0, -2.0]]), torch.tensor([[1, 0]])),
    )
    monitor = RuntimeMonitor(MonitorConfig(persist=False))
    monkeypatch.setattr("monitoring.instrument.get_monitor", lambda: monitor)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Test Your Own Image", timeout=60)
    app.button(key="tyoi_v2_run").click().run(timeout=60)
    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    result = app.session_state["tyoi_v2_state"]["result"]
    assert [result["tags"][i] for i in result["pred_idx"]] == ["cat"]
    assert result["filename"] == "photo.png"


def test_probe_batch_images_and_zip_record_each_valid_request(tmp_path, monkeypatch, isolated_ram_model_cache):
    from PIL import Image
    import monitoring.monitor as monitor_module
    from monitoring.monitor import MonitorConfig, RuntimeMonitor

    image_a, image_b = tmp_path / "a.png", tmp_path / "b.webp"
    Image.new("RGB", (32, 32), "red").save(image_a)
    Image.new("RGB", (32, 32), "blue").save(image_b)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(image_a, "folder/a.png")
        zf.write(image_b, "b.webp")
        zf.writestr("broken.png", b"not an image")
        zf.writestr("notes.txt", "not an image")
    unsafe_archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe_archive, "w") as zf:
        zf.writestr("../escape.png", image_a.read_bytes())

    upload = {"archive": archive}
    def fake_uploader(*args, **kwargs):
        if kwargs.get("key") == "tyoi_batch_images":
            return [image_a, image_b]
        if kwargs.get("key") == "tyoi_batch_zip":
            return upload["archive"]
        return None

    monitor = RuntimeMonitor(MonitorConfig(persist=False))
    monkeypatch.setattr(monitor_module, "_MONITOR", monitor)
    monkeypatch.setattr("streamlit.file_uploader", fake_uploader)
    monkeypatch.setattr(
        "model.load_model.load_ram_plus_model",
        lambda: (torch.nn.Identity(), torch.device("cpu"), ["cat", "dog"], 0.5,
                 lambda image: torch.zeros(3, 4, 4)),
    )
    monkeypatch.setattr(
        "evaluation.prediction_utils.predict_multilabel",
        lambda *args, **kwargs: (torch.tensor([[2.0, -2.0]]), torch.tensor([[1, 0]])),
    )
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Test Your Own Image")
    app.radio(key="tyoi_input_mode").set_value("Multiple images").run(timeout=60)
    app.button(key="tyoi_batch_run").click().run(timeout=60)
    assert not app.exception
    state = app.session_state["tyoi_batch_state"]
    assert [r["filename"] for r in state["results"]] == ["a.png", "b.webp"]
    assert len(monitor.events()) == 2
    assert all(event.source == "test_own_image" for event in monitor.events())

    app.radio(key="tyoi_input_mode").set_value("ZIP archive").run(timeout=60)
    assert any("Skipped 1 non-image" in warning.value for warning in app.warning)
    app.button(key="tyoi_batch_run").click().run(timeout=60)
    assert not app.exception
    state = app.session_state["tyoi_batch_state"]
    assert [r["filename"] for r in state["results"]] == ["folder/a.png", "b.webp"]
    assert len(state["errors"]) == 1 and "broken.png" in state["errors"][0]
    assert len(monitor.events()) == 4

    upload["archive"] = unsafe_archive
    app.run(timeout=60)
    assert any("unsafe path traversal" in error.value for error in app.error)
    assert app.button(key="tyoi_batch_run").disabled
    assert not app.session_state["tyoi_batch_state"]["results"]
    assert len(monitor.events()) == 4


def test_live_monitor_upload_runs_and_records_request(tmp_path, monkeypatch, isolated_ram_model_cache):
    from PIL import Image
    import monitoring.monitor as monitor_module
    from monitoring.monitor import MonitorConfig, RuntimeMonitor

    image = tmp_path / "photo.webp"
    Image.new("RGB", (32, 32), "red").save(image)
    monkeypatch.setattr(
        "streamlit.file_uploader",
        lambda *args, **kwargs: image if kwargs.get("key") == "mon_live_upload" else None,
    )
    monkeypatch.setattr(
        "model.load_model.load_ram_plus_model",
        lambda: (torch.nn.Identity(), torch.device("cpu"), ["cat", "dog"], 0.5,
                 lambda image: torch.zeros(3, 4, 4)),
    )
    monkeypatch.setattr(
        "evaluation.prediction_utils.predict_multilabel",
        lambda *args, **kwargs: (torch.tensor([[2.0, -2.0]]), torch.tensor([[1, 0]])),
    )
    monitor = RuntimeMonitor(MonitorConfig(persist=False))
    monkeypatch.setattr(monitor_module, "_MONITOR", monitor)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Runtime Monitoring")
    app.button(key="mon_live_run").click().run(timeout=60)
    assert not app.exception
    assert any("Recorded live inference for photo.webp" in item.value for item in app.success)
    assert any("cat" in item.value for item in app.markdown)
    assert len(monitor.events()) == 1
    assert monitor.events()[0].source == "runtime_monitoring"
    assert monitor.events()[0].tags == ["cat"]
    def fail_prediction(*args, **kwargs):
        raise RuntimeError("model failed")
    monkeypatch.setattr("evaluation.prediction_utils.predict_multilabel", fail_prediction)
    app.button(key="mon_live_run").click().run(timeout=60)
    assert any("model failed" in item.value for item in app.error)
    assert len(monitor.events()) == 2 and not monitor.events()[-1].ok
    assert monitor.events()[-1].source == "runtime_monitoring"
    app.radio(key="mon_traffic_view").set_value("Demo traffic").run(timeout=60)
    assert not any(button.key == "mon_live_run" for button in app.button)
    assert len(monitor.events()) == 2


def test_live_monitor_zip_records_each_inference_and_reports_failures(tmp_path, monkeypatch, isolated_ram_model_cache):
    from PIL import Image
    import monitoring.monitor as monitor_module
    from monitoring.monitor import MonitorConfig, RuntimeMonitor

    image_a, image_b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (32, 32), "red").save(image_a)
    Image.new("RGB", (32, 32), "blue").save(image_b)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(image_a, "folder/a.png")
        zf.write(image_b, "b.png")
        zf.writestr("broken.png", b"not an image")
        zf.writestr("notes.txt", "not an image")
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as zf:
        zf.writestr("../escape.png", image_a.read_bytes())

    upload = {"archive": archive}
    monkeypatch.setattr(
        "streamlit.file_uploader",
        lambda *args, **kwargs: upload["archive"] if kwargs.get("key") == "mon_live_zip" else None,
    )
    monkeypatch.setattr(
        "model.load_model.load_ram_plus_model",
        lambda: (torch.nn.Identity(), torch.device("cpu"), ["cat", "dog"], 0.5,
                 lambda image: torch.full((3, 4, 4), image.getpixel((0, 0))[0] / 255.0)),
    )
    def fake_predict(model, tensor, **kwargs):
        if tensor.mean() == 0:
            raise RuntimeError("model failed")
        return torch.tensor([[2.0, -2.0]]), torch.tensor([[1, 0]])
    monkeypatch.setattr("evaluation.prediction_utils.predict_multilabel", fake_predict)
    monitor = RuntimeMonitor(MonitorConfig(persist=False))
    monkeypatch.setattr(monitor_module, "_MONITOR", monitor)

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Runtime Monitoring")
    app.radio(key="mon_input_mode").set_value("ZIP archive").run(timeout=60)
    assert any("Skipped 1 non-image" in w.value for w in app.warning)
    app.button(key="mon_zip_run").click().run(timeout=60)
    assert not app.exception
    state = app.session_state["mon_zip_state"]
    assert state["results"] == [{"Image": "folder/a.png", "Detected tags": "cat"}]
    assert any("b.png: model failed" in error for error in state["errors"])
    assert any("broken.png" in error for error in state["errors"])
    assert len(monitor.events()) == 2
    assert [event.ok for event in monitor.events()] == [True, False]
    assert all(event.source == "runtime_monitoring" for event in monitor.events())

    app.run(timeout=60)
    assert len(monitor.events()) == 2
    assert app.session_state["mon_zip_state"]["results"] == state["results"]
    upload["archive"] = unsafe
    app.run(timeout=60)
    assert any("unsafe path traversal" in error.value for error in app.error)
    assert app.button(key="mon_zip_run").disabled
    assert not app.session_state["mon_zip_state"]["results"]
    assert len(monitor.events()) == 2


@pytest.mark.parametrize(
    ("attack_type", "changed"),
    [("FGSM", True), ("PGD", False)],
)
def test_image_attack_displays_atlas_mapping_after_execution(
    attack_type, changed, tmp_path, monkeypatch, isolated_ram_model_cache
):
    import streamlit as st
    from PIL import Image
    from evaluation.atlas_mapping import get_mapping

    image_path = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image_path)
    model = torch.nn.Identity()
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: str(image_path))
    monkeypatch.setattr(
        "model.load_model.load_ram_plus_model",
        lambda: (model, torch.device("cpu"), ["cat", "dog"], 0.5,
                 lambda image: torch.zeros(3, 4, 4)),
    )
    predictions = iter([
        (torch.zeros(1, 2), torch.tensor([[1, 0]])),
        (torch.zeros(1, 2), torch.tensor([[0, 1] if changed else [1, 0]])),
    ])
    monkeypatch.setattr(
        "evaluation.prediction_utils.predict_multilabel",
        lambda *args, **kwargs: next(predictions),
    )
    monkeypatch.setattr("attacks.fgsm.fgsm_attack", lambda model, images, labels, **kwargs: images)
    monkeypatch.setattr("attacks.pgd.pgd_attack", lambda model, images, labels, **kwargs: images)
    st.cache_resource.clear()

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Create an Adversarial Image", timeout=60)
    app.selectbox(key="attack_method").set_value(attack_type).run(timeout=60)
    assert "MITRE ATLAS Mapping" not in "\n".join(item.value for item in app.markdown)
    next(button for button in app.button if button.label == "Generate Adversarial Image").click().run(timeout=60)

    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    text = "\n".join(item.value for item in app.markdown)
    assert "MITRE ATLAS Mapping" in text
    mapping = get_mapping(f"{attack_type.lower()}_tag_suppression")
    assert mapping.technique_id in text and mapping.technique_name in text
    assert get_mapping("evasion_goal").technique_id in text
    assert ("predicted tags changed" if changed else "no predicted tag changes observed") in text
    assert any("not a CI gate verdict" in item.value for item in app.caption)
    st.cache_resource.clear()


def test_regression_workspace_defaults_to_ram_and_discloses_noise():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    assert not app.exception
    assert app.radio(key="reg_gate_model_family").value == "Image Tagging (RAM++)"
    assert app.selectbox(key="ram_live_dataset_source").value == "Custom Local Directory"
    assert any("random sign noise" in item.value and "No FGSM or PGD" in item.value for item in app.info)


def test_saved_baseline_cannot_be_used_as_live_demo_model():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    app.radio(key="ram_live_base_option").set_value("Reuse Active / Saved Baseline Snapshot").run(timeout=60)
    assert not app.exception
    assert app.button(key="ram_btn_run_live_eval").disabled
    assert any("saved snapshot does not contain its model" in warning.value for warning in app.warning)


def test_local_checkpoint_paths_are_checked_before_loading(tmp_path, monkeypatch):
    checkpoint = tmp_path / "candidate.pth"
    checkpoint.touch()
    calls = []
    monkeypatch.setattr("model.ram_loader.load_ram_candidate_model", lambda *args, **kwargs: calls.append(args))

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    app.radio(key="ram_live_cand_mode").set_value("Use Local RAM++ Checkpoint (.pt / .pth)").run(timeout=60)
    assert app.button(key="ram_btn_run_live_eval").disabled

    app.text_input(key="ram_live_candidate_path").set_value(str(tmp_path / "missing.pth")).run(timeout=60)
    assert app.button(key="ram_btn_run_live_eval").disabled
    assert any("Local candidate checkpoint does not exist" in error.value for error in app.error)

    app.text_input(key="ram_live_candidate_path").set_value(str(checkpoint)).run(timeout=60)
    assert not app.button(key="ram_btn_run_live_eval").disabled
    assert calls == []

    app.radio(key="ram_live_base_option").set_value("Use Local Baseline Checkpoint (.pt / .pth)").run(timeout=60)
    assert app.button(key="ram_btn_run_live_eval").disabled
    app.text_input(key="ram_live_base_path").set_value(str(checkpoint)).run(timeout=60)
    assert not app.button(key="ram_btn_run_live_eval").disabled
    assert not app.exception
    assert calls == []


def test_missing_semantic_assessment_is_not_displayed_as_failure():
    from evaluation.regression_gate import RegressionThresholds, evaluate_regression_gate
    from evaluation.test_tagging_gate import get_base_tagging_fixture, get_candidate_tagging_fixture

    baseline = get_base_tagging_fixture()
    candidate = get_candidate_tagging_fixture()
    result = evaluate_regression_gate(
        baseline, candidate, RegressionThresholds(enable_semantic_consistency=True)
    )
    assert result.semantic_consistency_assessment["status"] == "MISSING"
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    app.session_state["gate_ram_baseline_snapshot"] = baseline
    app.session_state["gate_ram_candidate_snapshot"] = candidate
    app.session_state["gate_ram_result"] = result
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    assert not app.exception
    assert any("MISSING" in item.value and "semantic consistency" in item.value for item in app.warning)
    assert any("last completed evaluation" in item.value for item in app.caption)


def test_loaded_simulated_snapshot_is_identified_before_running_gate():
    from evaluation.regression_gate import EvaluationMetadata, EvaluationSnapshot
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    app.session_state["gate_ram_candidate_snapshot"] = EvaluationSnapshot(
        metadata=EvaluationMetadata(
            model_name="Custom candidate", task_type="ram_tagging",
            extra={"model_output_mode": "simulated_tag_drop"},
        ),
        metrics={},
    )
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    assert not app.exception
    assert any("Candidate uses simulated tag dropping" in warning.value for warning in app.warning)


@pytest.mark.parametrize(
    ("workspace", "heading"),
    [
        ("Test CIFAR-10 Dataset", "Test the CIFAR-10 Dataset"),
        ("Model Security Regression Gate", "Model Security Regression Gate"),
        ("Defense Verification Lab", "Defense Verification Lab"),
    ],
)
def test_integrated_workspace_can_open_without_loading_a_model(workspace, heading):
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, workspace, timeout=60)

    assert not app.exception
    assert any(f">{heading}</h1>" in block.value for block in app.markdown)


@pytest.mark.parametrize(
    ("workspace", "button_label"),
    [
        ("Dataset Tagging Robustness", "Run Multi-Label Evaluation & Diagnostics"),
        ("Gradient Masking Lab", "Run RAM++ Simulation"),
    ],
)
def test_missing_ram_checkpoint_is_reported_without_crashing(
    workspace, button_label, tmp_path, monkeypatch, simulation_demo_images
):
    monkeypatch.setenv("MODELSHIELD_RAM_PLUS_CHECKPOINT", str(tmp_path / "missing.pth"))
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, workspace, timeout=60)

    if workspace == "Dataset Tagging Robustness":
        import json
        from PIL import Image
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(img_dir / "img1.png")
        ann_path = tmp_path / "annotations.json"
        ann_path.write_text(json.dumps({"img1.png": ["a"]}), encoding="utf-8")
        app.text_input(key="ds_annotation_path").set_value(str(ann_path)).run(timeout=60)
        app.text_input(key="ds_image_dir").set_value(str(img_dir)).run(timeout=60)
        app.checkbox(key="ds_annotations_confirmed").set_value(True).run(timeout=60)

    assert not app.exception
    next(button for button in app.button if button.label == button_label).click().run(timeout=60)

    assert not app.exception
    assert any("checkpoint not found" in error.value for error in app.error), [error.value for error in app.error]
    assert any("install.ps1" in error.value for error in app.error)


def test_cifar_snapshot_remains_available_after_navigation():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    images = torch.zeros(8, 3, 32, 32)
    predictions = torch.tensor([0, 1] * 4)
    results = {
        "total_images": 8,
        "clean_accuracy": 100.0,
        "fgsm_accuracy": 100.0,
        "pgd_accuracy": 100.0,
        "fgsm_attack_success_rate": 0.0,
        "pgd_attack_success_rate": 0.0,
        "worst_case_attack_success_rate": 0.0,
        "initially_correct_count": 8,
        "worst_case_fooled_count": 0,
        "clean_predictions": predictions,
        "fgsm_predictions": predictions,
        "pgd_predictions": predictions,
        "fgsm_images": images,
        "pgd_images": images,
    }
    app.session_state["cifar_eval_results"] = results
    app.session_state["cifar_eval_checks"] = {}
    app.session_state["cifar_eval_trust_flag"] = {
        "status": "PASS", "passed": 0, "total": 0
    }
    app.session_state["cifar_eval_images"] = images
    app.session_state["cifar_eval_labels"] = predictions
    app.session_state["cifar_eval_epsilon"] = 4 / 255
    app.session_state["cifar_eval_pgd_steps"] = 3

    select_workspace(app, "Test CIFAR-10 Dataset", timeout=60)
    assert not app.exception
    assert any("different settings" in item.value for item in app.info)
    assert not any(metric.label == "Clean accuracy" for metric in app.metric)
    app.selectbox[0].set_value(8).run(timeout=60)
    app.slider(key="dataset_epsilon_slider").set_value(4).run(timeout=60)
    app.slider(key="dataset_pgd_steps_slider").set_value(3).run(timeout=60)
    app.button(key="btn_save_cifar_baseline").click().run(timeout=60)
    assert not app.exception

    snapshot = app.session_state["gate_baseline_snapshot"]
    assert snapshot.metadata.dataset_name == "CIFAR-10"
    assert snapshot.metadata.num_samples == 8
    app.session_state["gm_diag_results"] = {
        "status": "INCONCLUSIVE", "summary": "Test", "signals": {}, "limitations": []
    }
    app.session_state["gm_diag_config"] = (8, True)
    app.run(timeout=60)
    assert not app.exception
    app.checkbox(key="gm_include_random_search").set_value(False).run(timeout=60)
    assert not app.exception
    assert "gm_diag_results" not in app.session_state
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    assert not app.exception
    assert app.session_state["gate_baseline_snapshot"].metadata.num_samples == 8


def test_defense_results_are_hidden_when_settings_change():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Defense Verification Lab", timeout=60)
    metrics = {
        "clean_accuracy": 80.0,
        "fgsm_accuracy": 60.0,
        "pgd_accuracy": 50.0,
        "fgsm_attack_success_rate": 25.0,
        "pgd_attack_success_rate": 37.5,
    }
    app.session_state["defense_results"] = {"Original": metrics, "Quantization": metrics}
    app.session_state["defense_settings"] = {
        "levels": 16, "epsilon": 8 / 255, "pgd_steps": 3, "sample_count": 8
    }
    app.run(timeout=60)
    assert not app.exception
    text = "\n".join(item.value for item in app.markdown)
    assert "Clean · original" in text and "80.00%" in text

    app.slider(key="defense_pgd_steps").set_value(4).run(timeout=60)
    assert not app.exception
    assert any("different settings" in item.value for item in app.info)
    text = "\n".join(item.value for item in app.markdown)
    assert "Clean · original" not in text


def test_ram_gate_displays_configured_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "configured-ram-plus.pth"
    checkpoint.write_bytes(b"placeholder")
    monkeypatch.setenv("MODELSHIELD_RAM_PLUS_CHECKPOINT", str(checkpoint))

    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Model Security Regression Gate", timeout=60)
    app.radio(key="reg_gate_model_family").set_value("Image Tagging (RAM++)").run(timeout=60)

    assert not app.exception
    assert any(str(checkpoint) in item.value for item in app.success)


def test_simulation_displays_provenance_and_invalidates_changed_settings(simulation_demo_images):
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    select_workspace(app, "Gradient Masking Lab", timeout=60)
    app.sidebar.radio[1].set_value("Fast Diagnostic Simulation (Offline Mock)").run(timeout=60)
    assert any("Offline mock demonstration" in item.value for item in app.warning)
    app.slider[-1].set_value(2).run(timeout=60)
    app.button[0].click().run(timeout=240)

    assert not app.exception
    assert any("randomly initialized mock" in item.value for item in app.warning)
    assert any("input:" in item.value and "quantization:" in item.value for item in app.caption)
    assert app.session_state["ram_sim_out"]
    assert "Live experiment checks" in "\n".join(item.value for item in app.markdown)
    assert any("Standard PGD bounds" in item.value for item in app.markdown)
    assert any("BPDA PGD bounds" in item.value for item in app.markdown)
    assert len(app.session_state["ram_sim_out"]["proof_cards"]) == 6
    assert app.session_state["sim_attack_replay"]
    assert any("No perturbation measured" in item.value for item in app.info)
    assert any("Heatmap scale: 0 to epsilon" in item.value for item in app.caption)
    import json
    chart_elements = app.get("plotly_chart")
    gradient = json.loads(chart_elements[0].proto.spec)
    deviation = json.loads(chart_elements[1].proto.spec)
    replay = app.session_state["sim_attack_replay"]
    assert gradient["data"][0]["y"] == [
        frame["gradient_norms"][0] if frame["gradient_norms"] is not None else None
        for frame in replay["pgd"]
    ]
    assert deviation["data"][1]["y"] == pytest.approx([
        float((frame["images"][0] - app.session_state["sim_raw_images"][0]).abs().max())
        for frame in replay["bpda"]
    ])
    app.slider(key="sim_replay_step").set_value(1).run(timeout=60)
    assert not app.exception
    assert any("Recorded step 1" in item.value for item in app.markdown)
    assert any("No perturbation measured" in item.value for item in app.info)
    app.button(key="sim_replay_play").click().run(timeout=60)
    assert not app.exception
    assert any("Recorded step 2" in item.value for item in app.markdown)
    assert app.slider(key="sim_replay_step").value == 2

    result = app.session_state["ram_sim_out"]
    for attack in result["measurements"]["attacks"].values():
        attack["asr"] = None
    result["measurements"]["gradient_checks"]["ordinary_gradient_norm"] = None
    result["measurements"]["gradient_checks"]["bpda_gradient_norm"] = None
    result["detector_result"]["signals"] = {}
    app.session_state["ram_sim_out"] = result
    app.run(timeout=60)
    assert not app.exception
    assert any("Standard PGD bounds" in item.value for item in app.markdown)
    assert all(metric.value == "Not available" for metric in app.metric[:3])
    assert any("comparison is unavailable" in item.value for item in app.info)

    app.sidebar.radio[1].set_value("Full RAM++ Swin-Large Backbone (3.0 GB)").run(timeout=60)
    assert not app.exception
    assert "ram_sim_out" not in app.session_state


def test_simulation_displays_failed_and_inconclusive_checks(simulation_demo_images):
    with patch(
        "evaluation.masking_simulation._smoke_check_pipeline",
        return_value={"passed": False, "errors": ["Test pipeline failure"]},
    ):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        select_workspace(app, "Gradient Masking Lab", timeout=60)
        app.sidebar.radio[1].set_value("Fast Diagnostic Simulation (Offline Mock)").run(timeout=60)
        app.button[0].click().run(timeout=120)

    assert not app.exception
    result = app.session_state["ram_sim_out"]
    assert result["proof_cards"][0]["status"] == "FAIL"
    assert all(card["status"] == "INCONCLUSIVE" for card in result["proof_cards"][1:])
    assert any("Test pipeline failure" in item.value for item in app.caption)
    assert any("INCONCLUSIVE" in item.value for item in app.markdown)


def test_simulation_without_images_does_not_load_model_or_generate_noise(tmp_path):
    import config
    paths = dict(config.get_ram_plus_paths())
    paths["ram_root"] = tmp_path
    with patch("config.get_ram_plus_paths", return_value=paths), patch(
        "model.load_model.load_ram_plus_mock_model"
    ) as mock_load:
        app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        select_workspace(app, "Gradient Masking Lab", timeout=60)
        app.sidebar.radio[1].set_value("Fast Diagnostic Simulation (Offline Mock)").run(timeout=60)
        app.button[0].click().run(timeout=60)
        assert not app.exception
        assert any("No input images are available" in item.value for item in app.error)
        assert "ram_sim_out" not in app.session_state
        mock_load.assert_not_called()


def test_dataset_workspace_reports_missing_dataset_and_refuses_synthetic_fallback(tmp_path):
    class ReferenceModel(torch.nn.Module):
        def forward(self, images):
            return torch.ones(images.shape[0], 2, device=images.device)

    model = ReferenceModel()
    with patch("model.load_model.load_ram_plus_model", return_value=(
        model, torch.device("cpu"), ["a", "b"], torch.tensor([0.5, 0.5]), None
    )) as mock_load, patch("attacks.ensemble.evaluate_attack_ensemble") as mock_eval:
        app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        select_workspace(app, "Dataset Tagging Robustness", timeout=60)
        app.text_input(key="ds_annotation_path").set_value(str(tmp_path / "missing.json")).run(timeout=60)
        assert any("Annotated dataset unavailable" in w.value for w in app.warning)

        app.button[0].click().run(timeout=60)
        assert not app.exception
        assert any("synthetic" in err.value.lower() and "disabled" in err.value.lower() for err in app.error)
        mock_load.assert_not_called()
        mock_eval.assert_not_called()


def test_dataset_workspace_loads_tagged_dataset_and_uses_true_labels(tmp_path, isolated_ram_model_cache):
    import json
    from PIL import Image
    from torchvision import transforms

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(img_dir / "img1.png")
    Image.new("RGB", (32, 32), color=(0, 255, 0)).save(img_dir / "img2.png")
    ann_path = tmp_path / "annotations.json"
    ann_path.write_text(
        json.dumps({"img1.png": ["a"], "img2.png": ["b"]}),
        encoding="utf-8",
    )

    class ReferenceModel(torch.nn.Module):
        def forward(self, images):
            return torch.ones(images.shape[0], 2, device=images.device)

    model = ReferenceModel()
    transform = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()])
    captured = {}

    def fake_eval(**kwargs):
        captured["labels"] = kwargs["labels"].detach().cpu()
        return {
            "clean_accuracy": 50.0,
            "fgsm_accuracy": 50.0,
            "pgd_accuracy": 0.0,
            "worst_case_attack_success_rate": 100.0,
            "fgsm_attack_success_rate": 0.0,
            "pgd_attack_success_rate": 100.0,
        }

    diagnostic = {"status": "INCONCLUSIVE", "summary": "Test", "signals": {}}
    with patch("model.load_model.load_ram_plus_model", return_value=(
        model, torch.device("cpu"), ["a", "b"], torch.tensor([0.5, 0.5]), transform
    )), patch("attacks.ensemble.evaluate_attack_ensemble", side_effect=fake_eval), patch(
        "evaluation.gradient_masking.analyze_gradient_masking", return_value=diagnostic
    ):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        select_workspace(app, "Dataset Tagging Robustness", timeout=60)
        app.text_input(key="ds_annotation_path").set_value(str(ann_path)).run(timeout=60)
        app.text_input(key="ds_image_dir").set_value(str(img_dir)).run(timeout=60)
        app.number_input(key="ds_max_samples").set_value(4).run(timeout=60)
        assert any("Up to 2 sample(s)" in item.value for item in app.info)
        assert any("unlisted vocabulary tags are treated as negatives" in item.value.lower() for item in app.info)
        app.checkbox(key="ds_annotations_confirmed").set_value(True).run(timeout=60)

        app.button[0].click().run(timeout=60)

        assert not app.exception
        assert not app.error, [error.value for error in app.error]
        assert captured["labels"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
        text = "\n".join(item.value for item in app.markdown)
        assert "Clean exact-match" in text
        assert "Self-Agreement" not in text
        prov = app.session_state["ram_diag_results"]["provenance"]
        assert prov["loaded_sample_count"] == 2
        assert prov["dataset_total_samples"] == 2
        assert prov["annotation_completeness_confirmed"] is True
        assert "unlisted" in prov["annotation_limitation"].lower()
        assert "TaggedImageDataset" in prov["reference"]

        # In-place annotation JSON change must invalidate stale results
        ann_path.write_text(
            json.dumps({"img1.png": ["b"], "img2.png": ["a"]}),
            encoding="utf-8",
        )
        app.run(timeout=60)
        assert not app.exception
        assert "ram_eval_results" not in app.session_state
        assert "ram_diag_results" not in app.session_state
        assert not app.checkbox(key="ds_annotations_confirmed").value

        # Re-run and verify in-place image content change also invalidates stale results
        app.checkbox(key="ds_annotations_confirmed").set_value(True).run(timeout=60)
        app.button[0].click().run(timeout=60)
        assert "ram_eval_results" in app.session_state
        Image.new("RGB", (32, 32), color=(12, 34, 56)).save(img_dir / "img1.png")
        app.run(timeout=60)
        assert not app.exception
        assert "ram_eval_results" not in app.session_state
        assert not app.checkbox(key="ds_annotations_confirmed").value


def test_dataset_workspace_requires_annotation_confirmation_and_handles_zero_clean_correct(tmp_path, isolated_ram_model_cache):
    import json
    from PIL import Image
    from torchvision import transforms

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (32, 32), color=(255, 0, 0)).save(img_dir / "img1.png")
    ann_path = tmp_path / "annotations.json"
    ann_path.write_text(json.dumps({"img1.png": ["a"]}), encoding="utf-8")

    class ReferenceModel(torch.nn.Module):
        def forward(self, images):
            return torch.ones(images.shape[0], 2, device=images.device)

    model = ReferenceModel()
    transform = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()])
    captured_diag = {}

    def fake_eval(**kwargs):
        return {
            "clean_accuracy": 0.0,
            "fgsm_accuracy": 0.0,
            "pgd_accuracy": 0.0,
            "worst_case_attack_success_rate": None,
            "fgsm_attack_success_rate": None,
            "pgd_attack_success_rate": None,
            "initially_correct_count": 0,
            "total_images": 1,
        }

    def fake_diag(**kwargs):
        captured_diag.update(kwargs)
        return {"status": "INCONCLUSIVE", "summary": "No clean-correct", "signals": {}}

    with patch("model.load_model.load_ram_plus_model", return_value=(
        model, torch.device("cpu"), ["a", "b"], torch.tensor([0.5, 0.5]), transform
    )) as mock_load, patch("attacks.ensemble.evaluate_attack_ensemble", side_effect=fake_eval), patch(
        "evaluation.gradient_masking.analyze_gradient_masking", side_effect=fake_diag
    ):
        app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
        select_workspace(app, "Dataset Tagging Robustness", timeout=60)
        app.text_input(key="ds_annotation_path").set_value(str(ann_path)).run(timeout=60)
        app.text_input(key="ds_image_dir").set_value(str(img_dir)).run(timeout=60)

        # Unconfirmed annotations must fail safely without loading the 3GB model
        app.button[0].click().run(timeout=60)
        assert not app.exception
        assert any("explicitly confirm" in err.value.lower() for err in app.error)
        mock_load.assert_not_called()

        # Once confirmed, 0 clean-correct renders Unavailable without reusing batch rates
        app.checkbox(key="ds_annotations_confirmed").set_value(True).run(timeout=60)
        app.button[0].click().run(timeout=60)
        assert not app.exception
        assert not app.error, [error.value for error in app.error]
        assert "baseline_pgd_asr" not in captured_diag
        assert "baseline_fgsm_asr" not in captured_diag
        text = "\n".join(item.value for item in app.markdown)
        assert text.count("Worst-case ASR") == 1
        assert "Unavailable (0 clean-correct)" in text
        assert any(
            "0/1" in warning.value and "non-exhaustive annotations" in warning.value
            for warning in app.warning
        )
