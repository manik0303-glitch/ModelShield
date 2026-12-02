"""Upgraded Create an Adversarial Image workspace."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

import streamlit as st
from PIL import Image

from ui import workspace_kit as kit
from ui.theme import chip, workspace_header

_SCOPE_KEY = "adv-v2"
_STATE_KEY = "adv_v2_state"


def _render_rail(has_image: bool, has_result: bool, has_error: bool) -> None:
    if has_error:
        states = ("done", "done", "error", "idle")
        notes = ("received", "configured", "failed", "pending")
    elif not has_image:
        states = ("active", "idle", "idle", "idle")
        notes = ("awaiting image", "pending", "pending", "pending")
    elif not has_result:
        states = ("done", "done", "active", "idle")
        notes = ("received", "configured", "ready to run", "pending")
    else:
        states = ("done", "done", "done", "active")
        notes = ("received", "configured", "complete", "review ready")
    kit.workflow_rail(("Upload", "Configure", "Attack", "Review"), states, notes)


def _render_results(
    result: Dict[str, Any],
    settings: Dict[str, Any],
    mappings: Dict[str, Any],
) -> None:
    clean_tags = list(result["clean_tags"])
    adv_tags = list(result["adv_tags"])
    dropped = sorted(set(clean_tags) - set(adv_tags))
    added = sorted(set(adv_tags) - set(clean_tags))
    attack_type = result.get("attack_type", settings.get("attack_type", "FGSM"))
    epsilon_pixels = int(result.get("epsilon_pixels", settings.get("epsilon_pixels", 0)))
    latency = float(result.get("latency_ms", 0.0))
    timestamp = result.get("timestamp")
    meta = (
        f"{attack_type} · ε {epsilon_pixels}/255 · "
        f"{timestamp.strftime('%H:%M:%S') if timestamp else '—'} UTC · {latency:.0f} ms"
    )
    kit.section_head("03 / Attack outcome", "Perturbation effects", meta)

    kit.metrics_strip(
        [
            ("Clean tags", str(len(clean_tags)), "detected before attack", ""),
            ("Adversarial tags", str(len(adv_tags)), "detected after attack", ""),
            ("Suppressed", str(len(dropped)), "clean → absent", "red" if dropped else ""),
            ("Newly detected", str(len(added)), "absent → clean", "amber" if added else ""),
        ]
    )

    left, right = st.columns(2, gap="medium")
    with left:
        kit.media_label("Original input", "384 × 384")
        st.image(result["resized_image"], use_container_width=True)
        kit.markup("<div class='wk-note'>Clean tag set</div>")
        kit.tag_cloud(clean_tags, limit=60)
    with right:
        kit.media_label(f"{attack_type} adversarial", f"ε {epsilon_pixels}/255")
        st.image(result["adv_image"], use_container_width=True)
        kit.markup("<div class='wk-note'>Adversarial tag set</div>")
        kit.tag_cloud(adv_tags, limit=60)

    if not dropped and not added:
        kit.empty_state(
            "=",
            "Tag set remained unchanged under this perturbation budget.",
            "The attack completed but no predicted tag crossed its decision threshold. "
            "Increase epsilon or switch attack method to explore a stronger perturbation.",
        )
        change_text = "no predicted tag changes observed"
    else:
        change_text = "predicted tags changed"
        diff_left, diff_right = st.columns(2, gap="medium")
        with diff_left:
            kit.markup("<div class='wk-note'>Tags suppressed by attack</div>")
            if dropped:
                kit.tag_cloud(dropped, tone="red")
            else:
                kit.empty_state("—", "No tags suppressed.", "Every clean tag survived the attack.")
        with diff_right:
            kit.markup("<div class='wk-note'>Newly detected tags</div>")
            if added:
                kit.tag_cloud(added, tone="amber")
                st.caption("New tags differ from the clean prediction; their truth has not been verified.")
            else:
                kit.empty_state("—", "No new tags.", "The attack did not create additional detections.")

    kit.section_head("04 / Registry", "MITRE ATLAS Mapping", f"registry {mappings.get('release', '—')}")
    kit.data_table(
        ("Field", "Value"),
        [
            ("Technique", f"{mappings['attack'].technique_id} — {mappings['attack'].technique_name}"),
            ("Technique role", f"Simulated white-box {attack_type} tag-suppression attack"),
            ("Evasion goal", f"{mappings['evasion'].technique_id} — {mappings['evasion'].technique_name}"),
            ("Observed effect", change_text),
        ],
        "ATLAS mapping",
        max_height=260,
    )
    st.caption(
        f"ATLAS registry {mappings.get('release', '—')}. This describes this single-image attack, "
        "not a CI gate verdict or a security certification."
    )

    report = {
        "workspace": "Create an Adversarial Image",
        "model": "RAM++ (ram_plus · Swin-Large)",
        "input_file": result.get("filename", ""),
        "image_sha256": result.get("image_hash", ""),
        "run_id": result.get("run_id", ""),
        "timestamp_utc": timestamp.isoformat() if timestamp else "",
        "attack_type": attack_type,
        "epsilon_pixels": epsilon_pixels,
        "epsilon": result.get("epsilon"),
        "pgd_steps": result.get("pgd_steps"),
        "device": result.get("device", ""),
        "latency_ms": round(latency, 2),
        "clean_tags": clean_tags,
        "adversarial_tags": adv_tags,
        "suppressed_tags": dropped,
        "newly_detected_tags": added,
        "atlas_release": mappings.get("release", ""),
    }
    col_json, col_csv = st.columns(2)
    with col_json:
        st.download_button(
            "Download JSON report",
            data=json.dumps(report, indent=2),
            file_name=f"adversarial_image_{result.get('run_id', 'run')}.json",
            mime="application/json",
            key="adv_v2_download_json",
            use_container_width=True,
        )
    with col_csv:
        import pandas as pd

        rows = [
            {"tag": tag, "state": "clean_only" if tag in dropped else ("both" if tag in adv_tags else "clean")}
            for tag in clean_tags
        ] + [{"tag": tag, "state": "adversarial_only"} for tag in added]
        st.download_button(
            "Download tag diff (CSV)",
            data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
            file_name=f"adversarial_tags_{result.get('run_id', 'run')}.csv",
            mime="text/csv",
            key="adv_v2_download_csv",
            use_container_width=True,
        )


def render_adversarial_workspace(
    run_attack: Callable[[Image.Image, str, int, int], Dict[str, Any]],
    get_mapping: Callable[[str], Any],
    atlas_release: str,
) -> None:
    kit.inject_css()
    workspace_header(
        "Create an Adversarial Image",
        "Create an Adversarial Image",
        "Generate multi-label adversarial perturbations against RAM++ using FGSM or PGD "
        "guided by binary cross-entropy with logits (tag-flipping attack).",
    )

    with st.container(key=_SCOPE_KEY):
        rail_placeholder = st.empty()

        input_col, exec_col = st.columns([1.1, 0.9], gap="medium")

        uploaded = None
        uploaded_bytes = b""
        image: Optional[Image.Image] = None
        image_hash: Optional[str] = None
        decode_error: Optional[str] = None

        with input_col:
            with st.container(border=True):
                kit.panel_head("01", "Source image", "JPG · PNG · JPEG")
                uploaded = st.file_uploader(
                    "Choose an image",
                    type=["jpg", "jpeg", "png"],
                    key="adv_v2_upload",
                    label_visibility="collapsed",
                )
                if uploaded is not None:
                    uploaded_bytes, uploaded_name = kit.upload_bytes(uploaded)
                    image_hash = hashlib.sha256(uploaded_bytes).hexdigest()
                    try:
                        image = Image.open(io.BytesIO(uploaded_bytes)).convert("RGB")
                    except Exception as exc:
                        decode_error = str(exc)
                        image = None
                    if image is not None:
                        resized = image.resize((384, 384))
                        media_left, media_right = st.columns(2)
                        with media_left:
                            kit.media_label("Source", kit.fmt_dimensions(image))
                            st.image(image, use_container_width=True)
                        with media_right:
                            kit.media_label("Model input", "384 × 384")
                            st.image(resized, use_container_width=True)
                        kit.kv_rows(
                            [
                                ("File", uploaded_name),
                                ("Size", kit.fmt_bytes(len(uploaded_bytes))),
                                ("Format", image.format or "RGB"),
                                ("SHA-256", image_hash[:16] + "…"),
                            ]
                        )
                        kit.note(
                            "The adversarial example is generated locally and exists only "
                            "in this session."
                        )
                    else:
                        st.error(f"Could not decode this image: {decode_error}")
                else:
                    kit.empty_state(
                        "▧",
                        "Awaiting source image.",
                        "Upload an image to generate a targeted multi-label perturbation. "
                        "The clean prediction becomes the attack target.",
                    )
                    kit.note("Accepted: JPG, JPEG, PNG · white-box attack · no remote upload")

        with exec_col:
            with st.container(border=True):
                kit.panel_head("02", "Attack configuration", "RAM++ · SWIN-L")
                attack_type = st.selectbox(
                    "Attack method",
                    ["FGSM", "PGD"],
                    key="attack_method",
                )
                epsilon_pixels = st.slider(
                    "Perturbation budget (epsilon, pixel levels / 255)",
                    min_value=1,
                    max_value=16,
                    value=4,
                    key="adv_v2_epsilon",
                )
                pgd_steps = 10
                if attack_type == "PGD":
                    pgd_steps = st.slider(
                        "PGD iterations",
                        min_value=1,
                        max_value=20,
                        value=10,
                        key="adv_v2_pgd_steps",
                    )
                kit.kv_rows(
                    [
                        ("Target", "RAM++ (ram_plus)"),
                        ("Task", "Multi-label tag flipping"),
                        ("Loss", "BCE with logits"),
                        ("Epsilon", f"{epsilon_pixels}/255"),
                        ("Iterations", str(pgd_steps) if attack_type == "PGD" else "single step"),
                        ("Device", "auto"),
                    ]
                )
                st.write("")
                run_clicked = st.button(
                    "Regenerate Adversarial Image" if st.session_state.get(_STATE_KEY, {}).get("result")
                    else "Generate Adversarial Image",
                    type="primary",
                    key="adv_v2_run",
                    disabled=image is None,
                    use_container_width=True,
                )

                settings = {
                    "attack_type": attack_type,
                    "epsilon_pixels": epsilon_pixels,
                    "pgd_steps": pgd_steps,
                }

                state = st.session_state.get(_STATE_KEY)
                if not isinstance(state, dict) or state.get("image_hash") != image_hash:
                    state = {"image_hash": image_hash, "result": None, "error": None, "settings": None}
                    st.session_state[_STATE_KEY] = state

                if image is not None and state.get("result"):
                    previous_size = state["result"].get("image_size")
                    if previous_size != [image.width, image.height]:
                        state["result"] = None
                        st.session_state[_STATE_KEY] = state

                result = state.get("result")
                error = state.get("error")

                if run_clicked and image is not None:
                    with st.spinner("Generating adversarial perturbation..."):
                        try:
                            computed = run_attack(image, attack_type, epsilon_pixels, pgd_steps)
                            computed["timestamp"] = datetime.now(timezone.utc)
                            computed["filename"] = uploaded_name
                            computed["image_hash"] = image_hash or ""
                            computed["image_size"] = [image.width, image.height]
                            seed = f"{image_hash}:{computed['timestamp'].isoformat()}:{settings}"
                            computed["run_id"] = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
                            computed["epsilon_pixels"] = epsilon_pixels
                            computed["pgd_steps"] = pgd_steps
                            state["result"] = computed
                            state["settings"] = dict(settings)
                            state["error"] = None
                            result = computed
                            error = None
                        except Exception as exc:
                            state["result"] = None
                            state["error"] = str(exc)
                            result = None
                            error = str(exc)
                        st.session_state[_STATE_KEY] = state

                if error:
                    st.error(f"Adversarial generation failed: {error}")
                    st.caption(
                        "Confirm the RAM++ checkpoint is installed and the admission "
                        "gate has cleared it, then try again."
                    )
                elif result:
                    kit.status_strip(
                        [
                            chip("complete", "green", True),
                            chip("run " + str(result.get("run_id", "—"))),
                            chip(str(result.get("attack_type", attack_type))),
                            chip(f"ε {result.get('epsilon_pixels', epsilon_pixels)}/255"),
                            chip(str(result.get("device", "auto"))),
                        ]
                    )
                    st.caption(
                        f"Executed {result['timestamp'].strftime('%H:%M:%S')} UTC · "
                        f"{len(result.get('clean_tags', []))} clean tags → "
                        f"{len(result.get('adv_tags', []))} adversarial tags"
                    )
                    if state.get("settings") != settings:
                        st.info("Displayed results were produced with different attack settings. Run again to refresh.")
                    if st.button(
                        "Clear run",
                        type="secondary",
                        key="adv_v2_clear",
                        use_container_width=True,
                    ):
                        st.session_state[_STATE_KEY] = {
                            "image_hash": image_hash,
                            "result": None,
                            "error": None,
                            "settings": None,
                        }
                        st.rerun()
                else:
                    kit.empty_state(
                        "▸",
                        "Idle — awaiting attack.",
                        "Clean predictions are computed first and used as the attack target. "
                        "The first run may take longer while RAM++ weights load.",
                    )
                    kit.note("FGSM applies one step; PGD iterates with random start.")

        with rail_placeholder.container():
            _render_rail(
                has_image=image is not None,
                has_result=result is not None,
                has_error=bool(error),
            )

        if result is not None and image is not None and not error:
            attack_mapping = get_mapping(f"{str(result.get('attack_type', attack_type)).lower()}_tag_suppression")
            evasion_mapping = get_mapping("evasion_goal")
            mappings = {
                "attack": attack_mapping,
                "evasion": evasion_mapping,
                "release": atlas_release,
            }
            _render_results(result, state.get("settings") or settings, mappings)
