"""Upgraded RAM++ Image Tagging workspace."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import streamlit as st
from PIL import Image

from ui import workspace_kit as kit
from ui.theme import chip, workspace_header

_SCOPE_KEY = "rampp-v2"
_STATE_KEY = "rampp_v2_state"


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _split_tag_text(value: str) -> List[str]:
    return [part.strip() for part in re.split(r"[,;\n|]+", value) if part.strip()]


def _tag_items(value: Any) -> List[Tuple[str, Optional[float]]]:
    if value is None:
        return []
    if isinstance(value, dict):
        items: List[Tuple[str, Optional[float]]] = []
        for key, score in value.items():
            if isinstance(score, (list, tuple)) and score:
                score = score[0]
            items.append((str(key), _to_float(score)))
        return items
    if isinstance(value, (list, tuple, set)):
        items = []
        for item in value:
            if isinstance(item, dict):
                tag = item.get("tag", item.get("label", item.get("name", "")))
                score = item.get("score", item.get("confidence"))
                items.append((str(tag), _to_float(score)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                items.append((str(item[0]), _to_float(item[1])))
            else:
                for part in _split_tag_text(str(item)):
                    items.append((part, None))
        return [(tag, score) for tag, score in items if tag]
    return [(part, None) for part in _split_tag_text(str(value))]


def _has_confidence(items: Sequence[Tuple[str, Optional[float]]]) -> bool:
    scores = [score for _, score in items if score is not None]
    if not scores:
        return False
    if any(score < 0.0 or score > 1.0 for score in scores):
        return False
    unique = {round(score, 6) for score in scores}
    return len(unique) > 1


def _score_rows(items: Sequence[Tuple[str, Optional[float]]]) -> List[Dict[str, Any]]:
    ordered = sorted(
        [item for item in items if item[1] is not None],
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {
            "rank": rank,
            "tag": tag,
            "score": float(score),
            "pct": float(score) * 100.0,
        }
        for rank, (tag, score) in enumerate(ordered, start=1)
    ]


def _tag_count(value: Any) -> int:
    return len(_tag_items(value))


def _render_rail(has_image: bool, has_result: bool, has_error: bool) -> None:
    if has_error:
        states = ("done", "done", "error", "idle")
        notes = ("received", "normalized", "failed", "pending")
    elif not has_image:
        states = ("active", "idle", "idle", "idle")
        notes = ("awaiting image", "pending", "pending", "pending")
    elif not has_result:
        states = ("done", "done", "active", "idle")
        notes = ("received", "normalized", "ready to run", "pending")
    else:
        states = ("done", "done", "done", "active")
        notes = ("received", "normalized", "complete", "review ready")
    kit.workflow_rail(("Upload", "Normalize", "Tag", "Review"), states, notes)


def _render_results(result: Dict[str, Any]) -> None:
    items_en = _tag_items(result.get("tags_en"))
    has_confidence = _has_confidence(items_en)
    rows = _score_rows(items_en) if has_confidence else []
    latency = float(result.get("latency_ms", 0.0))
    timestamp = result.get("timestamp")

    meta = (
        f"run {result.get('run_id', '—')} · "
        f"{timestamp.strftime('%H:%M:%S') if timestamp else '—'} UTC · "
        f"{latency:.0f} ms"
    )
    kit.section_head("03 / Tag output", "Recognized tags", meta)

    if has_confidence and rows:
        top_tag, top_pct = rows[0]["tag"], rows[0]["pct"]
        mean_pct = sum(row["pct"] for row in rows) / len(rows)
        metrics = [
            ("Tags detected", str(len(items_en)), f"of {len(items_en):,} returned tags", "green"),
            ("Top confidence", f"{top_pct:.1f}%", str(top_tag), ""),
            ("Mean confidence", f"{mean_pct:.1f}%", "across returned tags", ""),
            ("Runtime", f"{latency:.0f} ms", str(result.get("device", "auto")), ""),
        ]
    else:
        metrics = [
            ("Tags detected", str(len(items_en)), "English labels returned", "green"),
            ("Tag format", "Multi-label", "English output", ""),
            ("Runtime", f"{latency:.0f} ms", str(result.get("device", "auto")), ""),
            ("Timestamp", timestamp.strftime("%H:%M:%S") if timestamp else "—", "UTC", ""),
        ]
    kit.metrics_strip(metrics)

    if items_en:
        kit.markup("<div class='wk-note'>Detected tags</div>")
        kit.tag_cloud([tag for tag, _ in items_en], limit=80)
        if has_confidence:
            table_col, chart_col = st.columns([1.15, 1], gap="medium")
            with table_col:
                kit.score_table(
                    rows,
                    "Detected tags · sorted by confidence",
                    top_tag=rows[0]["tag"] if rows else None,
                    max_height=360,
                )
            with chart_col:
                import plotly.graph_objects as go

                top = rows[:15]
                fig = go.Figure(
                    go.Bar(
                        x=[row["pct"] for row in reversed(top)],
                        y=[row["tag"] for row in reversed(top)],
                        orientation="h",
                        marker_color=[
                            "#e8a33d" if row["tag"] == (rows[0]["tag"] if rows else None) else "#5cc8d7"
                            for row in reversed(top)
                        ],
                        text=[f"{row['pct']:.0f}%" for row in reversed(top)],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="%{y} · %{x:.2f}%<extra></extra>",
                    )
                )
                fig.update_xaxes(range=[0, 108], title_text="Confidence (%)", showgrid=True)
                fig.update_yaxes(automargin=True)
                fig.update_layout(showlegend=False)
                kit.plot(fig, height=max(220, 30 * len(top) + 70), left_margin=110)
                st.caption("Tag confidence returned by the RAM++ head.")
        else:
            with st.expander("All returned tags", expanded=False):
                kit.data_table(
                    ("#", "Tag"),
                    [(index + 1, tag) for index, (tag, _) in enumerate(items_en)],
                    "English tag output",
                    numeric_columns=("#",),
                )
    else:
        kit.empty_state(
            "∅",
            "No English tags were returned for this image.",
            "RAM++ completed without positive tags. Try a clearer source image or inspect the raw response below.",
        )

    with st.expander("Raw response", expanded=False):
        st.write("English tags")
        st.write(result.get("tags_en"))

    report = {
        "model": "RAM++ (ram_plus · Swin-Large)",
        "input_file": result.get("filename", ""),
        "image_sha256": result.get("image_hash", ""),
        "image_size": result.get("image_size"),
        "run_id": result.get("run_id", ""),
        "timestamp_utc": timestamp.isoformat() if timestamp else "",
        "device": result.get("device", ""),
        "latency_ms": round(latency, 2),
        "tags_en": [tag for tag, _ in items_en],
    }
    csv_frame = pd.DataFrame(
        [{"tag": tag} for tag, _ in items_en]
    )
    col_json, col_csv = st.columns(2)
    with col_json:
        st.download_button(
            "Download JSON report",
            data=json.dumps(report, indent=2),
            file_name=f"rampp_tags_{result.get('run_id', 'run')}.json",
            mime="application/json",
            key="rampp_v2_download_json",
            use_container_width=True,
        )
    with col_csv:
        st.download_button(
            "Download tag CSV",
            data=csv_frame.to_csv(index=False).encode("utf-8"),
            file_name=f"rampp_tags_{result.get('run_id', 'run')}.csv",
            mime="text/csv",
            key="rampp_v2_download_csv",
            use_container_width=True,
        )


def render_tagging_workspace(run_tagging: Callable[[Image.Image], Dict[str, Any]]) -> None:
    kit.inject_css()
    workspace_header(
        "RAM++ Image Tagging",
        "RAM++ Image Tagging",
        "Upload an image, prepare the RAM++ 384×384 input, and inspect the full "
        "multi-label tag response with optional calibrated confidences.",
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
                kit.panel_head("01", "Source image", "JPG · PNG · WEBP")
                uploaded = st.file_uploader(
                    "Source image",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="rampp_v2_upload",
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
                            "Stored in this session only. Tagging runs on the local "
                            "ModelShield runtime."
                        )
                    else:
                        st.error(f"Could not decode this image: {decode_error}")
                else:
                    kit.empty_state(
                        "▧",
                        "Awaiting source image.",
                        "Drop a photo into the field above. ModelShield will verify it, "
                        "resize a preview to 384×384, and prepare the tensor for local "
                        "RAM++ tagging.",
                    )
                    kit.note("Accepted: JPG, JPEG, PNG, WEBP · multi-label tagging · no remote upload")

        state = st.session_state.get(_STATE_KEY)
        if not isinstance(state, dict) or state.get("image_hash") != image_hash:
            state = {"image_hash": image_hash, "result": None, "error": None}
            st.session_state[_STATE_KEY] = state

        if image is not None and state.get("result"):
            previous_size = state["result"].get("image_size")
            if previous_size != [image.width, image.height]:
                state["result"] = None
                st.session_state[_STATE_KEY] = state

        result = state.get("result")
        error = state.get("error")

        with exec_col:
            with st.container(border=True):
                kit.panel_head("02", "Tagging run", "RAM++ · SWIN-L")
                kit.kv_rows(
                    [
                        ("Target", "RAM++ (ram_plus)"),
                        ("Backbone", "Swin-Large"),
                        ("Input", "384 × 384 · RGB"),
                        ("Task", "Multi-label tagging"),
                        ("Device", result.get("device", "auto") if result else "auto"),
                    ]
                )
                st.write("")
                run_clicked = st.button(
                    "Re-run tagging" if result else "Generate tags",
                    type="primary",
                    key="rampp_v2_run",
                    disabled=image is None,
                    use_container_width=True,
                )
                if run_clicked and image is not None:
                    with st.spinner("Loading RAM++ and generating tags..."):
                        try:
                            computed = run_tagging(image)
                            computed["timestamp"] = datetime.now(timezone.utc)
                            computed["filename"] = uploaded.name if uploaded else "image"
                            computed["image_hash"] = image_hash or ""
                            computed["image_size"] = [image.width, image.height]
                            seed = f"{image_hash}:{computed['timestamp'].isoformat()}"
                            computed["run_id"] = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8].upper()
                            state["result"] = computed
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
                    st.error(f"RAM++ could not process this image: {error}")
                    st.caption(
                        "Confirm the RAM++ checkpoint is installed and the admission "
                        "gate has cleared it, then try again."
                    )
                elif result:
                    kit.status_strip(
                        [
                            chip("complete", "green", True),
                            chip("run " + str(result.get("run_id", "—"))),
                            chip(f"{float(result.get('latency_ms', 0.0)):.0f} ms"),
                            chip(str(result.get("device", "auto"))),
                        ]
                    )
                    st.caption(
                        f"Executed {result['timestamp'].strftime('%H:%M:%S')} UTC · "
                        f"{_tag_count(result.get('tags_en'))} English tags"
                    )
                    if st.button(
                        "Clear run",
                        type="secondary",
                        key="rampp_v2_clear",
                        use_container_width=True,
                    ):
                        st.session_state[_STATE_KEY] = {
                            "image_hash": image_hash,
                            "result": None,
                            "error": None,
                        }
                        st.rerun()
                else:
                    kit.empty_state(
                        "▸",
                        "Idle — awaiting execution.",
                        "The first run may take longer while RAM++ weights load. "
                        "Subsequent runs reuse the cached model.",
                    )
                    kit.note("Output is a multi-label tag set, not a single class prediction.")

        with rail_placeholder.container():
            _render_rail(
                has_image=image is not None,
                has_result=result is not None,
                has_error=bool(error),
            )

        if result is not None and image is not None and not error:
            _render_results(result)
