import json
from io import BytesIO
from pathlib import Path

import streamlit as st

from evaluation.resnet_objects import DEFAULT_CHECKPOINT, diagnose


from ui import workspace_kit as kit
from ui.theme import apply_theme, sidebar_extra_link, topbar, workspace_header

apply_theme("ResNet-50 Diagnostics")
kit.inject_css()
sidebar_extra_link("/", "OPS", "Mission Control")
topbar("ResNet-50 Diagnostics", family="ResNet-50")
workspace_header(
    "ResNet-50 Diagnostics", "ResNet-50 gradient-masking diagnostics",
    "Upload up to eight photos and select the actual object in each. "
    "The detector uses the labels to measure which clean predictions were correct.",
)
with st.container(border=True):
    kit.panel_head("01", "Diagnostic input", "1–8 labeled photos")
    checkpoint = st.text_input("Seven-class checkpoint", value=str(DEFAULT_CHECKPOINT))
    photos = st.file_uploader(
        "Labeled photos", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
    )

examples = []
if photos:
    with st.container(border=True):
        kit.section_head("02 / Labels", "Sample labels", f"{min(len(photos), 8)} of 8 photos")
        if len(photos) > 8:
            st.warning("Select at most eight photos.")
        label_columns = st.columns(min(4, len(photos)))
        for index, photo in enumerate(photos[:8]):
            with label_columns[index % len(label_columns)]:
                st.image(photo, caption=photo.name, use_container_width=True)
                label = st.selectbox(
                    f"Actual object in {photo.name}",
                    ["cat", "dog", "flower", "phone", "truck", "umbrella", "watch"],
                    index=None, key=f"object-{index}-{photo.file_id}",
                )
            examples.append((photo, label))

_labels_ready = bool(examples) and all(label is not None for _, label in examples)
kit.workflow_rail(
    ("Ingest", "Label", "Diagnose", "Report"),
    ("done" if photos else "active",
     "done" if _labels_ready else ("active" if photos else "idle"),
     "active" if _labels_ready and len(photos) <= 8 else "idle",
     "idle"),
    (f"{len(photos)} photo(s)" if photos else "awaiting upload",
     "complete" if _labels_ready else "select actual objects",
     "ready" if _labels_ready and len(photos) <= 8 else "pending",
     "generated after run"),
)

if st.button(
    "Run diagnostics",
    disabled=not examples or len(photos) > 8 or any(label is None for _, label in examples),
):
    try:
        with st.spinner("Evaluating gradient-masking signals..."):
            result = diagnose(
                Path(checkpoint),
                [(BytesIO(photo.getvalue()), label) for photo, label in examples],
            )
        kit.section_head("03 / Result", "Diagnostic result", str(result.get("status", "")))
        with st.container(border=True):
            st.subheader(result["status"])
            st.write(result["summary"])
            st.json(result, expanded=False)
        st.download_button(
            "Download report", json.dumps(result, indent=2), "resnet50-diagnostics.json",
        )
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        st.error(str(exc))
