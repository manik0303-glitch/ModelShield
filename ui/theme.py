"""ModelShield mission-control design system.

The visual language is a dense dark operations console: near-black canvas,
hairline panels, IBM Plex typography, amber/green/red/cyan status accents and
small mono labels.  ``apply_theme`` styles Streamlit widgets, Plotly, Altair and
Matplotlib.  ``workspace_header`` renders the feature header, pipeline path and
context strip.  The chart/table helpers keep every workspace visually aligned
without changing any evaluation logic.
"""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import streamlit as st

PALETTE = {
    "bg": "#080b0e",
    "rail": "#0b0f13",
    "bg_alt": "#0a0e12",
    "panel": "#0e1419",
    "panel_hi": "#121a21",
    "panel_hi2": "#162029",
    "border": "#222e37",
    "border_hi": "#31404b",
    "text": "#e7eef3",
    "text_hi": "#f3f8fb",
    "text_2": "#b6c3cc",
    "muted": "#8394a1",
    "dim": "#5b6b77",
    "amber": "#e8a33d",
    "amber_soft": "rgba(232,163,61,.10)",
    "red": "#ff5c5c",
    "red_soft": "rgba(255,92,92,.10)",
    "green": "#46c46f",
    "green_soft": "rgba(70,196,111,.10)",
    "cyan": "#5cc8d7",
    "cyan_soft": "rgba(92,200,215,.10)",
}
P = PALETTE

SANS_STACK = "'IBM Plex Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"
MONO_STACK = "'IBM Plex Mono', 'Cascadia Code', Consolas, monospace"
COLORWAY = [P["amber"], P["cyan"], P["green"], P["red"], P["muted"]]
GRID = "#18222a"

# Per-feature identity: accent colour, glyph, code, path and context strip.
FEATURES: Dict[str, Dict[str, object]] = {
    "RAM++ Image Tagging": {
        "code": "TAG", "icon": "◈", "accent": P["cyan"], "kicker": "Recognition",
        "path": ["image", "ram++", "tag head", "tags"],
        "chips": ["384×384 input", "multi-label"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Input", "384×384 RGB"),
            ("Output", "Tag + confidence"),
            ("Mode", "Single image"),
        ],
    },
    "Test Your Own Image": {
        "code": "PROBE", "icon": "◎", "accent": P["cyan"], "kicker": "Probe",
        "path": ["image", "transform", "ram++", "tags"],
        "chips": ["384×384 input", "single or batch"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Transform", "384×384 RGB"),
            ("Output", "Tag confidence"),
            ("Mode", "Interactive"),
        ],
    },
    "Create an Adversarial Image": {
        "code": "ATTACK", "icon": "⚔", "accent": P["red"], "kicker": "Evasion",
        "path": ["image", "fgsm / pgd", "ram++", "tag diff"],
        "chips": ["BCE-with-logits loss", "L∞ budget"],
        "context": [
            ("Attack", "FGSM / PGD"),
            ("Budget", "ε 1–16 / 255"),
            ("Objective", "BCE with logits"),
            ("Output", "Tag diff"),
        ],
    },
    "Dataset Tagging Robustness": {
        "code": "AUDIT", "icon": "▤", "accent": P["amber"], "kicker": "Dataset audit",
        "path": ["images", "attacks", "ram++", "masking signals", "verdict"],
        "chips": ["multi-image", "ground truth"],
        "context": [
            ("Dataset", "TaggedImageDataset"),
            ("Attacks", "FGSM + PGD"),
            ("Diagnostics", "Gradient masking"),
            ("Output", "Robustness verdict"),
        ],
    },
    "Gradient Masking Lab": {
        "code": "LAB", "icon": "⌬", "accent": P["cyan"], "kicker": "Simulation",
        "path": ["images", "quantization", "pgd", "bpda", "verdict"],
        "chips": ["controlled simulation", "Athalye et al. 2018"],
        "context": [
            ("Defense", "Input quantization"),
            ("Attacks", "PGD / BPDA"),
            ("Reference", "Athalye et al. 2018"),
            ("Output", "Masking verdict"),
        ],
    },
    "Test CIFAR-10 Dataset": {
        "code": "CIFAR", "icon": "▦", "accent": P["green"], "kicker": "Classification",
        "path": ["cifar-10", "fgsm", "pgd-10", "trust flag"],
        "chips": ["single-label", "32×32 images"],
        "context": [
            ("Dataset", "CIFAR-10"),
            ("Attacks", "FGSM + PGD"),
            ("Integrity", "Trust flag"),
            ("Output", "Robustness report"),
        ],
    },
    "Model Security Regression Gate": {
        "code": "GATE", "icon": "⛨", "accent": P["amber"], "kicker": "Regression gate",
        "path": ["baseline", "candidate", "delta", "verdict"],
        "chips": ["snapshot compare", "CI evidence"],
        "context": [
            ("Baseline", "Snapshot / live"),
            ("Candidate", "Checkpoint / snapshot"),
            ("Evidence", "Metric deltas"),
            ("Output", "Gate verdict"),
        ],
    },
    "Defense Verification Lab": {
        "code": "DEF", "icon": "⛉", "accent": P["green"], "kicker": "Defense",
        "path": ["images", "defense", "attack", "bpda", "verdict"],
        "chips": ["defense check", "adaptive attack"],
        "context": [
            ("Defense", "Input quantization"),
            ("Attacks", "FGSM + PGD"),
            ("Dataset", "CIFAR-10"),
            ("Output", "Recovery analysis"),
        ],
    },
    "🛡️ Semantic Security Firewall": {
        "code": "FW", "icon": "🛡️", "accent": P["amber"], "kicker": "Blue team policy gate",
        "path": ["image", "ram++", "policy", "enforcement", "audit"],
        "chips": ["ALLOW / HOLD / BLOCK", "human review"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Policy", "Tag-level rules"),
            ("Actions", "ALLOW / HOLD / BLOCK"),
            ("Audit", "SHA-256 event log"),
        ],
    },
    "Red Team": {
        "code": "RED", "icon": "⚑", "accent": P["red"], "kicker": "Investigation",
        "path": ["image", "attack", "ram++", "verdict"],
        "chips": ["red team", "replayable"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Attack", "Adaptive policy"),
            ("Evidence", "Replayable run"),
            ("Output", "Technical debrief"),
        ],
    },
    "Adaptive Red-Team Orchestrator": {
        "code": "RED", "icon": "⚑", "accent": P["red"], "kicker": "Adaptive Red Team",
        "path": ["image", "preflight", "fgsm", "pgd", "defense", "debrief"],
        "chips": ["RAM++ Swin-L", "replayable", "copilot"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Attack", "Adaptive FGSM / PGD"),
            ("Evidence", "Replay + Batch GPU"),
            ("Output", "Passport-bindable audit"),
        ],
    },
    "Runtime Monitoring": {
        "code": "MON", "icon": "◉", "accent": P["green"], "kicker": "Monitoring",
        "path": ["requests", "telemetry", "drift checks", "alerts", "IR triage"],
        "chips": ["live telemetry", "threshold alerts"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Signals", "Tags · latency · errors"),
            ("Alerts", "Configured thresholds"),
            ("Output", "IR triage queue"),
        ],
    },
    "ResNet-50 Diagnostics": {
        "code": "R50", "icon": "⌁", "accent": P["cyan"], "kicker": "Diagnostics",
        "path": ["photos", "resnet-50", "attacks", "masking signals"],
        "chips": ["7 classes", "up to 8 photos"],
        "context": [
            ("Model", "ResNet-50 · 7 classes"),
            ("Input", "≤ 8 labeled photos"),
            ("Attacks", "FGSM + PGD"),
            ("Output", "Masking report"),
        ],
    },
    "Security Passport & Gateway": {
        "code": "PASS", "icon": "⛨", "accent": P["green"], "kicker": "Blue Team · Zero Trust",
        "path": ["register", "static safety", "sha-256", "evidence", "passport", "admit"],
        "chips": ["supply chain", "admission gateway", "ATLAS"],
        "context": [
            ("Target", "RAM++ · Swin-L"),
            ("Control", "Mandatory Admission Gateway"),
            ("Integrity", "SHA-256 + Static Scan"),
            ("Output", "Verifiable Security Passport"),
        ],
    },
}

_FONTS = (
    "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:"
    "wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');"
)

# Plain string with __TOKEN__ placeholders so CSS braces/percent signs need no
# escaping.  Every token is substituted in :func:`_stylesheet`.
_CSS = """
:root {
  --ms-bg:__bg__; --ms-rail:__rail__; --ms-bg-alt:__bg_alt__;
  --ms-panel:__panel__; --ms-panel-hi:__panel_hi__; --ms-panel-hi2:__panel_hi2__;
  --ms-border:__border__; --ms-border-hi:__border_hi__;
  --ms-text:__text__; --ms-text-hi:__text_hi__; --ms-text-2:__text_2__;
  --ms-muted:__muted__; --ms-dim:__dim__;
  --ms-amber:__amber__; --ms-amber-soft:__amber_soft__;
  --ms-red:__red__; --ms-red-soft:__red_soft__;
  --ms-green:__green__; --ms-green-soft:__green_soft__;
  --ms-cyan:__cyan__; --ms-cyan-soft:__cyan_soft__;
  --ms-accent:__amber__; --ms-team:__red__; --ms-team-soft:__red_soft__;
  --ms-mono:'IBM Plex Mono','Cascadia Code',Consolas,monospace;
  --ms-sans:'IBM Plex Sans','Segoe UI',system-ui,-apple-system,sans-serif;
}
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
  background-color:var(--ms-bg) !important; color:var(--ms-text);
  font-family:var(--ms-sans);
}
[data-testid="stAppViewContainer"] {
  font-size:14px;
  background-image:
    linear-gradient(rgba(255,255,255,.028) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.028) 1px, transparent 1px),
    radial-gradient(ellipse at 50% 35%, rgba(22,32,41,.16), transparent 65%);
  background-size:34px 34px, 34px 34px, 100% 100%;
  background-attachment:fixed;
}
[data-testid="stMain"] { background:transparent !important; }
[data-testid="stHeader"] { background:transparent !important; }
[data-testid="stDecoration"], #MainMenu, footer,
[data-testid="stStatusWidget"], [data-testid="stSidebarNav"],
[data-testid="stSidebarNavSeparator"] { display:none !important; }
.block-container { padding:12px 18px 28px 18px !important; max-width:1800px; }
[data-testid="stVerticalBlock"] { gap:.55rem; }
[data-testid="stHorizontalBlock"] { gap:.7rem; }

/* Typography */
h1,h2,h3,h4,h5,h6 {
  font-family:var(--ms-sans) !important; color:var(--ms-text) !important;
  letter-spacing:-.01em;
}
h1 { font-size:1.7rem !important; font-weight:600 !important; line-height:1.2; }
h2 { font-size:1.18rem !important; font-weight:600 !important; line-height:1.3; }
h3 {
  font-size:12.5px !important; font-weight:600 !important;
  font-family:var(--ms-sans) !important; text-transform:uppercase;
  letter-spacing:.045em !important; color:var(--ms-text-2) !important;
  padding:0 0 7px 0 !important; margin:16px 0 9px 0 !important;
  border-bottom:1px solid var(--ms-border);
}
h3::before {
  content:""; display:inline-block; width:7px; height:7px; margin-right:9px;
  background:var(--ms-accent); vertical-align:middle;
}
h4 {
  font-size:11.5px !important; font-weight:600 !important;
  font-family:var(--ms-sans) !important; text-transform:uppercase;
  letter-spacing:.05em !important; color:var(--ms-text-2) !important;
  border-left:2px solid var(--ms-accent); padding-left:8px;
  margin:12px 0 6px 0 !important;
}
h5, h6 {
  font-size:10px !important; font-family:var(--ms-mono) !important;
  text-transform:uppercase; letter-spacing:.12em !important;
  color:var(--ms-muted) !important;
}
p, li { font-size:.95rem; line-height:1.62; color:var(--ms-text-2); }
[data-testid="stMarkdownContainer"] p { color:var(--ms-text-2); }
strong, b { color:var(--ms-text); font-weight:600; }
a { color:var(--ms-amber); text-decoration:none; }
a:hover { color:var(--ms-text); }
code, pre, kbd {
  font-family:var(--ms-mono) !important; background:var(--ms-panel-hi) !important;
  color:var(--ms-amber) !important; border:1px solid var(--ms-border);
  border-radius:2px !important; font-size:.86em !important;
}
pre { padding:10px 12px !important; overflow:auto; }
hr, [data-testid="stDivider"] { border-color:var(--ms-border) !important; }
[data-testid="stCaptionContainer"] {
  font-family:var(--ms-mono); font-size:11px; color:var(--ms-dim) !important;
  letter-spacing:.03em; line-height:1.55;
}
[data-testid="stWidgetLabel"] p {
  font-family:var(--ms-mono); font-size:11px !important;
  letter-spacing:.08em; text-transform:uppercase; color:var(--ms-muted) !important;
}

/* Top bar */
.ms-topbar {
  display:flex; align-items:center; gap:12px; min-height:44px; padding:0 12px;
  margin:0 0 10px 0; background:var(--ms-bg-alt); border:1px solid var(--ms-border);
  border-radius:2px; font-family:var(--ms-mono); font-size:10.5px;
}
.ms-brand { display:flex; align-items:center; gap:8px; }
.ms-logo {
  width:24px; height:24px; border:1px solid var(--ms-border-hi); border-radius:3px;
  display:grid; place-items:center; background:var(--ms-panel-hi);
  color:var(--ms-amber); font-family:var(--ms-mono); font-size:12px; font-weight:600;
}
.ms-brand-word {
  font-family:var(--ms-mono); font-size:10.5px; font-weight:600;
  letter-spacing:.14em; color:var(--ms-text);
}
.ms-brand-slash { color:var(--ms-dim); }
.ms-brand-sub { color:var(--ms-dim); font-size:9.5px; letter-spacing:.14em; }
.ms-team-badge {
  border:1px solid var(--ms-team); border-radius:2px; padding:3px 6px;
  color:var(--ms-team); font-size:8px; letter-spacing:.08em;
  text-transform:uppercase;
}
.ms-mission-select {
  display:flex; align-items:center; gap:8px; height:26px; padding:0 9px;
  border:1px solid var(--ms-border); border-radius:3px; background:var(--ms-panel);
  color:var(--ms-text-2); margin-left:6px;
}
.ms-mission-select .sep { color:var(--ms-dim); }
.ms-mission-select .id { color:var(--ms-text); }
.ms-team-badge {
  font-family:var(--ms-mono); font-size:8.5px; letter-spacing:.12em;
  text-transform:uppercase; padding:2px 6px; border-radius:2px;
  border:1px solid var(--ms-team); color:var(--ms-team);
  background:var(--ms-team-soft);
}
.ms-top-right { margin-left:auto; display:flex; align-items:center; gap:7px; }
.ms-avatar {
  width:24px; height:24px; border:1px solid var(--ms-border-hi); border-radius:3px;
  display:grid; place-items:center; background:var(--ms-panel-hi);
  color:var(--ms-text-2); font-family:var(--ms-mono); font-size:8px;
}

/* Chips */
.ms-chip {
  display:inline-flex; align-items:center; gap:5px; font-family:var(--ms-mono);
  font-size:10px; letter-spacing:.06em; text-transform:uppercase;
  padding:3px 8px; border:1px solid var(--ms-border-hi); border-radius:2px;
  color:var(--ms-muted); background:var(--ms-panel); white-space:nowrap;
}
.ms-chip.dot::before {
  content:""; width:5px; height:5px; border-radius:50%; background:currentColor;
}
.ms-chip.amber {
  color:var(--ms-amber); border-color:rgba(232,163,61,.35);
  background:var(--ms-amber-soft);
}
.ms-chip.red {
  color:var(--ms-red); border-color:rgba(255,92,92,.35);
  background:var(--ms-red-soft);
}
.ms-chip.green {
  color:var(--ms-green); border-color:rgba(70,196,111,.35);
  background:var(--ms-green-soft);
}
.ms-chip.cyan, .ms-chip.blue {
  color:var(--ms-cyan); border-color:rgba(92,200,215,.35);
  background:var(--ms-cyan-soft);
}

/* Workspace header */
.ms-ws {
  border:1px solid var(--ms-border); background:var(--ms-panel);
  margin-bottom:10px; position:relative;
}
.ms-ws::before {
  content:""; position:absolute; left:0; top:0; bottom:0; width:2px;
  background:var(--ms-accent);
}
.ms-ws-head {
  display:flex; justify-content:space-between; align-items:flex-start;
  gap:18px; padding:13px 18px 10px 20px;
}
.ms-kicker {
  display:flex; align-items:center; gap:7px; font-family:var(--ms-mono);
  font-size:9.5px; letter-spacing:.16em; text-transform:uppercase;
  color:var(--ms-accent);
}
.ms-ws-title {
  font-size:1.55rem !important; font-weight:600; color:var(--ms-text);
  margin:3px 0 4px 0; letter-spacing:-.01em;
}
.ms-ws-desc {
  font-size:.9rem; color:var(--ms-muted); max-width:920px; line-height:1.55;
}
.ms-ws-chips {
  display:flex; flex-wrap:wrap; gap:5px; justify-content:flex-end;
}
.ms-path {
  display:flex; align-items:stretch; padding:9px 18px 11px 20px;
  border-top:1px solid var(--ms-border); overflow-x:auto; background:var(--ms-bg-alt);
}
.ms-path-label {
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.14em;
  color:var(--ms-dim); text-transform:uppercase; align-self:center; margin-right:12px;
}
.ms-node {
  font-family:var(--ms-mono); font-size:10.5px; padding:4px 9px;
  border:1px solid var(--ms-border-hi); border-radius:2px;
  color:var(--ms-text-2); background:var(--ms-panel-hi); white-space:nowrap;
}
.ms-node.last {
  border-color:var(--ms-accent); color:var(--ms-accent);
  background:var(--ms-panel-hi2);
}
.ms-link {
  width:22px; align-self:center; height:1px; background:var(--ms-border-hi);
  position:relative; flex:none;
}
.ms-link::after {
  content:""; position:absolute; right:0; top:-3px;
  border-left:5px solid var(--ms-border-hi);
  border-top:3.5px solid transparent; border-bottom:3.5px solid transparent;
}
.ms-context {
  display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
  border-top:1px solid var(--ms-border); background:var(--ms-bg-alt);
}
.ms-context-cell { padding:7px 12px 8px 14px; border-right:1px solid var(--ms-border); }
.ms-context-cell:last-child { border-right:0; }
.ms-context-label {
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.12em;
  text-transform:uppercase; color:var(--ms-dim);
}
.ms-context-value {
  font-family:var(--ms-mono); font-size:11px; color:var(--ms-text-2);
  margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}

/* Sidebar as a mission rail */
[data-testid="stSidebar"] {
  background:var(--ms-rail) !important; border-right:1px solid var(--ms-border);
  width:284px !important; min-width:284px !important; max-width:284px !important;
}
[data-testid="stSidebar"] > div:first-child { width:284px !important; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding:0 10px 12px 10px !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.35rem; }
.ms-missions-head {
  display:flex; align-items:center; justify-content:space-between;
  height:40px; margin:0 -10px 8px -10px; padding:0 14px;
  border-bottom:1px solid var(--ms-border);
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.13em;
  text-transform:uppercase; color:var(--ms-muted);
}
.ms-missions-head .ms-count {
  border:1px solid var(--ms-border); border-radius:2px; padding:0 4px;
  color:var(--ms-dim); line-height:14px;
}
[data-testid="stSidebar"] [role="radiogroup"] { gap:2px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  width:100%; padding:8px 9px 8px 10px; margin:0;
  border:1px solid transparent; border-left:2px solid transparent;
  border-radius:2px; background:transparent; cursor:pointer;
  transition:background .12s ease, border-color .12s ease;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
  display:flex; align-items:center; gap:8px;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {
  display:none !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div::before {
  content:""; width:5px; height:5px; border-radius:50%; flex:none;
  background:var(--ms-dim);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {
  background:var(--ms-panel); border-color:var(--ms-border);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) {
  background:var(--ms-panel-hi); border-color:var(--ms-border-hi);
  border-left-color:var(--ms-amber);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) > div::before {
  background:var(--ms-amber); box-shadow:0 0 0 3px var(--ms-amber-soft);
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {
  font-size:12px !important; font-weight:500; color:var(--ms-text-2);
  margin:0; line-height:1.35;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p {
  color:var(--ms-text); font-weight:600;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  font-family:var(--ms-mono); font-size:9.5px; color:var(--ms-dim) !important;
  border-top:1px solid var(--ms-border); padding-top:8px; margin-top:10px;
  line-height:1.55;
}
.ms-nav-sep {
  margin:12px 0 4px 2px; font-family:var(--ms-mono); font-size:9px;
  letter-spacing:.14em; text-transform:uppercase; color:var(--ms-dim);
}

/* Team switch (Red Team / Blue Team) */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]:has(> .ms-team-head) {
  margin-bottom:0 !important;
}
.ms-team-head {
  display:flex; align-items:center; justify-content:space-between;
  margin:2px 0 6px 2px;
  font-family:var(--ms-mono); font-size:9px; letter-spacing:.13em;
  text-transform:uppercase; color:var(--ms-muted);
}
.ms-team-head .ms-team-state {
  border:1px solid var(--ms-border); border-radius:2px; padding:0 4px;
  font-size:8.5px; line-height:14px; color:var(--ms-dim);
}
[data-testid="stSidebar"] .st-key-ms_team_mode {
  width:100% !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] {
  width:100% !important; margin:0 0 6px 0;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] > label[data-testid="stWidgetLabel"] {
  display:none !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] > div[role="radiogroup"] {
  display:flex !important; width:100% !important; max-width:none !important; gap:2px;
  background:transparent !important; padding:0 !important; border:0 !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"] {
  flex:1 1 0% !important; width:auto !important; min-width:0 !important;
  overflow:hidden;
  border:1px solid var(--ms-border) !important; border-radius:2px !important;
  background:var(--ms-panel) !important; color:var(--ms-text-2) !important;
  font-family:var(--ms-mono) !important; font-size:9.5px !important;
  letter-spacing:.08em; text-transform:uppercase; font-weight:600 !important;
  padding:0 !important; min-height:30px;
  transition:background .12s ease, border-color .12s ease, color .12s ease;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"] > div {
  padding:6px 6px !important; width:100% !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"] > div > span {
  display:block; width:100%; overflow:hidden; text-overflow:ellipsis;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"]:hover {
  border-color:var(--ms-border-hi) !important; color:var(--ms-text) !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {
  background:var(--ms-panel-hi) !important; border-color:var(--ms-team) !important;
  color:var(--ms-text) !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] p {
  color:var(--ms-text) !important;
}
.ms-team-head .ms-team-state {
  border-color:var(--ms-team) !important; color:var(--ms-team) !important;
}
.st-key-ms_team_mode [data-testid="stButtonGroup"] button[role="radio"] p {
  font-family:var(--ms-mono) !important; font-size:9.5px !important;
  letter-spacing:.08em; text-transform:uppercase; font-weight:600;
  margin:0 !important; padding:0 !important; white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis;
}
.ms-nav-extra {
  display:flex; align-items:center; gap:8px; padding:8px 9px 8px 10px;
  border:1px solid transparent; border-left:2px solid transparent;
  border-radius:2px; color:var(--ms-text-2); font-size:12px; font-weight:500;
}
.ms-nav-extra:hover {
  background:var(--ms-panel); border-color:var(--ms-border);
  color:var(--ms-text); text-decoration:none;
}
.ms-nav-extra .ms-code {
  font-family:var(--ms-mono); font-size:8px; color:var(--ms-cyan);
  letter-spacing:.06em;
}
.ms-nav-extra .ms-arrow { margin-left:auto; color:var(--ms-dim); font-size:10px; }
[data-testid="stSidebar"] a.ms-nav-extra { color:var(--ms-text-2) !important; text-decoration:none !important; }
[data-testid="stSidebar"] a.ms-nav-extra:hover { color:var(--ms-text) !important; }
[data-testid="stSidebar"] h3 { margin-top:10px !important; }

/* Buttons */
[data-testid^="stBaseButton"], .stDownloadButton > button {
  border-radius:2px !important; font-family:var(--ms-mono);
  font-size:10.5px; letter-spacing:.08em; text-transform:uppercase;
  font-weight:600; min-height:34px;
}
[data-testid="stBaseButton-secondary"], .stDownloadButton > button {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border-hi) !important;
  color:var(--ms-text-2) !important;
}
[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton > button:hover {
  border-color:var(--ms-amber) !important; color:var(--ms-amber) !important;
}
[data-testid="stBaseButton-primary"] {
  background:var(--ms-amber) !important; color:#0b0f13 !important;
  border:1px solid var(--ms-amber) !important;
}
[data-testid="stBaseButton-primary"]:hover {
  filter:brightness(1.08); box-shadow:0 0 0 3px var(--ms-amber-soft);
}
[data-testid="stBaseButton-primary"] p { color:#0b0f13 !important; }

/* Inputs, selects, sliders */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  background:var(--ms-bg) !important; border-radius:2px !important;
  border-color:var(--ms-border-hi) !important;
  font-family:var(--ms-mono); font-size:11.5px;
}
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  color:var(--ms-text) !important; font-family:var(--ms-mono);
}
[data-baseweb="select"] div { color:var(--ms-text-2) !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border-hi) !important;
}
[role="option"] {
  background:var(--ms-panel) !important; color:var(--ms-text-2) !important;
  font-family:var(--ms-mono); font-size:11px;
}
[role="option"]:hover, [role="option"][aria-selected="true"] {
  background:var(--ms-panel-hi) !important; color:var(--ms-text) !important;
}
[data-testid="stNumberInput"] button {
  background:var(--ms-panel-hi) !important; color:var(--ms-text-2) !important;
  border-color:var(--ms-border) !important;
}
[data-testid="stSliderThumbValue"] {
  font-family:var(--ms-mono); color:var(--ms-amber) !important; font-size:10px;
}
[data-testid="stFileUploaderDropzone"] {
  background:var(--ms-panel) !important; border:1px dashed var(--ms-border-hi) !important;
  border-radius:2px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color:var(--ms-amber) !important; }
[data-testid="stFileUploaderDropzone"] button {
  background:var(--ms-panel-hi) !important; border:1px solid var(--ms-border-hi) !important;
  color:var(--ms-text) !important;
}
[data-testid="stFileUploaderDropzone"] small { color:var(--ms-dim) !important; }

/* Tabs */
[data-baseweb="tab-list"] {
  gap:2px; border-bottom:1px solid var(--ms-border); background:transparent;
}
[data-baseweb="tab"] {
  font-family:var(--ms-mono); font-size:10px; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ms-dim); padding:9px 13px;
  background:transparent; border:1px solid transparent; border-bottom:0;
  border-radius:2px 2px 0 0;
}
[data-baseweb="tab"]:hover { color:var(--ms-text-2); background:var(--ms-panel); }
[data-baseweb="tab"][aria-selected="true"] {
  color:var(--ms-text); background:var(--ms-panel-hi);
  border-color:var(--ms-border);
}
[data-baseweb="tab-highlight"] { background:var(--ms-amber) !important; height:2px; }
[data-baseweb="tab-border"] { display:none; }

/* Metrics and panels */
[data-testid="stMetric"] {
  background:var(--ms-panel); border:1px solid var(--ms-border); border-radius:2px;
  padding:10px 12px; border-top:2px solid var(--ms-accent);
}
[data-testid="stMetricLabel"] p {
  font-family:var(--ms-mono); font-size:9.5px !important; letter-spacing:.1em;
  text-transform:uppercase; color:var(--ms-muted) !important;
}
[data-testid="stMetricValue"] {
  font-family:var(--ms-mono); font-size:1.5rem; color:var(--ms-text);
  font-weight:600; line-height:1.2;
}
[data-testid="stMetricDelta"] {
  font-family:var(--ms-mono); font-size:10px; color:var(--ms-muted);
}
[data-testid="stMetricDelta"] svg { width:12px; height:12px; }
[data-testid="stExpander"] {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border) !important;
  border-radius:2px !important; margin-bottom:6px;
}
[data-testid="stExpander"] details { background:transparent !important; }
[data-testid="stExpander"] summary {
  font-family:var(--ms-mono); font-size:11.5px; letter-spacing:.04em;
  color:var(--ms-text-2); padding:9px 12px; background:var(--ms-panel-hi);
  border-bottom:1px solid transparent;
}
[data-testid="stExpander"] details[open] summary {
  border-bottom-color:var(--ms-border);
}
[data-testid="stExpander"] summary:hover { color:var(--ms-amber); }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { padding:8px 11px; }
[data-testid="stVerticalBlockBorderWrapper"] {
  border:1px solid var(--ms-border) !important; background:var(--ms-panel) !important;
  border-radius:2px !important; padding:10px 12px !important;
}

/* Alerts: keep the panel language, colour only the left rule */
[data-testid="stAlert"] { background:transparent !important; padding:0 !important; }
[data-testid="stAlertContainer"] {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border) !important;
  border-left:3px solid var(--ms-border-hi) !important; border-radius:2px !important;
  color:var(--ms-text) !important; padding:8px 12px !important;
}
[data-testid="stAlertContainer"] > div,
[data-testid="stAlertContainer"] [data-testid^="stAlertContent"] {
  background:transparent !important; color:var(--ms-text-2) !important;
}
[data-testid="stAlertContainer"] p { color:var(--ms-text-2) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  border-left-color:var(--ms-green) !important;
  background:linear-gradient(90deg,var(--ms-green-soft),var(--ms-panel) 38%) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  border-left-color:var(--ms-amber) !important;
  background:linear-gradient(90deg,var(--ms-amber-soft),var(--ms-panel) 38%) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  border-left-color:var(--ms-red) !important;
  background:linear-gradient(90deg,var(--ms-red-soft),var(--ms-panel) 38%) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  border-left-color:var(--ms-cyan) !important;
  background:linear-gradient(90deg,var(--ms-cyan-soft),var(--ms-panel) 38%) !important;
}
[data-testid="stAlertContainer"] svg { color:var(--ms-muted); }

/* Dataframes (native fallback) */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border:1px solid var(--ms-border); border-radius:2px; background:var(--ms-panel);
}
[data-testid="stTable"] th {
  background:var(--ms-panel-hi); font-family:var(--ms-mono); font-size:9.5px;
  letter-spacing:.08em; text-transform:uppercase; color:var(--ms-muted);
}
[data-testid="stTable"] td {
  font-family:var(--ms-mono); font-size:12px; border-color:var(--ms-border);
  color:var(--ms-text-2);
}

/* Custom tables */
.ms-table-wrap {
  border:1px solid var(--ms-border); background:var(--ms-panel);
  margin:6px 0 12px 0; border-radius:2px; overflow:hidden;
}
.ms-table-head {
  display:flex; align-items:center; justify-content:space-between; gap:12px;
  padding:8px 12px; border-bottom:1px solid var(--ms-border);
  background:var(--ms-panel-hi); font-family:var(--ms-mono); font-size:9.5px;
  letter-spacing:.1em; text-transform:uppercase; color:var(--ms-muted);
}
.ms-table-count {
  border:1px solid var(--ms-border); border-radius:2px; padding:0 5px;
  line-height:16px; color:var(--ms-dim); font-size:9px; white-space:nowrap;
}
.ms-table-scroll { overflow:auto; max-height:420px; }
table.ms-table {
  width:100%; border-collapse:collapse; font-size:12px; line-height:1.45;
  font-variant-numeric:tabular-nums;
}
.ms-table thead th {
  position:sticky; top:0; z-index:1; background:var(--ms-panel-hi);
  color:var(--ms-muted); font-family:var(--ms-mono); font-size:9.5px;
  letter-spacing:.09em; text-transform:uppercase; font-weight:500;
  text-align:left; padding:7px 11px; border-bottom:1px solid var(--ms-border);
  white-space:nowrap;
}
.ms-table tbody td {
  padding:7px 11px; border-bottom:1px solid rgba(34,46,55,.65);
  color:var(--ms-text-2); vertical-align:top;
}
.ms-table tbody tr:last-child td { border-bottom:0; }
.ms-table tbody tr:hover { background:var(--ms-panel-hi); }
.ms-table td.num, .ms-table th.num { text-align:right; }
.ms-table td.num {
  font-family:var(--ms-mono); color:var(--ms-text); font-size:11.5px;
  white-space:nowrap;
}
.ms-table .ms-dim { color:var(--ms-dim); }
.ms-table-caption {
  padding:7px 12px; border-top:1px solid var(--ms-border);
  font-family:var(--ms-mono); font-size:9.5px; color:var(--ms-dim);
}
.ms-empty {
  border:1px dashed var(--ms-border-hi); background:var(--ms-panel);
  padding:12px; font-family:var(--ms-mono); font-size:11px; color:var(--ms-dim);
}
.ms-status {
  display:inline-flex; align-items:center; gap:4px; font-family:var(--ms-mono);
  font-size:9px; letter-spacing:.05em; text-transform:uppercase;
  padding:2px 6px; border:1px solid var(--ms-border); border-radius:2px;
  color:var(--ms-muted); background:var(--ms-panel-hi); white-space:nowrap;
}
.ms-status.ok {
  color:var(--ms-green); border-color:rgba(70,196,111,.35);
  background:var(--ms-green-soft);
}
.ms-status.warn {
  color:var(--ms-amber); border-color:rgba(232,163,61,.35);
  background:var(--ms-amber-soft);
}
.ms-status.bad {
  color:var(--ms-red); border-color:rgba(255,92,92,.35);
  background:var(--ms-red-soft);
}
.ms-status.info {
  color:var(--ms-cyan); border-color:rgba(92,200,215,.35);
  background:var(--ms-cyan-soft);
}

/* JSON, images, charts */
[data-testid="stJson"] {
  background:var(--ms-panel); border:1px solid var(--ms-border);
  font-family:var(--ms-mono); border-radius:2px;
}
[data-testid="stImage"] {
  position:relative; background:var(--ms-panel); border:1px solid var(--ms-border);
  padding:6px;
}
[data-testid="stImage"]::before, [data-testid="stImage"]::after {
  content:""; position:absolute; width:11px; height:11px;
  border:1.5px solid var(--ms-accent); pointer-events:none; z-index:2;
}
[data-testid="stImage"]::before {
  top:-1px; left:-1px; border-right:0; border-bottom:0;
}
[data-testid="stImage"]::after {
  bottom:-1px; right:-1px; border-left:0; border-top:0;
}
[data-testid="stImage"] img { border-radius:0 !important; }
[data-testid="stImageCaption"] {
  font-family:var(--ms-mono); font-size:8.5px; color:var(--ms-muted);
  text-transform:uppercase; letter-spacing:.06em; margin-top:5px;
}
[data-testid="stPlotlyChart"], [data-testid="stArrowVegaLiteChart"] {
  background:var(--ms-panel); border:1px solid var(--ms-border);
  padding:6px; border-radius:2px;
}
[data-testid="stPlotlyChart"] .modebar { display:none !important; }
[data-testid="stProgress"] > div > div > div { background:var(--ms-amber) !important; }
[data-testid="stSpinner"] svg { color:var(--ms-amber) !important; }

/* Dossier / component helpers */
.ms-dossier {
  border:1px solid var(--ms-border); background:var(--ms-panel); margin-bottom:12px;
}
.ms-dossier-h {
  font-family:var(--ms-mono); font-size:10px; letter-spacing:.12em;
  text-transform:uppercase; color:var(--ms-muted); padding:9px 12px;
  border-bottom:1px solid var(--ms-border); display:flex;
  justify-content:space-between; gap:8px;
}
.ms-row {
  display:flex; justify-content:space-between; gap:14px; padding:7px 12px;
  font-size:12px; border-bottom:1px solid rgba(255,255,255,.03);
}
.ms-row:last-child { border-bottom:0; }
.ms-row .k { color:var(--ms-muted); }
.ms-row .v {
  color:var(--ms-text); font-family:var(--ms-mono); font-size:11px;
  text-align:right; word-break:break-word;
}
.ms-card, .ms-hero-validated, .ms-hero-warning {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border) !important;
  border-radius:2px !important; padding:10px 12px; box-shadow:none !important;
  margin-bottom:10px;
}
.ms-hero-validated { border-left:3px solid var(--ms-green) !important; }
.ms-hero-warning { border-left:3px solid var(--ms-amber) !important; }
.ms-metric-box {
  background:var(--ms-panel) !important; border:1px solid var(--ms-border) !important;
  border-radius:2px !important; padding:8px 10px;
}
.ms-metric-label {
  font-family:var(--ms-mono); font-size:8px; letter-spacing:.11em;
  text-transform:uppercase; color:var(--ms-muted);
}
.ms-metric-val {
  font-family:var(--ms-mono); font-size:1.25rem; font-weight:600;
  color:var(--ms-text);
}
.ms-metric-sub { font-size:8.5px; color:var(--ms-dim); }

/* Scrollbars */
* { scrollbar-width:thin; scrollbar-color:var(--ms-border-hi) transparent; }
*::-webkit-scrollbar { width:8px; height:8px; }
*::-webkit-scrollbar-thumb {
  background:var(--ms-border-hi); border-radius:2px;
}
*::-webkit-scrollbar-track { background:transparent; }

@media (max-width: 1200px) {
  .ms-context { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .ms-context-cell:nth-child(2) { border-right:0; }
  .ms-context-cell:nth-child(-n+2) { border-bottom:1px solid var(--ms-border); }
}
@media (max-width: 900px) {
  .block-container { padding:8px 10px 24px 10px !important; }
  .ms-topbar { flex-wrap:wrap; padding:8px 10px; gap:8px; }
  .ms-mission-select { display:none; }
  .ms-ws-head { flex-direction:column; gap:8px; }
  .ms-ws-chips { justify-content:flex-start; }
  .ms-context { grid-template-columns:1fr; }
  .ms-context-cell { border-right:0; border-bottom:1px solid var(--ms-border); }
  .ms-context-cell:last-child { border-bottom:0; }
}
"""


def _stylesheet() -> str:
    css = _CSS
    for key in sorted(P, key=len, reverse=True):
        css = css.replace(f"__{key}__", str(P[key]))
    return css


def apply_theme(feature: Optional[str] = None, team: Optional[str] = None) -> None:
    """Inject the global stylesheet and register chart themes.

    ``feature`` selects the accent colour used by the sidebar, header, metric
    top rules and image corner brackets.  ``team`` selects the Red Team / Blue
    Team accent used by the team switch in the mission rail.
    """
    accent = str(FEATURES.get(feature or "", {}).get("accent", P["amber"]))
    team_accent = P["red"] if str(team or "").startswith("Red") else P["green"]
    st.markdown(
        f"<style>{_FONTS}{_stylesheet()}:root{{--ms-accent:{accent};"
        f"--ms-team:{team_accent};--ms-team-soft:{team_accent}22;}}</style>",
        unsafe_allow_html=True,
    )
    _register_chart_themes()


def _register_chart_themes() -> None:
    import plotly.graph_objects as go
    import plotly.io as pio

    axis = dict(
        gridcolor=GRID, linecolor=P["border"], zerolinecolor=P["border"],
        tickfont=dict(family=MONO_STACK, size=9, color=P["muted"]),
        title_font=dict(family=MONO_STACK, size=9, color=P["muted"]),
    )
    pio.templates["modelshield"] = go.layout.Template(
        layout=dict(
            paper_bgcolor=P["panel"], plot_bgcolor=P["panel"],
            colorway=COLORWAY,
        font=dict(family=SANS_STACK, color=P["text_2"], size=12),
            title=dict(
                font=dict(family=MONO_STACK, size=10, color=P["muted"]),
                x=0, xanchor="left",
            ),
            xaxis=axis, yaxis=axis,
            legend=dict(
            font=dict(family=MONO_STACK, size=10, color=P["muted"]),
                bgcolor="rgba(0,0,0,0)",
            ),
            hoverlabel=dict(
                bgcolor=P["panel_hi"], bordercolor=P["border_hi"],
                font=dict(family=MONO_STACK, color=P["text"]),
            ),
            margin=dict(l=44, r=18, t=36, b=38),
        )
    )
    pio.templates.default = "modelshield"

    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": P["panel"],
        "axes.facecolor": P["panel"],
        "savefig.facecolor": P["panel"],
        "axes.edgecolor": P["border_hi"],
        "axes.labelcolor": P["muted"],
        "axes.titlecolor": P["text"],
        "text.color": P["text_2"],
        "xtick.color": P["muted"],
        "ytick.color": P["muted"],
        "grid.color": GRID,
        "axes.prop_cycle": mpl.cycler(color=COLORWAY),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "Segoe UI", "system-ui", "sans-serif"],
        "font.monospace": ["IBM Plex Mono", "Consolas", "monospace"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

    _register_altair_theme()


def _altair_theme_config() -> Dict[str, Any]:
    return {
        "background": P["panel"],
        "view": {"stroke": None, "fill": P["panel"]},
        "axis": {
            "grid": True,
            "gridColor": GRID,
            "domainColor": P["border"],
            "tickColor": P["border"],
            "labelColor": P["muted"],
            "titleColor": P["muted"],
            "labelFont": "IBM Plex Mono",
            "titleFont": "IBM Plex Mono",
            "labelFontSize": 9,
            "titleFontSize": 9,
            "titleFontWeight": 500,
        },
        "legend": {
            "labelColor": P["muted"],
            "titleColor": P["muted"],
            "labelFont": "IBM Plex Mono",
            "titleFont": "IBM Plex Mono",
            "labelFontSize": 9,
            "titleFontSize": 9,
            "orient": "top-left",
        },
        "title": {
            "color": P["muted"],
            "font": "IBM Plex Mono",
            "fontSize": 10,
            "fontWeight": 500,
            "anchor": "start",
        },
        "range": {"category": COLORWAY},
        "bar": {
            "cornerRadiusTopLeft": 2,
            "cornerRadiusTopRight": 2,
            "fill": P["amber"],
        },
        "line": {"strokeWidth": 1.6},
        "point": {"size": 40, "filled": True},
    }


def _register_altair_theme() -> None:
    import altair as alt

    if hasattr(alt, "theme"):
        @alt.theme.register("modelshield", enable=True)
        def _modelshield_altair_theme():
            return _altair_theme_config()
    else:
        alt.themes.register("modelshield", _altair_theme_config)
        alt.themes.enable("modelshield")


def chip(text: str, tone: str = "", dot: bool = False) -> str:
    cls = " ".join(c for c in ("ms-chip", tone, "dot" if dot else "") if c)
    return f"<span class='{cls}'>{html.escape(str(text))}</span>"


def status_chip(text: str, tone: str = "") -> str:
    tone = (tone or "").lower()
    tone = {"good": "ok", "success": "ok", "error": "bad", "fail": "bad"}.get(tone, tone)
    cls = " ".join(c for c in ("ms-status", tone) if c)
    return f"<span class='{cls}'>{html.escape(str(text))}</span>"


def topbar(workspace: str, family: str = "RAM++", team: str = "") -> None:
    now = datetime.now(timezone.utc).strftime("%H:%M:%S")
    code = html.escape(str(FEATURES.get(workspace, {}).get("code", "OPS")))
    team_html = (
        f"<span class='ms-team-badge'>{html.escape(str(team))}</span>"
        if team else ""
    )
    st.markdown(
        "<div class='ms-topbar'>"
        "<div class='ms-brand'><span class='ms-logo'>M</span>"
        "<span class='ms-brand-word'>MODELSHIELD</span>"
        "<span class='ms-brand-slash'>/</span>"
        "<span class='ms-brand-sub'>OPS</span></div>"
        f"<div class='ms-mission-select'>{team_html}"
        "<span>Family</span><span class='sep'>/</span>"
        f"<b>{html.escape(family)}</b><span class='sep'>/</span>"
        f"<span class='id'>{code}</span></div>"
        f"<div class='ms-top-right'>{chip('local runtime', 'green', True)}"
        f"{chip(now + ' UTC')}<span class='ms-avatar'>OP</span></div></div>",
        unsafe_allow_html=True,
    )


def sidebar_header(count: Optional[int] = None) -> None:
    """Render the mission-rail header above the workspace radio."""
    count_html = f"<span class='ms-count'>{count}</span>" if count is not None else ""
    st.sidebar.markdown(
        f"<div class='ms-missions-head'><span>Missions</span>{count_html}</div>",
        unsafe_allow_html=True,
    )


def team_switcher(options: Sequence[str], default: str = "Red Team",
                  key: str = "ms_team_mode",
                  on_change: Optional[Any] = None) -> str:
    """Render the Red Team / Blue Team switch in the mission rail."""
    options = list(options)
    current = st.session_state.get(key, default)
    if current not in options:
        current = default
    st.sidebar.markdown(
        "<div class='ms-team-head'><span>Team</span>"
        f"<span class='ms-team-state'>{html.escape(str(current))}</span></div>",
        unsafe_allow_html=True,
    )
    chosen = st.sidebar.segmented_control(
        "Team",
        options,
        default=default,
        key=key,
        label_visibility="collapsed",
        on_change=on_change,
    )
    return chosen if chosen in options else default


def sidebar_extra_link(href: str, code: str, label: str) -> None:
    st.sidebar.markdown(
        "<div class='ms-nav-sep'>Modules</div>"
        f"<a class='ms-nav-extra' href='{html.escape(href)}' target='_self'>"
        f"<span class='ms-code'>{html.escape(code)}</span>"
        f"<span>{html.escape(label)}</span><span class='ms-arrow'>↗</span></a>",
        unsafe_allow_html=True,
    )


def _context_html(items: Sequence[Tuple[str, str]]) -> str:
    cells = "".join(
        "<div class='ms-context-cell'>"
        f"<div class='ms-context-label'>{html.escape(str(k))}</div>"
        f"<div class='ms-context-value'>{html.escape(str(v))}</div></div>"
        for k, v in items[:4]
    )
    return f"<div class='ms-context'>{cells}</div>" if cells else ""


def workspace_header(feature: str, title: Optional[str] = None, description: str = "",
                     extra_chips: Sequence[str] = ()) -> None:
    """Feature-aware page header: accent, kicker, pipeline path, context strip."""
    meta = FEATURES.get(feature, {})
    accent = str(meta.get("accent", P["amber"]))
    steps: List[str] = list(meta.get("path", []))  # type: ignore[arg-type]
    chips = list(meta.get("chips", [])) + list(extra_chips)  # type: ignore[arg-type]
    context = meta.get("context", [])  # type: ignore[assignment]

    nodes = ""
    for i, step in enumerate(steps):
        last = " last" if i == len(steps) - 1 else ""
        nodes += f"<div class='ms-node{last}'>{html.escape(str(step))}</div>"
        if i < len(steps) - 1:
            nodes += "<div class='ms-link'></div>"
    path_html = (f"<div class='ms-path'><span class='ms-path-label'>Path</span>{nodes}</div>"
                 if steps else "")
    chip_html = "".join(chip(str(c)) for c in chips)
    context_html = _context_html(context)  # type: ignore[arg-type]
    st.markdown(
        f"<div class='ms-ws' style='--ms-accent:{accent}'>"
        "<div class='ms-ws-head'><div>"
        f"<div class='ms-kicker'>{html.escape(str(meta.get('icon', '')))} "
        f"{html.escape(str(meta.get('kicker', 'Workspace')))}</div>"
        f"<h1 class='ms-ws-title'>{html.escape(title or feature)}</h1>"
        f"<div class='ms-ws-desc'>{html.escape(description)}</div></div>"
        f"<div class='ms-ws-chips'>{chip_html}</div></div>{path_html}{context_html}</div>",
        unsafe_allow_html=True,
    )


def dossier_rows(title: str, rows: Iterable[Tuple[str, str]], badge: str = "") -> str:
    """Return a target-dossier style key/value panel as HTML."""
    body = "".join(
        f"<div class='ms-row'><span class='k'>{html.escape(str(k))}</span>"
        f"<span class='v'>{html.escape(str(v))}</span></div>" for k, v in rows
    )
    badge_html = chip(badge) if badge else ""
    return (f"<div class='ms-dossier'><div class='ms-dossier-h'><span>{html.escape(title)}</span>"
            f"{badge_html}</div>{body}</div>")


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
def style_figure(fig, height: Optional[int] = None, legend_top: bool = True):
    """Apply the Mission Control chart language to an existing Plotly figure."""
    fig.update_layout(
        template="modelshield",
        paper_bgcolor=P["panel"],
        plot_bgcolor=P["panel"],
        font=dict(family=SANS_STACK, color=P["text_2"], size=11),
        colorway=COLORWAY,
        margin=dict(l=44, r=18, t=54, b=38),
        hoverlabel=dict(
            bgcolor=P["panel_hi"], bordercolor=P["border_hi"],
            font=dict(family=MONO_STACK, color=P["text"]),
        ),
    )
    if height:
        fig.update_layout(height=height)
    if legend_top:
        fig.update_layout(legend=dict(
            orientation="h", yanchor="bottom", y=1.0, x=0, xanchor="left",
            font=dict(family=MONO_STACK, size=9, color=P["muted"]),
            bgcolor="rgba(0,0,0,0)",
        ))
    fig.update_xaxes(
        gridcolor=GRID, linecolor=P["border"], zerolinecolor=P["border"],
        tickfont=dict(family=MONO_STACK, size=10, color=P["muted"]),
        title_font=dict(family=MONO_STACK, size=10, color=P["muted"]),
    )
    fig.update_yaxes(
        gridcolor=GRID, linecolor=P["border"], zerolinecolor=P["border"],
        tickfont=dict(family=MONO_STACK, size=10, color=P["muted"]),
        title_font=dict(family=MONO_STACK, size=10, color=P["muted"]),
    )
    if getattr(fig.layout, "title", None) and fig.layout.title.text:
        fig.update_layout(title=dict(
            font=dict(family=MONO_STACK, size=11, color=P["muted"]),
            x=0, xanchor="left", y=0.98, yanchor="top",
        ))
    return fig


def render_plotly(fig, use_container_width: bool = True, height: Optional[int] = None) -> None:
    st.plotly_chart(
        style_figure(fig, height=height),
        use_container_width=use_container_width,
        config={"displayModeBar": False, "responsive": True},
    )


def _numeric_columns(df) -> List[Any]:
    import pandas as pd
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _format_number(value: Any) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return html.escape(str(value))
    if math.isnan(value) or math.isinf(value):
        return "<span class='ms-dim'>—</span>"
    if value == 0:
        return "0"
    abs_value = abs(value)
    return f"{value:,.6g}" if abs_value >= 0.0001 else f"{value:.6g}"


def bar_chart(df, title: Optional[str] = None, horizontal: bool = False,
              colors: Optional[Sequence[str]] = None, stacked: bool = False,
              height: int = 280) -> None:
    """Render a themed bar chart from a DataFrame (index = categories)."""
    import pandas as pd
    import plotly.graph_objects as go

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    numeric = _numeric_columns(df)
    if not numeric or len(df) == 0:
        st.markdown("<div class='ms-empty'>No chart data available.</div>",
                    unsafe_allow_html=True)
        return
    labels = [str(i) for i in df.index]
    palette = list(colors or COLORWAY)
    fig = go.Figure()
    if horizontal:
        for j, col in enumerate(numeric):
            values = pd.to_numeric(df[col], errors="coerce").tolist()
            color = palette[j % len(palette)]
            fig.add_trace(go.Bar(
                y=labels, x=values, orientation="h", name=str(col),
                marker=dict(color=color, line=dict(width=0)),
                hovertemplate="%{y}<br>%{x:.2f}<extra></extra>",
            ))
        fig.update_layout(barmode="group" if not stacked else "stack")
        fig.update_layout(xaxis=dict(title=None), yaxis=dict(title=None))
        fig.update_layout(margin=dict(l=90, r=24, t=38, b=30))
    else:
        for j, col in enumerate(numeric):
            values = pd.to_numeric(df[col], errors="coerce").tolist()
            color = palette[j % len(palette)]
            fig.add_trace(go.Bar(
                x=labels, y=values, name=str(col),
                marker=dict(color=color, line=dict(width=0)),
                hovertemplate="%{x}<br>%{y:.2f}<extra></extra>",
            ))
        fig.update_layout(barmode="stack" if stacked else "group")
        fig.update_layout(xaxis=dict(title=None), yaxis=dict(title=None))
    if title:
        fig.update_layout(title=dict(text=title))
    fig.update_layout(showlegend=len(numeric) > 1)
    if horizontal:
        height = max(height, min(2400, 100 + 28 * len(labels)))
    render_plotly(fig, height=height)


def line_chart(df, title: Optional[str] = None, colors: Optional[Sequence[str]] = None,
               height: int = 240, markers: bool = True) -> None:
    """Render a themed line chart from a DataFrame (index = x labels)."""
    import pandas as pd
    import plotly.graph_objects as go

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    numeric = _numeric_columns(df)
    if not numeric or len(df) == 0:
        st.markdown("<div class='ms-empty'>No chart data available.</div>",
                    unsafe_allow_html=True)
        return
    labels = df.index.tolist()
    palette = list(colors or COLORWAY)
    fig = go.Figure()
    for j, col in enumerate(numeric):
        values = pd.to_numeric(df[col], errors="coerce").tolist()
        color = palette[j % len(palette)]
        fig.add_trace(go.Scatter(
            x=labels, y=values, name=str(col),
            mode="lines+markers" if markers else "lines",
            line=dict(color=color, width=1.7),
            marker=dict(size=5, color=color, line=dict(width=1, color=P["panel"])),
            hovertemplate="%{x}<br>%{y:.4f}<extra></extra>",
        ))
    if title:
        fig.update_layout(title=dict(text=title))
    fig.update_layout(showlegend=len(numeric) > 1, hovermode="x unified")
    render_plotly(fig, height=height)


def render_bar_chart(*args, **kwargs) -> None:
    """Compatibility alias for the themed bar chart renderer."""
    bar_chart(*args, **kwargs)


def render_line_chart(*args, **kwargs) -> None:
    """Compatibility alias for the themed line chart renderer."""
    line_chart(*args, **kwargs)


# ---------------------------------------------------------------------------
# Table helper
# ---------------------------------------------------------------------------
_STATUS_TONES = {
    "PASS": "ok", "OK": "ok", "TRUE": "ok", "YES": "ok", "CLEAN": "ok",
    "RETAIN": "ok", "SUCCESS": "ok", "VALID": "ok", "PRESENT": "ok",
    "ADMIT": "ok", "ACTIVE": "ok", "APPROVED": "ok",
    "WARN": "warn", "WARNING": "warn", "SUSPICIOUS": "warn", "PENDING": "warn",
    "INCONCLUSIVE": "warn", "SKIPPED": "warn", "PARTIAL": "warn",
    "NOT_RUN": "warn", "EXPIRED": "warn", "REGISTERED": "info",
    "FAIL": "bad", "FAILED": "bad", "FALSE": "bad", "NO": "bad",
    "LOST": "bad", "ERROR": "bad", "CRITICAL": "bad",
    "DENY": "bad", "QUARANTINE": "bad", "QUARANTINED": "bad",
    "REVOKED": "bad", "REJECTED": "bad", "HIGH": "bad",
    "INJECT": "info", "INFO": "info", "RUNNING": "info", "NEW": "info",
}


def _cell_html(value: Any, is_numeric: bool, force_status: bool = False) -> str:
    import pandas as pd

    if value is None:
        return "<span class='ms-dim'>—</span>"
    try:
        if pd.isna(value):
            return "<span class='ms-dim'>—</span>"
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        return status_chip("TRUE" if value else "FALSE", "ok" if value else "bad")
    if is_numeric:
        return _format_number(value)
    text = str(value)
    if force_status:
        key = text.strip().upper()
        tone = _STATUS_TONES.get(key, "")
        if not tone:
            for token, candidate in sorted(_STATUS_TONES.items(), key=lambda item: len(item[0]), reverse=True):
                if token in key:
                    tone = candidate
                    break
        if tone:
            return status_chip(text, tone)
    return html.escape(text)


def render_table(data, title: Optional[str] = None, caption: Optional[str] = None,
                 max_rows: int = 200, status_columns: Optional[Sequence[str]] = None,
                 numeric_columns: Optional[Sequence[str]] = None) -> None:
    """Render all rows in a scrollable Mission Control table.

    ``max_rows`` is accepted for compatibility with existing callers; rows are
    not truncated because evaluation results need to remain inspectable.
    """
    import pandas as pd

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    if len(data) == 0:
        st.markdown("<div class='ms-empty'>No records available.</div>",
                    unsafe_allow_html=True)
        return

    total = len(data)
    show = data
    columns = list(show.columns)
    status_set = {str(c).lower() for c in (status_columns or [])}
    numeric_set = {str(c).lower() for c in (numeric_columns or [])}
    numeric_flags: List[bool] = []
    for i, col in enumerate(columns):
        series = show.iloc[:, i]
        is_num = bool(pd.api.types.is_numeric_dtype(series))
        if str(col).lower() in numeric_set:
            is_num = True
        numeric_flags.append(is_num)

    header = "".join(
        f"<th class='{'num' if numeric_flags[i] else ''}'>{html.escape(str(col))}</th>"
        for i, col in enumerate(columns)
    )
    body_rows = []
    for _, row in show.iterrows():
        cells = []
        for i, col in enumerate(columns):
            col_name = str(col)
            force_status = (
                col_name.lower() in status_set
                or any(k in col_name.lower() for k in ("status", "result", "verdict", "state"))
            )
            cell = _cell_html(row.iloc[i], numeric_flags[i], force_status)
            cells.append(f"<td class='{'num' if numeric_flags[i] else ''}'>{cell}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    head_html = ""
    if title:
        head_html = (f"<div class='ms-table-head'><span>{html.escape(title)}</span>"
                     f"<span class='ms-table-count'>{total} rows</span></div>")
    caption_parts = []
    if caption:
        caption_parts.append(html.escape(caption))
    caption_html = (f"<div class='ms-table-caption'>{' · '.join(caption_parts)}</div>"
                    if caption_parts else "")
    st.markdown(
        f"<div class='ms-table-wrap'>{head_html}"
        f"<div class='ms-table-scroll'><table class='ms-table'><thead><tr>{header}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div>{caption_html}</div>",
        unsafe_allow_html=True,
    )
