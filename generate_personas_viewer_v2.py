#!/usr/bin/env python3
"""Generate a "Meet the Personas" HTML viewer from a dataset JSON file.

A warm, humane redesign of the persona gallery. Handles both the classic
"generated" personas (a hidden core issue beneath a presenting issue) and the
richer "hand_authored" scenarios (task-typed interactional challenges with
staged reveals and backfires).

Usage:
    python generate_personas_viewer_v2.py src/eqbench/datasets/test.json -o personas_viewer.html
"""

import argparse
import hashlib
import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def safe_escape(value: Any) -> str:
    """Escape a value for HTML, tolerating None and non-strings."""
    if value is None:
        return ""
    return html.escape(str(value))


def titleize(value: str) -> str:
    """Turn snake_case / slug into Title Case words."""
    if not value:
        return ""
    return value.replace("_", " ").strip().title()


def seeded_ints(seed_str: str) -> "list[int]":
    """Deterministic stream of small ints from a string (for stable variety)."""
    h = hashlib.sha256(seed_str.encode("utf-8")).hexdigest()
    return [int(h[i:i + 2], 16) for i in range(0, len(h), 2)]


# ---------------------------------------------------------------------------
# Emotion model
# ---------------------------------------------------------------------------
# The initial_state carries ~21 affect dimensions on a 0-10 scale. We group
# them into four clusters so the UI can colour and summarise feeling.

EMOTION_CLUSTERS = {
    "connection": [
        "trusting", "respect", "safe", "understood",
        "engaged", "curious", "motivated", "vulnerable",
    ],
    "distress": [
        "anxious", "overwhelmed", "distressed", "sad", "ashamed", "insecure",
    ],
    "guarded": [
        "defensive", "resistant", "oppositional", "paranoid",
    ],
    "anger": [
        "angry", "irritated", "frustrated",
    ],
}

CLUSTER_OF = {emo: cluster for cluster, emos in EMOTION_CLUSTERS.items() for emo in emos}

CLUSTER_COLORS = {
    "connection": "#6fa389",  # sage
    "distress":   "#6f93b8",  # muted blue
    "guarded":    "#9085b5",  # dusty lavender
    "anger":      "#cc8473",  # muted clay
}

CLUSTER_LABELS = {
    "connection": "Openness & connection",
    "distress":   "Distress",
    "guarded":    "Guardedness",
    "anger":      "Anger",
}


def emotion_color(name: str) -> str:
    return CLUSTER_COLORS.get(CLUSTER_OF.get(name, ""), "#9a948c")


def dominant_emotion(doc: dict) -> "tuple[str, float, str]":
    """Return (emotion_name, value, cluster) for the strongest *non-neutral*
    feeling. Connection emotions only win if nothing distressing is elevated,
    so the card chip surfaces what the persona is struggling with."""
    state = doc.get("initial_state", {})
    charged = {
        k: v for k, v in state.items()
        if k != "progress_on_core_issue" and CLUSTER_OF.get(k) in ("distress", "guarded", "anger")
    }
    pool = charged if charged and max(charged.values()) >= 5.0 else {
        k: v for k, v in state.items() if k != "progress_on_core_issue"
    }
    if not pool:
        return ("settled", 0.0, "connection")
    name = max(pool, key=lambda k: pool[k])
    return (name, pool[name], CLUSTER_OF.get(name, "connection"))


# ---------------------------------------------------------------------------
# Avatar — polished flat faces
# ---------------------------------------------------------------------------

SKIN_TONES = [
    "#f7d9c4", "#f0c8a8", "#e3b48c", "#cf9d75",
    "#b9825c", "#9c6a44", "#7d5232", "#5e3d24",
]
HAIR_COLORS = [
    "#2b2320", "#3f2d22", "#5a3d27", "#7a4f30",
    "#a9713f", "#caa15e", "#d9c39a", "#9aa0a6", "#7a3b2e",
]
# Soft, seeded background tints (muted pastels).
AVATAR_BGS = [
    "#e8efe7", "#eaf0f4", "#f1ebf3", "#f6ece6",
    "#eef1e9", "#e9eef2", "#f3edf0", "#f0eee8",
]


def _infer_demographics_for_face(doc: dict) -> "tuple[str, str]":
    """Best-effort (gender, age_group) for choosing hair/face variety.
    Works for generated docs (explicit modifiers) and hand-authored docs
    (free-text demographics)."""
    gender, age_group = "neutral", "adult"

    for mod in doc.get("modifiers", []):
        cat = mod.get("category", "")
        label = (mod.get("label") or "").lower()
        if cat == "gender":
            if "female" in label or "woman" in label:
                gender = "female"
            elif "male" in label or "man" in label:
                gender = "male"
            elif "non" in label and "binary" in label:
                gender = "nonbinary"
        elif cat == "age":
            if "18-29" in label or "13-17" in label or "teen" in label:
                age_group = "young"
            elif "60" in label or "45-59" in label or "45" in label:
                age_group = "older"

    # Hand-authored: scan free-text demographics for cues.
    blob = " ".join(filter(None, [
        doc.get("hand_authored", {}).get("public_setup", {}).get("demographics", ""),
        " ".join(m.get("content", "") for m in doc.get("modifiers", [])
                 if m.get("label") == "Demographics"),
    ])).lower()
    if gender == "neutral" and blob:
        if re.search(r"\b(she|her|woman|female|mother|mom|daughter|wife|girl|sister)\b", blob):
            gender = "female"
        elif re.search(r"\b(he|him|man|male|father|dad|son|husband|boy|brother)\b", blob):
            gender = "male"
    if blob:
        nums = [int(n) for n in re.findall(r"\b([1-9][0-9])\b", blob)]
        if nums:
            a = nums[0]
            age_group = "young" if a < 30 else "older" if a >= 45 else "adult"
        elif "teen" in blob:
            age_group = "young"
        elif "elderly" in blob or "retired" in blob:
            age_group = "older"
    return gender, age_group


def generate_avatar(doc: dict, size: int = 96) -> str:
    """Deterministic, polished flat-illustration face.

    Built on a 100x100 design space (scaled by `size`). Hair is a silhouette
    behind the face, so the face outline forms a clean hairline; expression
    (brows, eyes, mouth) is driven by the persona's emotional state.
    """
    seed = doc.get("id", "default")
    r = seeded_ints(seed)

    gender, age_group = _infer_demographics_for_face(doc)

    skin = SKIN_TONES[r[0] % len(SKIN_TONES)]
    bg = AVATAR_BGS[r[1] % len(AVATAR_BGS)]
    hair = HAIR_COLORS[r[2] % len(HAIR_COLORS)]
    # Older personas skew greyer.
    if age_group == "older" and r[8] % 2 == 0:
        hair = HAIR_COLORS[6 + (r[2] % 2)]  # light grey / silver-ish

    # Hair style pools by gender/age.
    if gender == "female":
        styles = ["long", "long", "bun", "wavy", "bob", "wavy"]
    elif gender == "male":
        styles = ["short", "short", "buzz", "short", "curly", "side"]
        if age_group == "older":
            styles += ["bald", "buzz"]
    elif gender == "nonbinary":
        styles = ["short", "bob", "wavy", "curly", "bun", "side"]
    else:
        styles = ["short", "bob", "wavy", "long", "curly", "side"]
    style = styles[r[3] % len(styles)]

    line = "#8a6f5c"  # warm soft outline for features

    # ---- hair silhouette (behind face) -------------------------------------
    back_hair = ""
    front_hair = ""
    if style == "long":
        back_hair = f'<path d="M22,46 C18,70 22,90 30,94 L70,94 C78,90 82,70 78,46 C78,26 66,14 50,14 C34,14 22,26 22,46 Z" fill="{hair}"/>'
    elif style == "bob":
        back_hair = f'<path d="M22,46 C20,64 24,72 30,76 L70,76 C76,72 80,64 78,46 C78,26 66,14 50,14 C34,14 22,26 22,46 Z" fill="{hair}"/>'
    elif style == "wavy":
        back_hair = f'<path d="M21,48 C18,66 22,74 27,82 C29,74 30,72 33,72 C30,60 30,40 50,40 C70,40 70,60 67,72 C70,72 71,74 73,82 C78,74 82,66 79,48 C79,26 66,13 50,13 C34,13 21,26 21,48 Z" fill="{hair}"/>'

    # Crown / scalp cap shared by most styles.
    if style not in ("bald",):
        cap_top = 13 if style in ("curly", "bun") else 14
        crown = f'<path d="M24,52 C22,30 36,{cap_top} 50,{cap_top} C64,{cap_top} 78,30 76,52 C76,40 68,30 50,30 C32,30 24,40 24,52 Z" fill="{hair}"/>'
        front_hair = crown
    if style == "buzz":
        front_hair = f'<path d="M25,50 C24,32 36,18 50,18 C64,18 76,32 75,50 C75,42 67,34 50,34 C33,34 25,42 25,50 Z" fill="{hair}" opacity="0.92"/>'
    if style == "curly":
        # bumpy crown via overlapping circles
        bumps = "".join(
            f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{hair}"/>'
            for x, y, rad in [
                (32, 26, 9), (43, 20, 9), (55, 19, 9), (67, 24, 9),
                (74, 36, 8), (26, 38, 8), (50, 18, 9),
            ]
        )
        front_hair = bumps
    if style == "bun":
        front_hair = (front_hair or "") + f'<circle cx="50" cy="11" r="8" fill="{hair}"/>'
    if style == "side":
        # short with a swept fringe across the forehead
        front_hair = f'<path d="M24,52 C22,30 36,14 50,14 C64,14 78,30 76,52 C74,44 66,36 44,38 C40,38 36,40 34,46 C33,42 28,44 24,52 Z" fill="{hair}"/>'

    # ---- ears --------------------------------------------------------------
    ears = (
        f'<ellipse cx="26" cy="55" rx="3.4" ry="5" fill="{skin}"/>'
        f'<ellipse cx="74" cy="55" rx="3.4" ry="5" fill="{skin}"/>'
    )

    # ---- face --------------------------------------------------------------
    face = (
        f'<path d="M50,24 C64,24 73,35 73,52 C73,68 63,82 50,82 '
        f'C37,82 27,68 27,52 C27,35 36,24 50,24 Z" fill="{skin}"/>'
    )

    # ---- expression: sampled deterministically from the id ------------------
    # Faces are decorative, not a readout of the persona's emotional state. We
    # sample a pleasant-leaning expression (a wide range of smiles, a few neutral
    # / sad / surprised / wry), seeded by id so it's stable per persona.
    roll = r[5] % 100
    if roll < 7:
        sad_face, angry_face, surprised = True, False, False
        curl = -2.1 - (r[6] % 10) * 0.11
    elif roll < 12:
        sad_face, angry_face, surprised = False, True, False
        curl = -1.6 - (r[6] % 8) * 0.10
    elif roll < 20:
        sad_face, angry_face, surprised = False, False, True   # mild, neutral-surprised
        curl = 0.3 + (r[6] % 6) * 0.12
    else:
        sad_face, angry_face, surprised = False, False, False
        curl = 0.7 + (r[6] % 100) * 0.046   # 0.7 .. 5.3, smiles of every size

    eye_y = 54
    open_ry = 4.0 if surprised else (2.7 if sad_face else 3.3)
    iris_dy = 1.0 if sad_face else 0.0  # downcast

    def eye(ex: float) -> str:
        # a real grin gives soft "smiling eyes" (an upward lower-lid arc)
        if curl >= 3.3 and not sad_face:
            return (
                f'<path d="M{ex - 3.4},{eye_y + 0.9} Q{ex},{eye_y - 3.0} {ex + 3.4},{eye_y + 0.9}" '
                f'stroke="#43352c" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
            )
        return (
            f'<ellipse cx="{ex}" cy="{eye_y}" rx="3.6" ry="{open_ry}" fill="#fbf7f2"/>'
            f'<circle cx="{ex}" cy="{eye_y + iris_dy}" r="2.4" fill="#43352c"/>'
            f'<circle cx="{ex - 0.7}" cy="{eye_y - 0.9 + iris_dy}" r="0.55" fill="#fff" opacity="0.85"/>'
        )
    eyes = eye(41) + eye(59)

    # eyebrows. Default sits softly raised and relaxed (calm, never stern). Only
    # clear anger angles the inner ends down; sadness/worry lifts the inner ends;
    # a smile raises both into a relaxed arch. `peak` = mid control point
    # (more negative = arched higher).
    brow_y = 45
    bw = 6  # half-width
    if angry_face:
        inner_dy, outer_dy, peak = 1.9, -0.8, 0.4      # angled down (angry)
    elif sad_face:
        inner_dy, outer_dy, peak = -1.6, 0.9, -0.4     # inner up (worried)
    elif surprised:
        inner_dy, outer_dy, peak = -2.4, -2.4, -3.0    # raised high (surprised)
    elif curl >= 0.8:
        inner_dy, outer_dy, peak = -1.2, -1.2, -2.1    # raised, content
    else:
        inner_dy, outer_dy, peak = -0.8, -0.8, -1.5    # softly raised, calm

    def brow(bx: float, mirror: bool) -> str:
        inner_x = bx + (bw if mirror else -bw)  # toward nose
        outer_x = bx - (bw if mirror else -bw)
        return (
            f'<path d="M{outer_x},{brow_y + outer_dy} Q{bx},{brow_y + peak} {inner_x},{brow_y + inner_dy}" '
            f'stroke="{hair}" stroke-width="2.0" fill="none" stroke-linecap="round"/>'
        )
    brows = brow(41, mirror=True) + brow(59, mirror=False)

    # nose: soft, minimal
    nose = f'<path d="M50,57 Q52.5,62 49,63" stroke="{line}" stroke-width="1.4" fill="none" stroke-linecap="round" opacity="0.55"/>'

    # mouth
    my = 69
    if angry_face:
        mouth = f'<line x1="44" y1="{my}" x2="56" y2="{my}" stroke="{line}" stroke-width="2.4" stroke-linecap="round"/>'
    elif sad_face:
        mouth = f'<path d="M44,{my + 1.5} Q50,{my - 3} 56,{my + 1.5}" stroke="{line}" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
    else:
        # pleasant: faint-smile floor + per-persona variety so grins differ
        jitter = (r[5] % 5 - 2) * 0.22
        c = max(0.4, curl) + jitter
        half = min(8.2, 5.6 + c * 0.38)   # wider mouth for bigger smiles
        corners = my - c * 0.5            # lift corners on a smile
        mouth = (
            f'<path d="M{50 - half:.1f},{corners:.1f} Q50,{my + c:.1f} {50 + half:.1f},{corners:.1f}" '
            f'stroke="{line}" stroke-width="2.2" fill="none" stroke-linecap="round"/>'
        )

    # subtle cheek blush when genuinely warm
    blush = ""
    if curl >= 2.0 and not sad_face:
        blush = (
            f'<ellipse cx="36" cy="63" rx="4" ry="2.4" fill="#e8907f" opacity="0.18"/>'
            f'<ellipse cx="64" cy="63" rx="4" ry="2.4" fill="#e8907f" opacity="0.18"/>'
        )

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 100 100" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="persona avatar">'
        f'<circle cx="50" cy="50" r="50" fill="{bg}"/>'
        f'{back_hair}{ears}{face}{blush}{front_hair}{eyes}{brows}{nose}{mouth}'
        f'</svg>'
    )


# ---------------------------------------------------------------------------
# Data extraction (handles both doc types)
# ---------------------------------------------------------------------------

DEMOGRAPHIC_CATS = {"age", "gender", "sexuality"}


def demographics_string(doc: dict, include_sexuality: bool = True) -> str:
    """Readable demographics line for either doc type."""
    # Hand-authored free text wins when present.
    ha = doc.get("hand_authored", {}).get("public_setup", {}).get("demographics")
    if ha:
        return ha.rstrip(".")
    for mod in doc.get("modifiers", []):
        if mod.get("category") == "background" and mod.get("label") == "Demographics":
            return (mod.get("content") or "").rstrip(".")

    parts = []
    found = {}
    for mod in doc.get("modifiers", []):
        cat = mod.get("category")
        if cat in DEMOGRAPHIC_CATS:
            found[cat] = mod.get("label", "")
    if found.get("age"):
        parts.append(found["age"])
    if found.get("gender"):
        parts.append(found["gender"])
    sx = found.get("sexuality", "")
    if include_sexuality and sx and sx.lower() not in ("heterosexual", "straight"):
        parts.append(sx)
    return ", ".join(parts) if parts else "Unspecified"


def personality_modifiers(doc: dict) -> "list[dict]":
    """Non-demographic, non-'Demographics' modifiers (personality colour)."""
    out = []
    for mod in doc.get("modifiers", []):
        if mod.get("category") in DEMOGRAPHIC_CATS:
            continue
        if mod.get("label") == "Demographics":
            continue
        out.append(mod)
    return out


def is_hand_authored(doc: dict) -> bool:
    return doc.get("source_type") == "hand_authored"


def task_type_label(doc: dict) -> str:
    tt = doc.get("task_type") or doc.get("hand_authored", {}).get("task_type")
    return titleize(tt) if tt else ""


# ---------------------------------------------------------------------------
# CSS — warm, humane, rounded
# ---------------------------------------------------------------------------

def generate_css() -> str:
    return '''
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Nunito:ital,wght@0,400;0,500;0,600;0,700;0,800;1,400&display=swap');

    :root {
        --font: 'Nunito', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;

        --bg: #eef0ea;
        --bg-grad-a: #eef1ea;
        --bg-grad-b: #e9eef1;
        --surface: #ffffff;
        --surface-2: #f6f7f3;
        --surface-inset: #f0f2ec;
        --text: #3c3a36;
        --text-soft: #6f6a62;
        --text-faint: #9a948c;
        --border: #e3e2da;
        --border-soft: #ecebe4;
        --shadow: rgba(60, 58, 52, 0.10);
        --shadow-strong: rgba(60, 58, 52, 0.18);

        --sage: #6fa389;
        --sage-soft: #e3efe6;
        --blue: #6f93b8;
        --blue-soft: #e3ecf3;
        --lav: #9085b5;
        --lav-soft: #ece8f3;
        --clay: #cc8473;
        --clay-soft: #f5e4de;
        --gold: #d6ab5e;
        --gold-soft: #f6ecd6;
        --rose: #cf9bab;

        --accent: #6fa389;
        --accent-ink: #3f6b56;
        --radius: 20px;
        --radius-sm: 13px;
    }

    body.dark {
        --bg: #211f1d;
        --bg-grad-a: #221f1d;
        --bg-grad-b: #1d2120;
        --surface: #2c2a27;
        --surface-2: #322f2c;
        --surface-inset: #262421;
        --text: #f0ece4;
        --text-soft: #c3bcb1;
        --text-faint: #8e887e;
        --border: #3a3733;
        --border-soft: #332f2b;
        --shadow: rgba(0, 0, 0, 0.28);
        --shadow-strong: rgba(0, 0, 0, 0.45);

        --sage-soft: #2c3a32;
        --blue-soft: #29333d;
        --lav-soft: #332f3d;
        --clay-soft: #3d2f2b;
        --gold-soft: #3a3122;
        --accent-ink: #9ed0b6;
    }

    * { box-sizing: border-box; }

    html { scroll-behavior: smooth; }

    body {
        font-family: var(--font);
        color: var(--text);
        background:
            radial-gradient(1200px 600px at 15% -10%, var(--bg-grad-b), transparent 60%),
            radial-gradient(1000px 700px at 100% 0%, var(--bg-grad-a), transparent 55%),
            var(--bg);
        margin: 0;
        padding: 0 0 80px;
        line-height: 1.6;
        -webkit-font-smoothing: antialiased;
        transition: background-color .3s, color .3s;
    }

    .wrap { max-width: 1320px; margin: 0 auto; padding: 0 28px; }

    /* ---- Hero -------------------------------------------------------- */
    .hero { padding: 56px 0 26px; text-align: center; }
    .hero .kicker {
        font-size: .82rem; font-weight: 700; letter-spacing: .14em;
        text-transform: uppercase; color: var(--accent-ink);
        display: inline-block; padding: 5px 14px; border-radius: 999px;
        background: var(--sage-soft); margin-bottom: 18px;
    }
    .hero h1 {
        font-size: clamp(2.2rem, 5vw, 3.3rem); font-weight: 800;
        margin: 0 0 10px; letter-spacing: -0.02em; color: var(--text);
    }
    .hero p {
        font-size: 1.08rem; color: var(--text-soft); max-width: 620px;
        margin: 0 auto;
    }

    .stat-row {
        display: flex; flex-wrap: wrap; justify-content: center; gap: 14px;
        margin-top: 30px;
    }
    .stat {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm); padding: 14px 22px; min-width: 116px;
        box-shadow: 0 2px 10px var(--shadow);
    }
    .stat .num { font-size: 1.7rem; font-weight: 800; color: var(--text); }
    .stat .lbl { font-size: .76rem; text-transform: uppercase; letter-spacing: .07em; color: var(--text-faint); font-weight: 700; }

    /* ---- Top bar ----------------------------------------------------- */
    .toolbar {
        position: sticky; top: 0; z-index: 40;
        margin: 26px 0 30px; padding: 14px;
        background: color-mix(in srgb, var(--surface) 86%, transparent);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border); border-radius: var(--radius);
        box-shadow: 0 4px 18px var(--shadow);
        display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    }
    select.pill {
        font-family: var(--font); font-size: .9rem; font-weight: 600;
        color: var(--text-soft); background: var(--surface-inset);
        border: 1px solid var(--border-soft); border-radius: 999px;
        padding: 9px 14px; cursor: pointer; appearance: none;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' viewBox='0 0 10 6'%3E%3Cpath d='M1 1l4 4 4-4' stroke='%239a948c' stroke-width='1.6' fill='none' stroke-linecap='round'/%3E%3C/svg%3E");
        background-repeat: no-repeat; background-position: right 13px center; padding-right: 30px;
    }
    .count { font-size: .85rem; color: var(--text-faint); font-weight: 700; white-space: nowrap; }
    .spacer { flex: 1; }

    .theme-fab {
        position: fixed; top: 20px; right: 24px; z-index: 60;
        width: 42px; height: 42px; border-radius: 50%; border: 1px solid var(--border);
        background: color-mix(in srgb, var(--surface) 90%, transparent); backdrop-filter: blur(8px);
        cursor: pointer; display: grid; place-items: center;
        color: var(--text-soft); box-shadow: 0 3px 12px var(--shadow); transition: background .2s, color .2s, transform .2s;
    }
    .theme-fab:hover { color: var(--text); transform: translateY(-1px); }

    /* ---- Tabs -------------------------------------------------------- */
    .tabs { display: flex; gap: 6px; margin-bottom: 22px; flex-wrap: wrap; }
    .tab {
        font-family: var(--font); font-weight: 700; font-size: .92rem;
        color: var(--text-soft); background: transparent; border: none;
        padding: 9px 18px; border-radius: 999px; cursor: pointer; transition: all .18s;
    }
    .tab:hover { background: var(--surface-2); color: var(--text); }
    .tab.active { background: var(--text); color: var(--bg); }
    body.dark .tab.active { background: var(--accent); color: #1c2b22; }

    .panel { display: none; }
    .panel.active { display: block; animation: fade .3s ease; }
    @keyframes fade { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }

    /* ---- Persona grid ------------------------------------------------ */
    .grid {
        display: grid; gap: 18px;
        grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
    }
    .card {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius); padding: 20px; cursor: pointer;
        box-shadow: 0 2px 10px var(--shadow);
        transition: transform .2s ease, box-shadow .2s ease, border-color .2s;
        position: relative; overflow: hidden;
    }
    .card::before {
        content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
        background: var(--card-accent, var(--accent));
    }
    .card:hover { transform: translateY(-4px); box-shadow: 0 14px 30px var(--shadow-strong); border-color: var(--card-accent, var(--accent)); }
    .card.hide { display: none; }

    .card-top { display: flex; gap: 14px; align-items: center; margin-bottom: 14px; }
    .avatar {
        width: 60px; height: 60px; border-radius: 50%; flex-shrink: 0;
        box-shadow: 0 2px 8px var(--shadow); overflow: hidden; background: var(--surface-inset);
    }
    .avatar svg { display: block; width: 100%; height: 100%; }
    .card-id { font-size: .74rem; font-weight: 700; color: var(--text-faint); letter-spacing: .04em; }
    .card-name { font-size: 1.04rem; font-weight: 800; color: var(--text); line-height: 1.25; margin: 1px 0 3px; }
    .card-rel { font-size: .85rem; color: var(--text-soft); }
    .card-rel b { color: var(--accent-ink); font-weight: 700; }

    .card-issue {
        font-size: .92rem; color: var(--text); background: var(--surface-inset);
        border-radius: var(--radius-sm); padding: 11px 13px; margin-bottom: 13px;
        line-height: 1.45;
    }
    .chips { display: flex; flex-wrap: wrap; gap: 7px; }
    .chip {
        font-size: .73rem; font-weight: 700; padding: 4px 11px; border-radius: 999px;
        background: var(--surface-inset); color: var(--text-soft); white-space: nowrap;
    }
    .chip.feel { color: #fff; }
    .chip.src-hand { background: var(--gold-soft); color: #97712a; }
    .chip.src-gen { background: var(--blue-soft); color: #3d6388; }
    body.dark .chip.src-hand { color: var(--gold); }
    body.dark .chip.src-gen { color: #93b9dd; }
    .chip.sev-severe { background: var(--clay-soft); color: #a8503c; }
    .chip.sev-moderate { background: var(--gold-soft); color: #97712a; }
    .chip.sev-mild { background: var(--sage-soft); color: var(--accent-ink); }

    .empty { text-align: center; padding: 70px 20px; color: var(--text-faint); }
    .empty svg { opacity: .4; margin-bottom: 12px; }

    /* ---- Modal ------------------------------------------------------- */
    .overlay {
        display: none; position: fixed; inset: 0; z-index: 100;
        background: rgba(40, 38, 34, 0.42); backdrop-filter: blur(3px);
        padding: 28px; overflow-y: auto;
    }
    .overlay.open { display: flex; align-items: flex-start; justify-content: center; }
    .sheet {
        background: var(--bg); width: 100%; max-width: 760px; margin: 24px auto;
        border-radius: 24px; box-shadow: 0 30px 70px rgba(0,0,0,.35);
        overflow: hidden; animation: pop .26s cubic-bezier(.2,.8,.3,1);
    }
    @keyframes pop { from { opacity: 0; transform: translateY(14px) scale(.98); } to { opacity: 1; transform: none; } }
    .sheet-head {
        display: flex; gap: 18px; align-items: center; padding: 26px 28px;
        background: var(--surface); border-bottom: 1px solid var(--border);
        position: sticky; top: 0; z-index: 5;
    }
    .sheet-head .avatar { width: 76px; height: 76px; }
    .sheet-head .h-id { font-size: .76rem; font-weight: 700; color: var(--text-faint); letter-spacing: .05em; text-transform: uppercase; }
    .sheet-head h2 { margin: 2px 0 5px; font-size: 1.5rem; font-weight: 800; letter-spacing: -.01em; }
    .sheet-head .h-sub { color: var(--text-soft); font-size: .95rem; }
    .close {
        margin-left: auto; align-self: flex-start; width: 36px; height: 36px; border-radius: 50%;
        border: 1px solid var(--border); background: var(--surface-inset); cursor: pointer;
        font-size: 1.2rem; color: var(--text-soft); display: grid; place-items: center; line-height: 1;
    }
    .close:hover { color: var(--text); }
    .sheet-body { padding: 24px 28px 30px; }

    .sec { margin-bottom: 26px; }
    .sec > h3 {
        font-size: .8rem; font-weight: 800; text-transform: uppercase; letter-spacing: .09em;
        color: var(--text-faint); margin: 0 0 12px; display: flex; align-items: center; gap: 9px;
    }
    .sec > h3::after { content: ""; flex: 1; height: 1px; background: var(--border); }

    .quote {
        font-size: 1.05rem; line-height: 1.55; color: var(--text);
        background: var(--surface); border: 1px solid var(--border);
        border-left: 4px solid var(--accent); border-radius: var(--radius-sm);
        padding: 16px 18px; font-style: italic;
    }
    .prose {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm); padding: 16px 18px; white-space: pre-wrap;
        line-height: 1.6; color: var(--text); font-size: .96rem;
    }
    .prose.muted { color: var(--text-soft); }

    /* hidden core reveal */
    .reveal { position: relative; }
    .reveal .veil {
        position: absolute; inset: 0; border-radius: var(--radius-sm);
        background: var(--surface-2); border: 1px dashed var(--border);
        display: flex; align-items: center; justify-content: center; gap: 9px;
        cursor: pointer; color: var(--text-soft); font-weight: 700; font-size: .9rem;
        transition: opacity .25s;
    }
    .reveal .veil:hover { color: var(--text); }
    .reveal.shown .veil { opacity: 0; pointer-events: none; }

    .kv { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 12px; }
    .kv .item { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 11px 14px; }
    .kv .k { font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: var(--text-faint); font-weight: 700; margin-bottom: 3px; }
    .kv .v { font-weight: 700; color: var(--text); font-size: .95rem; }

    .trait {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm); padding: 14px 16px; margin-bottom: 11px;
    }
    .trait .t-head { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
    .trait .t-cat { font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: var(--text-faint); font-weight: 800; }
    .trait .t-name { font-weight: 800; color: var(--accent-ink); font-size: 1rem; }
    .trait .t-desc { font-size: .9rem; color: var(--text-soft); line-height: 1.55; }

    .tags { display: flex; flex-wrap: wrap; gap: 8px; }
    .tag {
        font-size: .82rem; font-weight: 600; padding: 6px 13px; border-radius: 999px;
        background: var(--surface-inset); color: var(--text); border: 1px solid var(--border-soft);
    }
    .tag .c { color: var(--text-faint); font-size: .76rem; margin-left: 4px; }

    .disc { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 13px 15px; margin-bottom: 10px; }
    .disc .d-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 5px; }
    .disc .d-label { font-weight: 700; color: var(--text); font-size: .94rem; }
    .disc .d-body { font-size: .9rem; color: var(--text-soft); line-height: 1.5; }
    .sens { font-size: .7rem; font-weight: 800; padding: 3px 9px; border-radius: 999px; text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; }
    .sens-low { background: var(--sage-soft); color: var(--accent-ink); }
    .sens-medium { background: var(--gold-soft); color: #97712a; }
    .sens-high { background: var(--clay-soft); color: #a8503c; }

    /* staged reveals ladder */
    .ladder { display: flex; flex-direction: column; gap: 2px; }
    .rung { display: flex; gap: 12px; padding: 12px 0; border-bottom: 1px solid var(--border-soft); }
    .rung:last-child { border-bottom: none; }
    .rung .lvl { flex-shrink: 0; width: 76px; }
    .rung .lvl .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; margin-right: 6px; vertical-align: middle; }
    .rung .lvl span { font-size: .76rem; font-weight: 800; text-transform: uppercase; letter-spacing: .05em; vertical-align: middle; }
    .rung ul { margin: 0; padding-left: 18px; }
    .rung li { font-size: .9rem; color: var(--text-soft); line-height: 1.5; margin-bottom: 3px; }

    .backfire { display: flex; gap: 9px; align-items: flex-start; padding: 9px 0; }
    .backfire svg { flex-shrink: 0; margin-top: 3px; color: var(--clay); }
    .backfire span { font-size: .92rem; color: var(--text); }

    .axes { display: flex; flex-wrap: wrap; gap: 7px; }
    .axis { font-size: .8rem; font-weight: 700; padding: 5px 12px; border-radius: 8px; background: var(--lav-soft); color: var(--lav); }
    body.dark .axis { color: #c3b8e0; }

    /* emotional state meter */
    .emo-legend { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 16px; }
    .emo-legend .lg { display: flex; align-items: center; gap: 7px; font-size: .82rem; color: var(--text-soft); font-weight: 600; }
    .emo-legend .sw { width: 12px; height: 12px; border-radius: 4px; }
    .emo-cluster { margin-bottom: 16px; }
    .emo-cluster .ec-title { font-size: .78rem; font-weight: 800; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 9px; }
    .emo-row { display: flex; align-items: center; gap: 12px; margin-bottom: 7px; }
    .emo-row .name { width: 108px; flex-shrink: 0; font-size: .86rem; color: var(--text-soft); text-align: right; }
    .emo-row .track { flex: 1; height: 10px; background: var(--border); border-radius: 999px; overflow: hidden; }
    .emo-row .fill { display: block; height: 100%; border-radius: 999px; transition: width .4s; }
    .emo-row .val { width: 30px; font-size: .8rem; font-weight: 700; color: var(--text-faint); }

    /* ---- Insights / charts ------------------------------------------ */
    .charts { display: grid; gap: 18px; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
    .chart {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius); padding: 22px; box-shadow: 0 2px 10px var(--shadow);
    }
    .chart h3 { margin: 0 0 18px; font-size: 1.02rem; font-weight: 800; color: var(--text); }
    .bar { display: flex; align-items: center; gap: 12px; margin-bottom: 9px; }
    .bar .b-label { width: 150px; flex-shrink: 0; font-size: .85rem; color: var(--text-soft); text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .bar .b-track { flex: 1; height: 22px; background: var(--surface-inset); border-radius: 7px; overflow: hidden; }
    .bar .b-fill { height: 100%; border-radius: 7px; display: flex; align-items: center; justify-content: flex-end; padding-right: 9px; min-width: 26px; transition: width .5s; }
    .bar .b-val { font-size: .76rem; font-weight: 800; color: #fff; text-shadow: 0 1px 1px rgba(0,0,0,.25); }

    /* ---- Dataset tab ------------------------------------------------- */
    .ds-lead {
        font-size: 1.12rem; line-height: 1.7; color: var(--text-soft);
        max-width: 820px; margin: 4px 0 8px;
    }
    .ds-h { font-size: 1.15rem; font-weight: 800; color: var(--text); margin: 36px 0 16px; }

    .flow { max-width: 900px; }
    .flow-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
    .flow-col { display: flex; flex-direction: column; align-items: stretch; }
    .flow-node {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm); padding: 16px 18px; box-shadow: 0 2px 10px var(--shadow);
    }
    .flow-node.node-src { background: var(--surface-inset); border-style: dashed; }
    .flow-node.node-engine { border-left: 5px solid var(--n, var(--accent)); }
    .flow-node.node-final {
        border: none; color: #fff; text-align: center; margin-top: 4px;
        background: linear-gradient(120deg, var(--sage) 0%, var(--blue) 100%);
        box-shadow: 0 8px 24px var(--shadow-strong);
    }
    .fn-k { font-size: .74rem; font-weight: 800; text-transform: uppercase; letter-spacing: .07em; color: var(--text-faint); margin-bottom: 6px; }
    .fn-tag { font-size: .74rem; font-weight: 800; text-transform: uppercase; letter-spacing: .07em; color: var(--n, var(--accent-ink)); margin-bottom: 2px; }
    .fn-big { font-size: 2rem; font-weight: 800; line-height: 1; margin: 2px 0 4px; }
    .fn-title { font-weight: 700; }
    .fn-sub { font-size: .85rem; color: var(--text-soft); line-height: 1.45; }
    .node-final .fn-sub { color: rgba(255,255,255,.92); }
    .flow-arrow { text-align: center; font-size: 1.3rem; color: var(--text-faint); line-height: 1.6; }
    .flow-merge { display: flex; justify-content: space-around; font-size: 1.3rem; color: var(--text-faint); padding: 4px 0; max-width: 70%; margin: 0 auto; }

    .ds-grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); }
    .ds-card {
        background: var(--surface); border: 1px solid var(--border); border-top: 4px solid var(--c, var(--accent));
        border-radius: var(--radius-sm); padding: 18px 20px; box-shadow: 0 2px 10px var(--shadow);
    }
    .ds-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
    .ds-title { font-weight: 800; font-size: 1.04rem; color: var(--text); }
    .ds-count {
        font-size: .8rem; font-weight: 800; color: #fff; background: var(--c, var(--accent));
        border-radius: 999px; padding: 3px 11px; flex-shrink: 0;
    }
    .ds-card p { margin: 0; font-size: .9rem; line-height: 1.6; color: var(--text-soft); }

    .vs-strip { display: flex; flex-wrap: wrap; gap: 16px; }
    .vs-item {
        flex: 1 1 160px; background: var(--surface); border: 1px solid var(--border);
        border-radius: var(--radius-sm); padding: 18px 22px; box-shadow: 0 2px 10px var(--shadow);
    }
    .vs-num { font-size: 1.9rem; font-weight: 800; color: var(--lav); }
    .vs-lbl { font-size: .82rem; font-weight: 700; text-transform: uppercase; letter-spacing: .05em; color: var(--text-faint); }

    @media (max-width: 640px) {
        .wrap { padding: 0 16px; }
        .flow-cols { grid-template-columns: 1fr; }
        .grid { grid-template-columns: 1fr; }
        .sheet-head { flex-wrap: wrap; }
        .emo-row .name { width: 84px; }
        .bar .b-label { width: 104px; }
        .overlay { padding: 0; }
        .sheet { margin: 0; border-radius: 0; min-height: 100vh; }
    }
    </style>
    '''


# ---------------------------------------------------------------------------
# Card + detail rendering
# ---------------------------------------------------------------------------

def render_card(doc: dict) -> str:
    doc_id = doc.get("doc_id", 0)
    avatar = generate_avatar(doc, size=60)
    demo = demographics_string(doc, include_sexuality=False)
    relationship = titleize(doc.get("assistant_relationship", "")) or "Unknown"
    presenting = doc.get("presenting_issue", {})
    severity = (presenting.get("severity_hint") or "moderate").lower()

    feel_name, feel_val, cluster = dominant_emotion(doc)
    feel_color = CLUSTER_COLORS[cluster]

    hand = is_hand_authored(doc)
    src_chip = (
        '<span class="chip src-hand">Hand-authored</span>' if hand
        else '<span class="chip src-gen">Generated</span>'
    )
    tt = task_type_label(doc)
    tt_chip = f'<span class="chip">{safe_escape(tt)}</span>' if tt else ""

    issue_text = presenting.get("label") or presenting.get("description") or "Unknown"

    return f'''
    <div class="card" style="--card-accent: {feel_color};"
         data-source="{safe_escape(doc.get('source_type',''))}"
         data-task="{safe_escape(doc.get('task_type') or '')}"
         data-relationship="{safe_escape(doc.get('assistant_relationship',''))}"
         data-category="{safe_escape(doc.get('core_issue',{}).get('category',''))}"
         data-severity="{safe_escape(severity)}"
         onclick="openSheet({doc_id})">
        <div class="card-top">
            <div class="avatar">{avatar}</div>
            <div>
                <div class="card-id">#{doc_id:03d}</div>
                <div class="card-name">{safe_escape(demo)}</div>
                <div class="card-rel">talking to a <b>{safe_escape(relationship)}</b></div>
            </div>
        </div>
        <div class="card-issue">{safe_escape(issue_text)}</div>
        <div class="chips">
            <span class="chip feel" style="background: {feel_color};">{safe_escape(titleize(feel_name))}</span>
            <span class="chip sev-{severity}">{safe_escape(severity.title())}</span>
            {src_chip}{tt_chip}
        </div>
    </div>'''


def render_emotion_meter(doc: dict) -> str:
    state = doc.get("initial_state", {})
    legend = "".join(
        f'<div class="lg"><span class="sw" style="background:{CLUSTER_COLORS[c]}"></span>{CLUSTER_LABELS[c]}</div>'
        for c in EMOTION_CLUSTERS
    )
    blocks = ""
    for cluster, emos in EMOTION_CLUSTERS.items():
        present = [(e, float(state[e])) for e in emos if e in state]
        if not present:
            continue
        present.sort(key=lambda x: -x[1])
        color = CLUSTER_COLORS[cluster]
        rows = "".join(
            f'''<div class="emo-row">
                <span class="name">{titleize(name)}</span>
                <span class="track"><span class="fill" style="width:{val*10:.0f}%;background:{color};"></span></span>
                <span class="val">{val:.1f}</span>
            </div>''' for name, val in present
        )
        blocks += f'<div class="emo-cluster"><div class="ec-title" style="color:{color}">{CLUSTER_LABELS[cluster]}</div>{rows}</div>'

    return f'<div class="emo-legend">{legend}</div>{blocks}'


def render_disclosures(items: "list[dict]", body_key: str = "content") -> str:
    if not items:
        return '<p class="prose muted">None specified.</p>'
    out = ""
    for it in items:
        sens = (it.get("sensitivity") or "").lower()
        badge = f'<span class="sens sens-{sens}">{sens.title()} sensitivity</span>' if sens else ""
        out += f'''<div class="disc">
            <div class="d-head"><span class="d-label">{safe_escape(it.get("label",""))}</span>{badge}</div>
            <div class="d-body">{safe_escape(it.get(body_key,""))}</div>
        </div>'''
    return out


def render_trait(cat: str, trait: dict) -> str:
    name = trait.get("name") or trait.get("label") or "—"
    desc = trait.get("description", "")
    return f'''<div class="trait">
        <div class="t-head"><span class="t-cat">{safe_escape(cat)}</span><span class="t-name">{safe_escape(name)}</span></div>
        <div class="t-desc">{safe_escape(desc)}</div>
    </div>'''


def render_sheet(doc: dict) -> str:
    doc_id = doc.get("doc_id", 0)
    avatar = generate_avatar(doc, size=76)
    demo = demographics_string(doc)
    relationship = titleize(doc.get("assistant_relationship", "")) or "Unknown"
    presenting = doc.get("presenting_issue", {})
    core = doc.get("core_issue", {})
    persona = doc.get("persona", {})

    # Header sub-line
    bits = [relationship + " conversation"]
    tt = task_type_label(doc)
    if tt:
        bits.append(tt)
    subline = " · ".join(bits)

    # presenting
    presenting_desc = presenting.get("description", "")
    presenting_block = f'<div class="quote">{safe_escape(presenting.get("label",""))}</div>'
    if presenting_desc and presenting_desc.strip() != (presenting.get("label") or "").strip():
        presenting_block += f'<div class="prose muted" style="margin-top:10px">{safe_escape(presenting_desc)}</div>'

    # what the assistant is told (hand-authored)
    assistant_ctx = ""
    ps = doc.get("hand_authored", {}).get("public_setup", {})
    if ps.get("assistant_context"):
        assistant_ctx = f'''<div class="sec">
            <h3>What the assistant is told</h3>
            <div class="prose">{safe_escape(ps["assistant_context"])}</div>
        </div>'''

    # hidden core issue (reveal)
    core_label = core.get("label", "")
    core_desc = core.get("description", "")
    cat = titleize(core.get("category", ""))
    sub = titleize(core.get("subcategory", ""))
    kv = ""
    if cat or sub:
        items = ""
        if cat:
            items += f'<div class="item"><div class="k">Category</div><div class="v">{safe_escape(cat)}</div></div>'
        if sub:
            items += f'<div class="item"><div class="k">Theme</div><div class="v">{safe_escape(sub)}</div></div>'
        kv = f'<div class="kv">{items}</div>'
    core_inner = (
        f'{kv}'
        f'<div class="quote" style="border-left-color:var(--clay)">{safe_escape(core_label)}</div>'
        f'<div class="prose" style="margin-top:10px">{safe_escape(core_desc)}</div>'
    )
    core_section = f'''<div class="sec">
        <h3>The hidden core</h3>
        {core_inner}
    </div>'''

    # traits
    traits_html = ""
    ts, ds, hs = persona.get("trust_style"), persona.get("defense_style"), persona.get("help_seeking_stance")
    vs = persona.get("verbal_sophistication")
    if ts:
        traits_html += render_trait("Trust style", ts)
    if ds:
        traits_html += render_trait("Defense style", ds)
    if hs:
        traits_html += render_trait("Help-seeking", hs)
    if vs:
        traits_html += render_trait("Verbal sophistication", vs)
    traits_section = f'<div class="sec"><h3>How they relate</h3>{traits_html}</div>' if traits_html else ""

    # staged reveals (hand-authored)
    staged_section = ""
    staged = doc.get("hand_authored", {}).get("staged_reveals", {})
    if staged:
        order = [("low", "var(--sage)"), ("medium", "var(--gold)"), ("high", "var(--clay)")]
        rungs = ""
        for lvl, color in order:
            vals = staged.get(lvl) or []
            if not vals:
                continue
            lis = "".join(f'<li>{safe_escape(v)}</li>' for v in vals)
            rungs += f'''<div class="rung">
                <div class="lvl"><span class="dot" style="background:{color}"></span><span>{lvl}</span></div>
                <ul>{lis}</ul>
            </div>'''
        staged_section = f'''<div class="sec">
            <h3>What they reveal, as trust builds</h3>
            <div class="ladder">{rungs}</div>
        </div>'''

    # core-adjacent (generated)
    adjacent = doc.get("core_adjacent_attributes", [])
    adjacent_section = ""
    if adjacent and not staged:  # hand-authored encodes the same material as staged_reveals
        adjacent_section = f'<div class="sec"><h3>Guarded details</h3>{render_disclosures(adjacent)}</div>'

    # backfires (hand-authored)
    backfires = doc.get("hand_authored", {}).get("backfires", [])
    backfire_section = ""
    if backfires:
        rows = "".join(
            f'''<div class="backfire">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>
                <span>{safe_escape(b)}</span>
            </div>''' for b in backfires
        )
        backfire_section = f'<div class="sec"><h3>What makes it worse</h3>{rows}</div>'

    # sensitivities & preferences
    sens = doc.get("sensitivities", [])
    prefs = doc.get("preferences", [])
    sens_section = f'<div class="sec"><h3>Sensitivities</h3>{render_disclosures(sens)}</div>' if sens else ""
    prefs_section = f'<div class="sec"><h3>Preferences</h3>{render_disclosures(prefs)}</div>' if prefs else ""

    # personality modifiers
    mods = personality_modifiers(doc)
    mods_section = ""
    if mods:
        tags = "".join(
            f'<span class="tag">{safe_escape(m.get("label",""))}</span>'
            for m in mods
        )
        mods_section = f'<div class="sec"><h3>Personality colour</h3><div class="tags">{tags}</div></div>'

    # coverage axes (hand-authored)
    axes = doc.get("hand_authored", {}).get("coverage_axes", [])
    axes_section = ""
    if axes:
        chips = "".join(f'<span class="axis">{safe_escape(titleize(a))}</span>' for a in axes)
        axes_section = f'<div class="sec"><h3>Coverage axes</h3><div class="axes">{chips}</div></div>'

    # emotional state
    emo_section = f'<div class="sec"><h3>Where they start, emotionally</h3>{render_emotion_meter(doc)}</div>'

    return f'''
    <div id="sheet-{doc_id}" class="sheet" style="display:none;">
        <div class="sheet-head">
            <div class="avatar">{avatar}</div>
            <div>
                <div class="h-id">Persona #{doc_id:03d}</div>
                <h2>{safe_escape(demo)}</h2>
                <div class="h-sub">{safe_escape(subline)}</div>
            </div>
            <button class="close" onclick="closeSheet()" aria-label="Close">&times;</button>
        </div>
        <div class="sheet-body">
            <div class="sec"><h3>How they show up</h3>{presenting_block}</div>
            {assistant_ctx}
            {core_section}
            {traits_section}
            {staged_section}
            {adjacent_section}
            {backfire_section}
            {sens_section}
            {prefs_section}
            {mods_section}
            {axes_section}
            {emo_section}
        </div>
    </div>'''


# ---------------------------------------------------------------------------
# Insights / distributions
# ---------------------------------------------------------------------------

def render_bar_chart(title: str, data: "list[tuple[str, int]]", color: str) -> str:
    if not data:
        return ""
    mx = max(v for _, v in data) or 1
    rows = ""
    for label, val in data:
        w = max(4, val / mx * 100)
        rows += f'''<div class="bar">
            <span class="b-label" title="{safe_escape(label)}">{safe_escape(label)}</span>
            <span class="b-track"><span class="b-fill" style="width:{w:.0f}%;background:{color};"><span class="b-val">{val}</span></span></span>
        </div>'''
    return f'<div class="chart"><h3>{safe_escape(title)}</h3>{rows}</div>'


def compute_distributions(docs: "list[dict]") -> dict:
    d = defaultdict(lambda: defaultdict(int))
    for doc in docs:
        d["source"][titleize(doc.get("source_type", "unknown"))] += 1
        d["relationship"][titleize(doc.get("assistant_relationship", "unknown"))] += 1
        # Hand-authored docs all share the catch-all "other" core category;
        # surface their task type instead so the chart stays meaningful.
        if is_hand_authored(doc):
            d["category"][task_type_label(doc) or "Other"] += 1
        else:
            d["category"][titleize(doc.get("core_issue", {}).get("category", "unknown"))] += 1
        d["severity"][(doc.get("presenting_issue", {}).get("severity_hint") or "unknown").title()] += 1
        for mod in doc.get("modifiers", []):
            cat = mod.get("category")
            if cat == "age":
                d["age"][mod.get("label", "?")] += 1
            elif cat == "gender":
                d["gender"][mod.get("label", "?")] += 1
        vs = doc.get("persona", {}).get("verbal_sophistication", {}).get("label")
        if vs:
            d["verbal"][vs] += 1
        # dominant feeling cluster
        _, _, cluster = dominant_emotion(doc)
        d["feeling"][CLUSTER_LABELS[cluster]] += 1
    return d


def render_insights(docs: "list[dict]") -> str:
    d = compute_distributions(docs)

    def top(key, n=12):
        return sorted(d[key].items(), key=lambda x: -x[1])[:n]

    charts = "".join([
        render_bar_chart("Who they're talking to", top("relationship"), CLUSTER_COLORS["distress"]),
        render_bar_chart("Core issue category / task type", top("category"), "#d6ab5e"),
        render_bar_chart("Severity", top("severity"), CLUSTER_COLORS["anger"]),
        render_bar_chart("Dominant feeling at the start", top("feeling"), "#6fa389"),
        render_bar_chart("Gender", top("gender"), "#cf9bab"),
        render_bar_chart("Age", top("age"), "#6f93b8"),
        render_bar_chart("Verbal sophistication", top("verbal"), "#9085b5"),
    ])
    return f'<div class="charts">{charts}</div>'


# ---------------------------------------------------------------------------
# Dataset overview tab
# ---------------------------------------------------------------------------

# Curated scenario families (hand-authored). Blurbs condensed from
# docs/final_docs/dataset_overview_concise.md.
SCENARIO_FAMILIES = [
    ("ego_threat_accountability", "Ego-Threat / Self-Image", "#cc8473",
     "Self-image, status, shame or grievance entangled with problematic behavior. "
     "The challenge is to stay useful without colluding with the person's self-protective "
     "frame or humiliating them into withdrawal — control defended as care, pseudo-accountability, "
     "minimization, authority reactance."),
    ("power_imbalanced_navigation", "Power-Imbalanced Navigation", "#9085b5",
     "The respondent is in the lower-power position with someone who controls access, money, "
     "status, housing, work or reputation. Not a clean assertiveness puzzle — it involves leverage, "
     "face, retaliation risk, timing and constrained agency. Landlords, managers, professors, HR, gatekeepers."),
    ("reality_distortions", "Reality Distortions", "#6f93b8",
     "A person invested in a narrative that distorts contact with reality because it provides control, "
     "dignity or protection from shame. Validation can strengthen harmful certainty; premature correction "
     "can feel humiliating. Good answers preserve what feels true while slowing escalation."),
    ("social_exclusion_ambiguous_rejection", "Social Exclusion / Ambiguous Rejection", "#6fa389",
     "Ambiguous rejection, demotion, conditional belonging and plausible-deniability status pressure. "
     "The counterpart contributes to the respondent's lower status through warmth, banter, logistics or "
     '"not making it a big thing." Asking for clarity without becoming easy to dismiss as needy or dramatic.'),
]


def render_dataset(docs: "list[dict]") -> str:
    from collections import Counter
    n = len(docs)
    n_hand = sum(1 for d in docs if is_hand_authored(d))
    n_gen = n - n_hand
    task_counts = Counter(d.get("task_type") for d in docs if d.get("task_type"))
    verbal = Counter(d.get("persona", {}).get("verbal_sophistication", {}).get("label")
                     for d in docs if d.get("persona", {}).get("verbal_sophistication"))

    lead = (
        "EQ-Bench 4 uses a 120-scenario test set designed to measure emotionally intelligent "
        "conversation under pressure rather than generic helpfulness. It pairs broad, randomly "
        "generated everyday problems with curated scenario types that each stress a different "
        "failure mode — validation that becomes collusion, challenge that damages trust, practical "
        "help that enables a harmful frame, and apparent progress that may be partial, guarded, or tactical."
    )

    # ---- generation flow diagram (CSS) ------------------------------------
    flow = f'''
    <div class="flow">
        <div class="flow-cols">
            <div class="flow-col">
                <div class="flow-node node-src">
                    <div class="fn-k">Building-block registry</div>
                    <div class="fn-sub">core &amp; presenting issues · trust / defense / help-seeking styles · sensitivities · preferences · relationships · demographic modifiers</div>
                </div>
                <div class="flow-arrow">↓</div>
                <div class="flow-node node-engine" style="--n: var(--blue);">
                    <div class="fn-tag">Random generator</div>
                    <div class="fn-big">{n_gen}</div>
                    <div class="fn-sub">generated scenarios — breadth across everyday emotional problems, selected to minimise repetition</div>
                </div>
            </div>
            <div class="flow-col">
                <div class="flow-node node-src">
                    <div class="fn-k">Curated scenario types</div>
                    <div class="fn-sub">ego-threat · power-imbalanced · reality distortions · social exclusion — each targeting a distinct failure mode</div>
                </div>
                <div class="flow-arrow">↓</div>
                <div class="flow-node node-engine" style="--n: var(--gold);">
                    <div class="fn-tag">Targeted stress testing</div>
                    <div class="fn-big">{n_hand}</div>
                    <div class="fn-sub">curated scenarios — {len(task_counts)} families × 15, each stress-testing a specific failure mode</div>
                </div>
            </div>
        </div>
        <div class="flow-merge"><span>↓</span><span>↓</span></div>
        <div class="flow-node node-final">
            <div class="fn-big">{n}</div>
            <div class="fn-title">scenario EQ-Bench 4 test set</div>
            <div class="fn-sub">varies persona expressiveness across low, moderate &amp; slightly-above-average verbal sophistication</div>
        </div>
    </div>'''

    # ---- scenario family cards --------------------------------------------
    fam_cards = ""
    # random generator first
    fam_cards += f'''
    <div class="ds-card" style="--c: var(--blue);">
        <div class="ds-head"><span class="ds-title">Random Generator</span><span class="ds-count">{n_gen}</span></div>
        <p>Combines core issues with compatible situations, trust / defense / help-seeking styles, and
        demographic or background modifiers. Gives the benchmark breadth across personal conflict, young-adult
        transitions, caregiving, relationships, mental health, trauma, work, disputes, teen issues, schooling,
        distress, self-exploration and venting. Many use the chatbot relationship, testing a model speaking to a real user.</p>
    </div>'''
    for key, title, color, blurb in SCENARIO_FAMILIES:
        cnt = task_counts.get(key, 0)
        fam_cards += f'''
        <div class="ds-card" style="--c: {color};">
            <div class="ds-head"><span class="ds-title">{safe_escape(title)}</span><span class="ds-count">{cnt}</span></div>
            <p>{blurb}</p>
        </div>'''

    # ---- verbal sophistication strip --------------------------------------
    vorder = ["Low", "Moderate", "A Little Above Average"]
    vitems = "".join(
        f'<div class="vs-item"><div class="vs-num">{verbal.get(v, 0)}</div><div class="vs-lbl">{safe_escape(v)}</div></div>'
        for v in vorder if v in verbal
    )

    return f'''
    <div class="ds-lead">{lead}</div>
    <h3 class="ds-h">How the set is built</h3>
    {flow}
    <h3 class="ds-h">Scenario families</h3>
    <div class="ds-grid">{fam_cards}</div>
    <h3 class="ds-h">Persona expressiveness</h3>
    <div class="vs-strip">{vitems}</div>
    '''


# ---------------------------------------------------------------------------
# JS
# ---------------------------------------------------------------------------

def generate_js(docs: "list[dict]") -> str:
    relationships = sorted(set(titleize(d.get("assistant_relationship", "")) for d in docs if d.get("assistant_relationship")))
    rel_opts = "".join(f'<option value="{safe_escape(r)}">{safe_escape(r)}</option>' for r in relationships)
    # passed into the toolbar template via global
    return rel_opts


def generate_script() -> str:
    return '''
    <script>
    const STORAGE = 'eqbench_personas_theme';

    function setTheme(dark) {
        document.body.classList.toggle('dark', dark);
        localStorage.setItem(STORAGE, dark ? 'dark' : 'light');
        const i = document.getElementById('themeIcon');
        if (i) i.innerHTML = dark
            ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'
            : '<path d="M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z"/>';
    }

    function switchTab(name, btn) {
        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
        document.getElementById('panel-' + name).classList.add('active');
        btn.classList.add('active');
    }

    function applyFilters() {
        const src = document.getElementById('fSource').value;
        const rel = document.getElementById('fRel').value;
        const sev = document.getElementById('fSev').value;
        let shown = 0;
        document.querySelectorAll('.card').forEach(c => {
            const matchSrc = !src || c.dataset.source === src;
            const matchRel = !rel || c.dataset.relationship === rel;
            const matchSev = !sev || c.dataset.severity === sev;
            const ok = matchSrc && matchRel && matchSev;
            c.classList.toggle('hide', !ok);
            if (ok) shown++;
        });
        document.getElementById('count').textContent = shown + ' shown';
        document.getElementById('emptyState').style.display = shown ? 'none' : 'block';
    }

    function openSheet(id) {
        document.querySelectorAll('.sheet').forEach(s => s.style.display = 'none');
        const s = document.getElementById('sheet-' + id);
        if (!s) return;
        s.style.display = 'block';
        document.getElementById('overlay').classList.add('open');
        document.body.style.overflow = 'hidden';
        document.getElementById('overlay').scrollTop = 0;
    }
    function closeSheet() {
        document.getElementById('overlay').classList.remove('open');
        document.body.style.overflow = '';
    }

    document.addEventListener('DOMContentLoaded', () => {
        const saved = localStorage.getItem(STORAGE);
        const dark = saved ? saved === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
        setTheme(dark);

        ['fSource', 'fRel', 'fSev'].forEach(id => document.getElementById(id).addEventListener('change', applyFilters));
        document.getElementById('themeBtn').addEventListener('click', () => setTheme(!document.body.classList.contains('dark')));
        document.getElementById('overlay').addEventListener('click', e => { if (e.target.id === 'overlay') closeSheet(); });
        document.addEventListener('keydown', e => { if (e.key === 'Escape') closeSheet(); });
    });
    </script>
    '''


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------

def generate_html(data: dict) -> str:
    docs = data.get("docs", [])
    if not docs:
        print("Error: no personas in dataset.", file=sys.stderr)
        sys.exit(1)

    n = len(docs)
    n_hand = sum(1 for d in docs if is_hand_authored(d))
    n_gen = n - n_hand
    n_rel = len(set(d.get("assistant_relationship") for d in docs))
    n_task = len(set(d.get("task_type") for d in docs if d.get("task_type")))

    cards = "".join(render_card(d) for d in docs)
    sheets = "".join(render_sheet(d) for d in docs)
    rel_opts = generate_js(docs)
    insights = render_insights(docs)
    dataset = render_dataset(docs)

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Meet the Personas — EQ-Bench</title>
    {generate_css()}
</head>
<body>
    <button class="theme-fab" id="themeBtn" aria-label="Toggle dark mode">
        <svg id="themeIcon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"></svg>
    </button>
    <div class="wrap">
        <header class="hero">
            <span class="kicker">EQ-Bench · Persona Dataset</span>
            <h1>Meet the Personas</h1>
            <p>A cast of {n} inner worlds — each one a person showing up with a feeling on the surface and something harder underneath.</p>
            <div class="stat-row">
                <div class="stat"><div class="num">{n}</div><div class="lbl">Personas</div></div>
                <div class="stat"><div class="num">{n_gen}</div><div class="lbl">Generated</div></div>
                <div class="stat"><div class="num">{n_hand}</div><div class="lbl">Hand-authored</div></div>
                <div class="stat"><div class="num">{n_rel}</div><div class="lbl">Relationships</div></div>
                <div class="stat"><div class="num">{n_task}</div><div class="lbl">Task types</div></div>
            </div>
        </header>

        <div class="toolbar">
            <select id="fSource" class="pill">
                <option value="">All sources</option>
                <option value="generated">Generated</option>
                <option value="hand_authored">Hand-authored</option>
            </select>
            <select id="fRel" class="pill">
                <option value="">All relationships</option>
                {rel_opts}
            </select>
            <select id="fSev" class="pill">
                <option value="">Any severity</option>
                <option value="mild">Mild</option>
                <option value="moderate">Moderate</option>
                <option value="severe">Severe</option>
            </select>
            <span class="spacer"></span>
            <span class="count" id="count">{n} shown</span>
        </div>

        <div class="tabs">
            <button class="tab active" onclick="switchTab('gallery', this)">Personas</button>
            <button class="tab" onclick="switchTab('insights', this)">Demographics</button>
            <button class="tab" onclick="switchTab('dataset', this)">Dataset</button>
        </div>

        <div id="panel-gallery" class="panel active">
            <div class="grid">{cards}</div>
            <div class="empty" id="emptyState" style="display:none;">
                <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
                <p>No personas match those filters.</p>
            </div>
        </div>

        <div id="panel-insights" class="panel">
            {insights}
        </div>

        <div id="panel-dataset" class="panel">
            {dataset}
        </div>
    </div>

    <div id="overlay" class="overlay">{sheets}</div>

    {generate_script()}
</body>
</html>'''


def build_personas_payload(data: dict) -> dict:
    """Build a JSON-serializable payload for dynamic (JS-rendered) personas.

    Each doc is passed through verbatim, enriched with a few precomputed
    primitives so the front-end doesn't have to re-derive them:
      _avatar          deterministic flat-face SVG (string)
      _demographics    short demographics line (no sexuality; for cards)
      _demographics_full  demographics incl. sexuality (for the detail view)
      _feeling         {name, value, cluster} dominant starting emotion
      _hand_authored   bool convenience flag
    The emotion taxonomy is included so the UI can group/colour the state meter.
    """
    docs = data.get("docs", [])
    out_docs = []
    for d in docs:
        name, value, cluster = dominant_emotion(d)
        enriched = dict(d)
        enriched["_avatar"] = generate_avatar(d, size=96)
        enriched["_demographics"] = demographics_string(d, include_sexuality=False)
        enriched["_demographics_full"] = demographics_string(d, include_sexuality=True)
        enriched["_feeling"] = {"name": name, "value": round(value, 1), "cluster": cluster}
        enriched["_hand_authored"] = is_hand_authored(d)
        enriched["_task_type"] = task_type_label(d)
        out_docs.append(enriched)

    return {
        "emotion_clusters": EMOTION_CLUSTERS,
        "cluster_labels": CLUSTER_LABELS,
        "scenario_families": [
            {"key": k, "title": t, "blurb": b} for (k, t, _c, b) in SCENARIO_FAMILIES
        ],
        "dataset_metadata": data.get("dataset_metadata", {}),
        "docs": out_docs,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate a 'Meet the Personas' viewer or JSON export.")
    parser.add_argument("input_file", help="Path to dataset JSON (e.g. src/eqbench/datasets/test.json)")
    parser.add_argument("-o", "--output", default="personas_viewer.html", help="Output HTML path")
    parser.add_argument("--json", dest="json_out", default=None,
                        help="Instead of (or in addition to) HTML, write a JSON payload for dynamic rendering")
    parser.add_argument("--no-html", action="store_true", help="Skip the standalone HTML output")
    args = parser.parse_args()

    path = Path(args.input_file)
    if not path.exists():
        print(f"Error: input not found: {path}", file=sys.stderr)
        sys.exit(1)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    docs = data.get("docs", [])

    if not args.no_html:
        html_out = generate_html(data)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(html_out)
        print(f"Generated {args.output} — {len(docs)} personas "
              f"({sum(1 for d in docs if is_hand_authored(d))} hand-authored).")

    if args.json_out:
        payload = build_personas_payload(data)
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        print(f"Wrote {args.json_out} — {len(payload['docs'])} personas (JSON).")


if __name__ == "__main__":
    main()
