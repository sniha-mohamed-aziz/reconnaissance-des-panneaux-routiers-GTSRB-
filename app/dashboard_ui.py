"""BMW M-inspired cockpit UI for Streamlit (presentation only).

Renders prediction results using existing backend outputs.
No ML inference, no backend changes.
"""
from __future__ import annotations

import base64
import html
import math
import textwrap
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

SPEED_SIGN_CLASSES = {"0", "1", "2", "3", "4", "5", "6", "7", "8"}


def extract_speed_limit(class_name: str | None, class_id: Any = None) -> int | None:
    if class_name:
        m = re.search(r"(\d{2,3})\s*km\s*/\s*h", str(class_name), flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
    mapping = {"0": 20, "1": 30, "2": 50, "3": 60, "4": 70, "5": 80, "6": 80, "7": 100, "8": 120}
    sid = str(class_id) if class_id is not None else None
    return mapping.get(sid)


def is_speed_sign(class_id: Any, class_name: str | None = None) -> bool:
    sid = str(class_id) if class_id is not None else ""
    if sid in SPEED_SIGN_CLASSES:
        return True
    if class_name:
        return bool(re.search(r"limite\s+de\s+vitesse|fin\s+de\s+limitation", str(class_name), flags=re.IGNORECASE))
    return False


def is_end_of_speed_limit(class_id: Any, class_name: str | None = None) -> bool:
    sid = str(class_id) if class_id is not None else ""
    if sid == "6":
        return True
    if class_name:
        return bool(re.search(r"fin\s+de\s+limitation", str(class_name), flags=re.IGNORECASE))
    return False


def sign_image_data_uri(project_root: Path, class_id: Any) -> str | None:
    sid_raw = str(class_id)
    sid = str(int(sid_raw)) if sid_raw.strip().lstrip("-").isdigit() else sid_raw
    candidates = [project_root / "data" / "raw" / "Meta" / f"{sid}.png"]
    if sid.isdigit():
        candidates.append(project_root / "data" / "raw" / "Meta" / f"{int(sid):02d}.png")
    for p in candidates:
        if p and p.exists():
            data = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{data}"
    return None


def _status_color(status: str) -> str:
    s = (status or "").upper()
    if s == "DETECTED":
        return "#7CFF9B"
    if s == "ERROR":
        return "#FF5A6A"
    return "#FFCC66"


def _escape(text: Any) -> str:
    return html.escape("" if text is None else str(text))


def inject_cockpit_css() -> None:
    # Must run on EVERY rerun (Streamlit re-executes scripts). Never gate with session_state.
    css = textwrap.dedent(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;800&family=Rajdhani:wght@500;600;700&display=swap');

:root {
  --bm-bg: #06080c;
  --bm-panel: #0b0f15;
  --bm-panel2: #10151d;
  --bm-line: rgba(170, 190, 220, 0.16);
  --bm-text: #edf3fb;
  --bm-muted: #93a3b8;
  --bm-blue: #4aa3ff;
  --bm-cyan: #74d7ff;
  --bm-red: #e84a5a;
  --bm-purple: #7d6bff;
}

.stApp {
  background: radial-gradient(1200px 500px at 50% -10%, #151b26 0%, #07090d 45%, #040507 100%);
  color: var(--bm-text);
}
.stApp header { background: transparent; }
.block-container { padding-top: 0.6rem; padding-bottom: 0.6rem; max-width: 1700px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0a0d13 0%, #07090f 100%); border-right: 1px solid rgba(120,150,200,.10); }
[data-testid="stSidebar"] * { color: #dbe6f7; }
footer { visibility: hidden; }

/* Generic cards (used elsewhere in app) */
.card {
  background: linear-gradient(180deg, rgba(20,26,36,.78), rgba(10,13,19,.84));
  border: 1px solid rgba(120,150,200,.14);
  border-radius: 14px;
  padding: 12px 14px;
  box-shadow: 0 8px 24px rgba(0,0,0,.28);
}
.muted { color: var(--bm-muted); }

/* ====== COMPACT BMW CLUSTER ====== */
.bm-cluster {
  position: relative;
  width: 100%;
  max-height: calc(100vh - 110px);
  min-height: 520px;
  margin: 0 0 10px 0;
  padding: 10px 14px 8px 14px;
  border-radius: 22px;
  background:
  linear-gradient(180deg, rgba(34,40,52,.35), rgba(0,0,0,0) 18%),
  linear-gradient(180deg, #141922 0%, #0a0d13 35%, #07090d 100%);
  border: 1px solid rgba(140,165,200,.18);
  box-shadow: 0 18px 40px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.05);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-sizing: border-box;
}
.bm-cluster::before {
  content:""; position:absolute; inset:0; pointer-events:none;
  background:
  radial-gradient(600px 180px at 20% 0%, rgba(74,163,255,.10), transparent 65%),
  radial-gradient(500px 160px at 80% 0%, rgba(232,74,90,.08), transparent 65%);
}
.bm-topbar {
  position: relative;
  display: flex; align-items: center; justify-content: space-between;
  gap: 10px; padding: 2px 4px 8px 4px;
  border-bottom: 1px solid rgba(150,170,200,.10);
  min-height: 34px;
}
.bm-topbar-left { display:flex; align-items:center; gap:10px; }
.bm-m {
  display:flex; gap:2px; align-items:center; font-family:'Orbitron',sans-serif; font-weight:800;
  font-size: 13px; letter-spacing: 1px; color:#dfe8f5;
}
.bm-m i { display:inline-block; width:10px; height:10px; transform:skewX(-18deg); border-radius:1px; }
.bm-m i.b{background:#63cfff;} .bm-m i.p{background:#5e63ff;} .bm-m i.r{background:#ff4658;}
.bm-title {
  font-family:'Rajdhani',sans-serif; font-weight:700; font-size:13px; letter-spacing:2.4px;
  color:#aebbd0; text-transform:uppercase;
}
.bm-topbar-right { display:flex; align-items:center; gap:14px; font-family:'Rajdhani',sans-serif; font-size:12px; letter-spacing:1.6px; color:#98a9bf; text-transform:uppercase; }
.bm-mode { color:#ffd7dc; }
.bm-dot { width:7px; height:7px; border-radius:50%; background:#5cff8d; box-shadow:0 0 8px rgba(92,255,141,.8); display:inline-block; margin-right:6px; vertical-align:middle; }

.bm-main {
  position: relative;
  flex: 1 1 auto;
  min-height: 0;
  display: grid;
  grid-template-columns: 25% 40% 25%;
  justify-content: space-between;
  align-items: stretch;
  gap: 10px;
  padding: 10px 4px 6px 4px;
}
.bm-gauge, .bm-center {
  min-width: 0;
  min-height: 0;
  border-radius: 16px;
  background: linear-gradient(180deg, rgba(18,23,32,.35), rgba(8,10,14,.15));
  border: 1px solid rgba(130,150,180,.08);
  padding: 8px 10px;
  display:flex; flex-direction:column; justify-content:space-between;
}
.bm-gauge-label {
  font-family:'Rajdhani',sans-serif; font-size:11px; letter-spacing:2px; color:#8fa1b8; text-transform:uppercase;
  display:flex; justify-content:space-between; align-items:center; margin-bottom:2px;
}
.bm-gauge-label .r { color:#6f8098; }
.bm-gauge-svg-wrap { flex:1 1 auto; min-height:0; display:flex; align-items:center; justify-content:center; padding:2px 0; }
.bm-gauge-svg { width:100%; max-width:340px; height:auto; max-height:100%; display:block; }
.bm-digital {
  text-align:center; font-family:'Orbitron',sans-serif; color:#eef5ff;
  line-height:1; margin-top:2px;
}
.bm-digital .val { font-size: clamp(22px, 2.4vw, 34px); font-weight:800; letter-spacing:1px; }
.bm-digital .unit { font-family:'Rajdhani',sans-serif; font-size:12px; letter-spacing:2px; color:#9aacbf; margin-top:4px; }
.bm-subnote {
  margin-top:6px; text-align:center; font-family:'Rajdhani',sans-serif; font-size:11px; color:#7f91a8; letter-spacing:1px; text-transform:uppercase;
  min-height: 14px;
}

/* center */
.bm-center {
  background: linear-gradient(180deg, rgba(16,21,30,.25), rgba(6,8,12,.10));
  border-color: rgba(120,150,190,.10);
  align-items:center; justify-content:flex-start; padding: 8px 12px;
}
.bm-center-title {
  width:100%; display:flex; justify-content:space-between; align-items:center;
  font-family:'Rajdhani',sans-serif; font-size:11px; letter-spacing:2px; color:#8fa1b8; text-transform:uppercase;
  margin-bottom:4px;
}
.bm-sign-area {
  flex: 1 1 auto; min-height:0; width:100%; display:flex; align-items:center; justify-content:center;
  padding: 6px 0;
}
.bm-sign-frame {
  width: min(240px, 62%); max-width: 240px; aspect-ratio: 1/1; max-height: 100%;
  border-radius: 18px;
  background: radial-gradient(circle at 35% 30%, #1b2230, #0a0d13 70%);
  border: 1px solid rgba(130,155,190,.18);
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.02), 0 10px 24px rgba(0,0,0,.35);
  display:flex; align-items:center; justify-content:center; padding: 14px;
  position: relative;
}
.bm-sign-frame.detected {
  box-shadow: inset 0 0 0 1px rgba(116,215,255,.18), 0 0 0 1px rgba(116,215,255,.10), 0 0 28px rgba(74,163,255,.12);
}
.bm-sign-frame img { width:100%; height:100%; object-fit:contain; filter: drop-shadow(0 8px 14px rgba(0,0,0,.55)); }
.bm-sign-empty {
  width:100%; height:100%; border-radius:12px; border:1px dashed rgba(140,160,190,.22);
  display:flex; flex-direction:column; align-items:center; justify-content:center; gap:8px;
  color:#7f91a8; font-family:'Rajdhani',sans-serif; text-transform:uppercase; letter-spacing:2px; font-size:12px;
}
.bm-sign-empty .icon { font-family:'Orbitron',sans-serif; font-size:24px; color:#5f7188; letter-spacing:1px; }
.bm-sign-name {
  font-family:'Rajdhani',sans-serif; font-weight:700; font-size: clamp(16px, 1.6vw, 24px);
  color:#f1f6fd; text-align:center; line-height:1.15; letter-spacing:0.5px;
  max-width: 95%;
  min-height: 2.4em;
  display:flex; align-items:center; justify-content:center;
}
.bm-sign-meta {
  margin-top: 2px; font-family:'Rajdhani',sans-serif; font-size:13px; color:#9aacbf;
  letter-spacing:1.2px; text-transform:uppercase; text-align:center;
}
.bm-detect-pill {
  margin-top: 8px;
  display:inline-flex; align-items:center; gap:8px;
  padding: 5px 12px; border-radius: 999px;
  border: 1px solid rgba(130,155,190,.18);
  background: rgba(255,255,255,.02);
  font-family:'Rajdhani',sans-serif; font-weight:700; font-size:12px; letter-spacing:1.8px; text-transform:uppercase;
}
.bm-detect-pill .dot { width:7px; height:7px; border-radius:50%; background: currentColor; box-shadow:0 0 10px currentColor; }
.bm-limit {
  margin-top: 8px; font-family:'Orbitron',sans-serif; font-size:13px; color:#ffd9de;
  letter-spacing:1px; padding:5px 10px; border-radius:8px;
  background: rgba(232,74,90,.08); border:1px solid rgba(232,74,90,.22);
}

/* bottom strip */
.bm-strip {
  position: relative;
  margin-top: 6px;
  min-height: 38px;
  display:grid; grid-template-columns: 1fr 1fr 1fr 1.2fr;
  gap: 10px; align-items:center;
  padding: 7px 10px;
  border-radius: 10px;
  background: linear-gradient(180deg, rgba(10,13,18,.65), rgba(7,9,13,.85));
  border: 1px solid rgba(130,150,180,.10);
  font-family:'Rajdhani',sans-serif;
}
.bm-strip-item { display:flex; align-items:baseline; gap:8px; min-width:0; }
.bm-strip-item .k { font-size:10px; letter-spacing:1.6px; color:#8395aa; text-transform:uppercase; white-space:nowrap; }
.bm-strip-item .v { font-size:14px; font-weight:700; color:#eaf1fa; letter-spacing:0.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bm-strip-item .v.ok { color:#86ffab; }
.bm-strip-item .v.warn { color:#ffd37a; }
.bm-strip-item .v.err { color:#ff7a88; }
.bm-confidence { display:flex; align-items:center; gap:10px; }
.bm-conf-track { flex:1; height:5px; background:rgba(255,255,255,.07); border-radius:999px; overflow:hidden; min-width:60px; }
.bm-conf-fill { height:100%; background:linear-gradient(90deg,#4aa3ff,#74d7ff); border-radius:999px; box-shadow:0 0 10px rgba(116,215,255,.25); }

/* compact streamlit metric/cards spacing */
div[data-testid="stMetric"] {
  background: rgba(16, 22, 34, 0.70);
  border: 1px solid rgba(120,150,200,.12);
  border-radius: 12px; padding: 8px 10px;
}
div[data-testid="stMetric"] label { color: #9fb0c8 !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f2f7ff !important; font-size: 1.4rem; }
.stButton>button {
  background: linear-gradient(90deg, #224a9a, #356fca);
  color: white; border: 1px solid rgba(99,160,255,.25); border-radius: 8px; font-weight: 600;
}

@media (max-width: 1200px) {
  .bm-cluster { min-height: 480px; max-height: none; }
  .bm-main { grid-template-columns: 26% 42% 26%; gap: 8px; }
  .bm-gauge-svg { max-width: 280px; }
}
@media (max-width: 900px) {
  .bm-cluster { min-height: auto; max-height: none; padding: 10px; }
  .bm-main { grid-template-columns: 1fr; gap: 10px; }
  .bm-gauge, .bm-center { min-height: 280px; }
  .bm-gauge-svg { max-width: 320px; }
  .bm-strip { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 600px) {
  .bm-strip { grid-template-columns: 1fr; gap: 6px; }
  .bm-topbar { flex-direction:column; align-items:flex-start; }
  .bm-topbar-right { flex-wrap:wrap; gap:8px; }
  .bm-sign-frame { width: min(220px, 78%); }
}
</style>
""").strip()
    # Use markdown for <style> (st.html sanitization may strip style tags). Dedented to avoid code blocks.
    st.markdown(css, unsafe_allow_html=True)


def _arc_path(cx: float, cy: float, r: float, start_deg: float, end_deg: float) -> str:
    x1 = cx + r * math.cos(math.radians(start_deg))
    y1 = cy + r * math.sin(math.radians(start_deg))
    x2 = cx + r * math.cos(math.radians(end_deg))
    y2 = cy + r * math.sin(math.radians(end_deg))
    # sweep 1 for clockwise in SVG coords (y down)
    delta = (end_deg - start_deg) % 360
    large = 1 if delta > 180 else 0
    return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large} 1 {x2:.2f} {y2:.2f}"


def _speedometer_svg(display_kmh: int | None, *, max_kmh: int = 160) -> str:
    # Angles: -220 (left low) to +40 (right low) in standard math coords; convert to SVG by using sin/cos directly.
    start, end = -220.0, 40.0
    cx, cy, r = 100.0, 100.0, 78.0
    val = 0 if display_kmh is None else max(0, min(display_kmh, max_kmh))
    pct = val / max_kmh
    ang = start + (end - start) * pct

    # ticks
    ticks = []
    for i in range(0, max_kmh + 1, 10):
        a = start + (end - start) * (i / max_kmh)
        rad = math.radians(a)
        major = (i % 20 == 0)
        r1 = r + 2
        r2 = r - (9 if major else 5)
        x1, y1 = cx + r1 * math.cos(rad), cy + r1 * math.sin(rad)
        x2, y2 = cx + r2 * math.cos(rad), cy + r2 * math.sin(rad)
        col = "#d7e3f3" if major else "#7f93aa"
        sw = 1.8 if major else 1.0
        op = 0.95 if major else 0.55
        ticks.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{sw}" opacity="{op}" stroke-linecap="butt"/>')
        if major:
            tx = cx + (r - 18) * math.cos(rad)
            ty = cy + (r - 18) * math.sin(rad)
            ticks.append(f'<text x="{tx:.1f}" y="{ty+3:.1f}" text-anchor="middle" font-size="8" fill="#aebed3" font-family="Rajdhani,Arial,sans-serif">{i}</text>')

    # active arc (blue) and redline tail not typical for speed but add subtle M accent near top end
    arc_bg = _arc_path(cx, cy, r, start, end)
    arc_active = _arc_path(cx, cy, r, start, ang)
    arc_accent = _arc_path(cx, cy, r - 4, end - 18, end)
    # needle
    rad = math.radians(ang)
    nx, ny = cx + (r - 14) * math.cos(rad), cy + (r - 14) * math.sin(rad)
    bx1 = cx + 8 * math.cos(rad + math.pi / 2)
    by1 = cy + 8 * math.sin(rad + math.pi / 2)
    bx2 = cx + 8 * math.cos(rad - math.pi / 2)
    by2 = cy + 8 * math.sin(rad - math.pi / 2)

    return f"""<svg class="bm-gauge-svg" viewBox="0 0 200 170" xmlns="http://www.w3.org/2000/svg" aria-label="Speedometer">
<defs>
<linearGradient id="spdA" x1="0%" y1="0%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#3d86df"/><stop offset="100%" stop-color="#79dbff"/>
</linearGradient>
</defs>
<path d="{arc_bg}" fill="none" stroke="rgba(140,160,185,0.20)" stroke-width="5" stroke-linecap="butt"/>
<path d="{arc_active}" fill="none" stroke="url(#spdA)" stroke-width="5" stroke-linecap="butt"/>
<path d="{arc_accent}" fill="none" stroke="#e84a5a" stroke-width="2.5" stroke-linecap="butt" opacity="0.9"/>
{''.join(ticks)}
<polygon points="{nx:.1f},{ny:.1f} {bx1:.1f},{by1:.1f} {bx2:.1f},{by2:.1f}" fill="#f0f4fa"/>
<circle cx="{cx}" cy="{cy}" r="9" fill="#141922" stroke="#aeb9c9" stroke-width="1.5"/>
<circle cx="{cx}" cy="{cy}" r="2.5" fill="#e84a5a"/>
</svg>
"""


def _rpm_svg(active: bool) -> str:
    # 0..8 x1000 rpm. Show a moderate idle/ready needle when active, low when waiting.
    start, end = -220.0, 40.0
    cx, cy, r = 100.0, 100.0, 78.0
    max_rpm = 8
    # Visual-only needle position (not real engine RPM). Active -> ~2.2k, else ~0.8k.
    rpm_val = 2.2 if active else 0.8
    pct = rpm_val / max_rpm
    ang = start + (end - start) * pct

    ticks = []
    for i in range(0, max_rpm + 1):
        a = start + (end - start) * (i / max_rpm)
        rad = math.radians(a)
        major = True
        r1 = r + 2
        r2 = r - 10
        is_red = i >= 6
        col = "#e85a68" if is_red else "#d7e3f3"
        ticks.append(f'<line x1="{cx + r1*math.cos(rad):.1f}" y1="{cy + r1*math.sin(rad):.1f}" x2="{cx + r2*math.cos(rad):.1f}" y2="{cy + r2*math.sin(rad):.1f}" stroke="{col}" stroke-width="2" opacity="0.95"/>')
        tx = cx + (r - 20) * math.cos(rad)
        ty = cy + (r - 20) * math.sin(rad)
        tcol = "#ff8a95" if is_red else "#b8c8da"
        ticks.append(f'<text x="{tx:.1f}" y="{ty+3:.1f}" text-anchor="middle" font-size="9" fill="{tcol}" font-family="Rajdhani,Arial,sans-serif" font-weight="700">{i}</text>')
        # minor ticks
        if i < max_rpm:
            for j in range(1, 5):
                aa = start + (end - start) * ((i + j/5) / max_rpm)
                rr = math.radians(aa)
                minor_red = (i + j/5) >= 6
                mcol = "#d46a74" if minor_red else "#7f93aa"
                ticks.append(f'<line x1="{cx + (r+1)*math.cos(rr):.1f}" y1="{cy + (r+1)*math.sin(rr):.1f}" x2="{cx + (r-5)*math.cos(rr):.1f}" y2="{cy + (r-5)*math.sin(rr):.1f}" stroke="{mcol}" stroke-width="0.9" opacity="0.6"/>')

    arc_bg = _arc_path(cx, cy, r, start, end)
    arc_normal = _arc_path(cx, cy, r, start, start + (end - start) * (6 / max_rpm))
    arc_red = _arc_path(cx, cy, r, start + (end - start) * (6 / max_rpm), end)
    arc_active = _arc_path(cx, cy, r - 4, start, ang)
    rad = math.radians(ang)
    nx, ny = cx + (r - 14) * math.cos(rad), cy + (r - 14) * math.sin(rad)
    bx1 = cx + 8 * math.cos(rad + math.pi / 2)
    by1 = cy + 8 * math.sin(rad + math.pi / 2)
    bx2 = cx + 8 * math.cos(rad - math.pi / 2)
    by2 = cy + 8 * math.sin(rad - math.pi / 2)

    return f"""<svg class="bm-gauge-svg" viewBox="0 0 200 170" xmlns="http://www.w3.org/2000/svg" aria-label="RPM tachometer">
<defs>
<linearGradient id="rpmA" x1="0%" y1="0%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#4aa3ff"/><stop offset="70%" stop-color="#74d7ff"/><stop offset="100%" stop-color="#ffb36a"/>
</linearGradient>
</defs>
<path d="{arc_bg}" fill="none" stroke="rgba(140,160,185,0.18)" stroke-width="5"/>
<path d="{arc_normal}" fill="none" stroke="rgba(120,170,220,0.28)" stroke-width="2"/>
<path d="{arc_red}" fill="none" stroke="rgba(232,74,90,0.55)" stroke-width="2.5"/>
<path d="{arc_active}" fill="none" stroke="url(#rpmA)" stroke-width="4" stroke-linecap="butt"/>
{''.join(ticks)}
<polygon points="{nx:.1f},{ny:.1f} {bx1:.1f},{by1:.1f} {bx2:.1f},{by2:.1f}" fill="#f0f4fa"/>
<circle cx="{cx}" cy="{cy}" r="9" fill="#141922" stroke="#aeb9c9" stroke-width="1.5"/>
<circle cx="{cx}" cy="{cy}" r="2.5" fill="#e84a5a"/>
<text x="100" y="150" text-anchor="middle" font-size="7" fill="#8698ae" font-family="Rajdhani,Arial,sans-serif" letter-spacing="1.5">1/MIN x1000</text>
</svg>
"""


def render_bmw_cockpit(
    *,
    prediction: dict | None,
    status: str,
    confidence_pct: float | None,
    inference_ms: float | None,
    model_name: str | None,
    model_loaded: bool,
    last_update: datetime | None,
    project_root: Path,
    sign_image_uri: str | None = None,
) -> None:
    inject_cockpit_css()

    pred = prediction or {}
    class_id = pred.get("class_id")
    class_name = pred.get("class_name")
    speed_limit = extract_speed_limit(class_name, class_id) if pred else None

    speed_display = speed_limit  # show detected limit on speedometer (clear label)
    speed_text = str(speed_display) if speed_display is not None else "--"
    speed_unit_label = "LIMIT KM/H" if speed_display is not None else "KM/H"

    conf = max(0.0, min(100.0, float(confidence_pct))) if confidence_pct is not None else None
    conf_text = f"{conf:.1f}%" if conf is not None else "--"
    conf_width = conf if conf is not None else 0.0

    status = (status or "WAITING").upper()
    status_color = _status_color(status)
    model_status = "ONLINE" if model_loaded else "OFFLINE"
    model_cls = "ok" if model_loaded else "err"
    ts = last_update.strftime("%H:%M:%S") if last_update else "--:--:--"
    inference_txt = f"{inference_ms:.0f} ms" if inference_ms is not None else "--"

    sign_uri = sign_image_uri or (sign_image_data_uri(project_root, class_id) if class_id is not None else None)
    safe_name = _escape(class_name) if class_name else "En attente de détection"
    safe_class = _escape(class_id) if class_id is not None else "--"
    safe_model = _escape(model_name or "Aucun")

    # Visual-only RPM needle: active when detected, idle otherwise.
    rpm_active = status == "DETECTED" and pred is not None
    rpm_digital = "2.2" if rpm_active else "0.8"

    sign_inner = (
        f'<img src="{sign_uri}" alt="Panneau détecté" />'
        if sign_uri
        else '<div class="bm-sign-empty"><div class="icon">GTSRB</div><div>Aucun signal</div></div>'
    )
    frame_class = "bm-sign-frame detected" if (status == "DETECTED" and pred) else "bm-sign-frame"

    limit_html = ""
    if speed_limit is not None:
        limit_html = f'<div class="bm-limit">LIMIT {speed_limit} KM/H</div>'
    elif pred:
        limit_html = '<div class="bm-sign-meta" style="margin-top:8px;">Aucune limite de vitesse associée</div>'

    status_label = {
        "DETECTED": "SIGN DETECTED",
        "WAITING": "WAITING",
        "ERROR": "ERROR",
    }.get(status, _escape(status))

    html_block = f"""<div class="bm-cluster">
<div class="bm-topbar">
<div class="bm-topbar-left">
<div class="bm-m"><i class="b"></i><i class="p"></i><i class="r"></i><span style="margin-left:6px;">M</span></div>
<div class="bm-title">Traffic Sign Recognition</div>
</div>
<div class="bm-topbar-right">
<span class="bm-mode">SPORT</span>
<span><span class="bm-dot"></span>GTSRB</span>
<span>{safe_model}</span>
</div>
</div>

<div class="bm-main">
<div class="bm-gauge">
<div class="bm-gauge-label"><span>RPM</span><span class="r">x1000</span></div>
<div class="bm-gauge-svg-wrap">
{_rpm_svg(rpm_active)}
</div>
<div class="bm-digital">
<div class="val">{rpm_digital}</div>
<div class="unit">RPM x1000</div>
</div>
<div class="bm-subnote">Engine state: simulated</div>
</div>

<div class="bm-center">
<div class="bm-center-title"><span>Traffic Sign Assist</span><span>Camera / AI</span></div>
<div class="bm-sign-area">
<div class="{frame_class}">
{sign_inner}
</div>
</div>
<div class="bm-sign-name">{safe_name}</div>
<div class="bm-sign-meta">Class ID: {safe_class}</div>
<div class="bm-detect-pill" style="color:{status_color}; border-color:{status_color}40;">
<span class="dot"></span>{_escape(status_label)}
</div>
{limit_html}
</div>

<div class="bm-gauge">
<div class="bm-gauge-label"><span>Speed</span><span class="r">km/h</span></div>
<div class="bm-gauge-svg-wrap">
{_speedometer_svg(speed_display)}
</div>
<div class="bm-digital">
<div class="val">{_escape(speed_text)}</div>
<div class="unit">{_escape(speed_unit_label)}</div>
</div>
<div class="bm-subnote">Vehicle speed: -- km/h (not available)</div>
</div>
</div>

<div class="bm-strip">
<div class="bm-strip-item">
<span class="k">AI status</span>
<span class="v {model_cls}">{model_status}</span>
</div>
<div class="bm-strip-item">
<span class="k">Recognition</span>
<span class="v" style="color:{status_color};">{_escape(status)}</span>
</div>
<div class="bm-strip-item">
<span class="k">Last detection</span>
<span class="v">{_escape(ts)}</span>
</div>
<div class="bm-strip-item bm-confidence">
<span class="k">Confidence</span>
<div class="bm-conf-track"><div class="bm-conf-fill" style="width:{conf_width:.1f}%;"></div></div>
<span class="v">{_escape(conf_text)}</span>
<span class="k" style="margin-left:6px;">{_escape(inference_txt)}</span>
</div>
</div>
</div>
"""
    # Normalize: no indented lines (Markdown would turn them into code blocks).
    html_block = textwrap.dedent(html_block).strip()
    html_block = "\n".join(
        line.lstrip(" \t") if line.startswith(("    ", "\t")) else line
        for line in html_block.split("\n")
    )
    # Render as raw HTML component (not Markdown) to prevent code-block/text fallback.
    try:
        st.html(html_block)
    except Exception:
        # Fallback for older Streamlit versions
        st.markdown(html_block, unsafe_allow_html=True)
