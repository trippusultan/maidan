"""
Streamlit web application for the Football Analysis System — brand: Maidan (میدان).

Single-viewport, no-page-scroll layout: the whole app locks to 100vh. The
navbar and footer are fixed; the LEFT content column scrolls *internally*; the
RIGHT "Configure & run" rail is fixed. Match canvas is a contained,
object-fit:cover frame so it never blows the viewport.
"""
from __future__ import annotations

import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.join(_THIS_DIR, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import streamlit as st
import cv2

from fas.config import AnalysisConfig, Roster
from fas.pipeline import FootballAnalysisPipeline
from fas.visualization import draw_detections
from fas.config import TEAM_NAMES


INK = "#23211E"
SOFT = "#6E685F"
FAINT = "#A39C90"
BONE = "#F6F4EF"
PANEL = "#FBFAF6"
LINE = "#E6E2D9"
RED = "#B23A2E"
BLUE = "#335C7A"
ACCENT = "#5C6B4F"
GITHUB = "https://github.com/trippusultan"

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500&family=Inter:wght@300;400;500&display=swap');

#MainMenu {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ display: none; }}
footer {{ visibility: hidden; }}
html, body, .stApp {{ height: 100vh; overflow: hidden; background: {BONE}; }}
.stApp > .main .block-container {{ padding: 0 36px; max-width: 100%; height: 100vh; overflow: hidden; display: flex; flex-direction: column; }}
/* Root vertical block = flex column: navbar (flex:0) · columns (flex:1) · footer (flex:0) */
.block-container > .stVerticalBlock {{ flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }}
.stHorizontalBlock {{ flex: 1 1 auto; min-height: 0; align-items: stretch; }}
.stHorizontalBlock > div:first-child {{ overflow-y: auto; min-height: 0; padding-right: 8px; }}
.stHorizontalBlock > div:first-child::-webkit-scrollbar {{ width: 6px; }}
.stHorizontalBlock > div:first-child::-webkit-scrollbar-thumb {{ background: {LINE}; border-radius: 6px; }}
*, .st-* {{ font-family: 'Inter', system-ui, sans-serif !important; }}

.fx-navbar {{ display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid {LINE}; padding:16px 0 14px; }}
.fx-brand {{ font-family:'Fraunces',serif; font-size:22px; font-weight:500; color:{INK}; }}
.fx-brand .ur {{ color:{ACCENT}; font-size:13px; margin-left:8px; font-family:'Inter'; font-weight:400; }}
.fx-links a {{ color:{SOFT}; text-decoration:none; font-size:13px; margin-left:22px; }}
.fx-links a:hover {{ color:{INK}; }}

/* split fills remaining height; left scrolls internally */
.fx-split {{ flex: 1 1 auto; min-height: 0; display:grid; grid-template-columns: 1.5fr 1fr; gap:36px; padding:18px 0 14px; }}
.fx-left {{ min-height:0; overflow-y:auto; padding-right:8px; }}
.fx-left::-webkit-scrollbar {{ width:6px; }} .fx-left::-webkit-scrollbar-thumb {{ background:{LINE}; border-radius:6px; }}

.fx-hero {{ padding:4px 0 14px; }}
.fx-kicker {{ font-size:10px; letter-spacing:.24em; text-transform:uppercase; color:{ACCENT}; font-weight:500; margin:0 0 8px; }}
.fx-title {{ font-family:'Fraunces',serif; font-weight:400; font-size:34px; line-height:1.04; color:{INK}; margin:0; }}
.fx-lede {{ color:{SOFT}; font-size:13px; font-weight:300; max-width:560px; margin-top:8px; line-height:1.5; }}

.fx-section-label {{ font-size:10px; letter-spacing:.2em; text-transform:uppercase; color:{FAINT}; font-weight:500; margin:0 0 9px; }}
.fx-rule {{ border:0; border-top:1px solid {LINE}; margin:18px 0; }}

/* contained match canvas */
.fx-vid {{ aspect-ratio: 16/9; max-height: 30vh; overflow:hidden; border-radius:10px; border:1px solid {LINE}; background:#000; }}
.fx-vid video {{ width:100% !important; height:100% !important; object-fit:cover; }}

/* match card rows */
.fx-stat {{ display:flex; justify-content:space-between; align-items:baseline; padding:9px 0; border-bottom:1px solid {LINE}; }}
.fx-stat:last-child {{ border-bottom:0; }}
.fx-stat-k {{ font-size:12px; color:{SOFT}; }}
.fx-stat-v {{ font-family:'Fraunces',serif; font-size:22px; font-weight:400; color:{INK}; }}
.fx-stat-v small {{ font-size:11px; color:{FAINT}; font-family:'Inter'; margin-left:3px; }}
.fx-stat.red .fx-stat-v {{ color:{RED}; }} .fx-stat.blue .fx-stat-v {{ color:{BLUE}; }}

/* possession */
.fx-meter {{ height:3px; background:{LINE}; border-radius:3px; overflow:hidden; margin:8px 0 6px; }}
.fx-meter > i {{ display:block; height:100%; background:{ACCENT}; }}
.fx-poss-leg {{ display:flex; justify-content:space-between; font-size:11px; color:{SOFT}; }}
.fx-poss-leg b.red {{ color:{RED}; }} .fx-poss-leg b.blue {{ color:{BLUE}; }}

/* events timeline */
.fx-tl {{ border-left:1px solid {LINE}; margin-left:5px; padding-left:16px; }}
.fx-ev {{ position:relative; padding:0 0 11px; }}
.fx-ev::before {{ content:""; position:absolute; left:-21px; top:4px; width:8px; height:8px; border-radius:50%; background:{BONE}; border:2px solid {ACCENT}; }}
.fx-ev.goal::before {{ border-color:{RED}; }}
.fx-ev-t {{ font-size:10px; letter-spacing:.12em; text-transform:uppercase; color:{FAINT}; }}
.fx-ev-d {{ font-size:13px; color:{INK}; margin-top:1px; }}
.fx-ev.empty {{ color:{FAINT}; font-size:12px; font-style:italic; }}

/* ledger */
.fx-rows {{ font-size:13px; }}
.fx-row {{ display:flex; justify-content:space-between; padding:7px 0; border-bottom:1px solid {LINE}; color:{INK}; }}
.fx-row:last-child {{ border-bottom:0; }}
.fx-row .nm {{ font-weight:400; }} .fx-row .mt {{ color:{SOFT}; font-size:11px; margin-left:7px; }}
.fx-row .vl {{ color:{ACCENT}; font-variant-numeric:tabular-nums; }}

/* right rail panel */
.fx-panel {{ border:1px solid {LINE}; border-radius:14px; background:{PANEL}; padding:20px 18px; height:100%; overflow-y:auto; }}
.fx-panel h3 {{ font-family:'Fraunces',serif; font-weight:500; font-size:18px; margin:0 0 3px; color:{INK}; }}
.fx-panel .sub {{ font-size:11px; color:{SOFT}; margin-bottom:14px; }}
.fx-panel .fx-field {{ margin-bottom:11px; }}

/* buttons / widgets */
.stButton > button {{ background:{INK} !important; color:{BONE} !important; border:0 !important; border-radius:9px !important;
    font-weight:400 !important; padding:9px 18px !important; font-size:13px !important; width:100% !important; }}
.stButton > button:hover {{ background:{ACCENT} !important; }}
section[data-testid="stSidebar"] {{ display:none; }}
.stFileUploader {{ border:1px dashed {LINE} !important; border-radius:9px !important; background:transparent !important; padding:6px !important; }}
.stTextInput>div>div>input, .stSelectbox>div>div, .stNumberInput>div>div>input {{
    background:{BONE} !important; border:1px solid {LINE} !important; border-radius:7px !important; color:{INK} !important; }}
.stSlider>div>div {{ color:{ACCENT} !important; }}
.stImage>img {{ border-radius:9px; }}

/* footer */
.fx-footer {{ flex:0 0 auto; border-top:1px solid {LINE}; padding:11px 0 12px;
    display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:11px; color:{FAINT}; }}
.fx-footer a {{ color:{SOFT}; text-decoration:none; }} .fx-footer a:hover {{ color:{INK}; }}
.fx-footer .tag {{ font-style:italic; color:{SOFT}; }}
"""

st.set_page_config(page_title="Maidan — Football Analysis System",
                   page_icon="⚽", layout="wide", initial_sidebar_state="collapsed")


def _css():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def _safe(p):
    return os.path.exists(p) and os.path.getsize(p) > 0


def _name(pipe, roster, tid, team, jn):
    return roster.label(team, jn) if roster else f"{TEAM_NAMES[team]} #{jn if jn else '?'}"


_css()

# navbar
st.markdown(f'''
  <div class="fx-navbar" style="flex:0 0 auto">
    <div class="fx-brand">Maidan<span class="ur">میدان</span></div>
    <div class="fx-links"><a href="#analyse" class="sel">Analyse</a>
      <a href="#method">Method</a><a href="{GITHUB}" target="_blank" rel="noopener">GitHub</a></div>
  </div>
''', unsafe_allow_html=True)

left, right = st.columns([1.5, 1.0])

# RIGHT rail (fixed)
with right:
    st.markdown('<div class="fx-panel">', unsafe_allow_html=True)
    st.markdown('<h3>Configure &amp; run</h3><div class="sub">Upload a match clip and tune the model.</div>',
                unsafe_allow_html=True)
    video_file = st.file_uploader("Match video", type=["mp4", "avi", "mov", "mkv"])
    roster_file = st.file_uploader("Roster CSV (optional)", type=["csv"])
    model_name = st.selectbox("YOLO model", ["yolov5s.pt", "yolov5m.pt", "yolov5l.pt", "yolov5n.pt"])
    device = st.selectbox("Device", ["cpu", "cuda"])
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.35, 0.05)
    fps = st.number_input("Video FPS (fallback)", 1.0, 120.0, 30.0)
    run = st.button("Run analysis", type="primary", use_container_width=True)
    with st.expander("Roster CSV format"):
        st.code("team,jersey,name\nred,10,Lionel Messi\nblue,7,Cristiano Ronaldo")
        st.markdown('<p style="font-size:11px;color:#A39C90">team = red or blue.</p>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

if "results" not in st.session_state:
    st.session_state.results = None

if run and video_file is not None:
    work = os.path.join("output", "upload")
    os.makedirs(work, exist_ok=True)
    vpath = os.path.join(work, video_file.name)
    with open(vpath, "wb") as f:
        f.write(video_file.read())
    roster = None
    if roster_file is not None:
        rpath = os.path.join(work, "roster.csv")
        with open(rpath, "wb") as f:
            f.write(roster_file.read())
        try:
            roster = Roster.load(rpath)
        except Exception as e:
            st.warning(f"Could not parse roster CSV: {e}")
    cfg = AnalysisConfig(model_name=model_name, device=device, conf=conf,
                         fps=fps, out_dir=work, roster=roster)
    pipe = FootballAnalysisPipeline(cfg)
    t0 = time.time()
    with st.spinner("Analysing…"):
        summary = pipe.process_video(vpath)
    st.session_state.results = dict(pipe=pipe, summary=summary, cfg=cfg)
    st.success(f"Done in {time.time()-t0:.1f}s · {summary.get('frames')} frames")

# LEFT content (internally scrollable)
with left:
    st.markdown(f'''
    <div class="fx-hero">
      <p class="fx-kicker">Advanced Football Analysis System</p>
      <h1 class="fx-title">Read the match frame by frame.</h1>
      <p class="fx-lede">YOLOv5 detection, KMeans team classification, optical-flow camera
      compensation and SORT tracking, resolved to real-world metres for speed, distance
      and possession — with goal and foul events, and a red/blue pitch heatmap.</p>
    </div>
    ''', unsafe_allow_html=True)

    if st.session_state.results:
        pipe = st.session_state.results["pipe"]
        summary = st.session_state.results["summary"]
        cfg = st.session_state.results["cfg"]
        roster = cfg.roster
        td = summary.get("team_distance", {})
        tp = summary.get("team_possession", {})
        n_goals = summary.get("n_goals", 0)
        n_fouls = summary.get("n_fouls", 0)
        av = os.path.join(cfg.out_dir, "annotated_output.mp4")
        heat_p = os.path.join(cfg.out_dir, "heatmap.png")
        dist_p = os.path.join(cfg.out_dir, "chart_distance.png")
        spd_p = os.path.join(cfg.out_dir, "chart_speed.png")
        poss_p = os.path.join(cfg.out_dir, "chart_possession.png")
        traj_p = os.path.join(cfg.out_dir, "trajectories.png")
        red_pct = tp.get(0, 0.0); blue_pct = tp.get(1, 0.0)
        meter_w = max(2, int(red_pct)) if (red_pct + blue_pct) > 0 else 0
        rows = []
        for so in pipe.metrics.players.values():
            if so.team not in (0, 1):
                continue
            jn = pipe._jerseys.get(so.track_id)
            rows.append((_name(pipe, roster, so.track_id, so.team, jn),
                         TEAM_NAMES[so.team], so.distance_m, so.max_speed_kmh))
        rows.sort(key=lambda r: -r[2])

        st.markdown('<p class="fx-section-label">Match canvas</p>', unsafe_allow_html=True)
        st.markdown('<div class="fx-vid">', unsafe_allow_html=True)
        if _safe(av):
            st.video(av)
        else:
            st.info("No annotated video — pipeline detected no players.")
        st.markdown('</div>', unsafe_allow_html=True)
        if _safe(heat_p):
            st.markdown('<p class="fx-section-label" style="margin-top:18px">Pitch heatmap · red vs blue</p>',
                        unsafe_allow_html=True)
            st.image(heat_p, use_container_width=True)

        st.markdown('<p class="fx-section-label" style="margin-top:18px">Match card</p>', unsafe_allow_html=True)
        st.markdown(f'''
          <div class="fx-stat"><span class="fx-stat-k">Players tracked</span><span class="fx-stat-v">{summary.get("n_players",0)}</span></div>
          <div class="fx-stat red"><span class="fx-stat-k">Red · distance</span><span class="fx-stat-v">{td.get(0,0):.0f}<small>m</small></span></div>
          <div class="fx-stat blue"><span class="fx-stat-k">Blue · distance</span><span class="fx-stat-v">{td.get(1,0):.0f}<small>m</small></span></div>
          <div class="fx-stat"><span class="fx-stat-k">Goals</span><span class="fx-stat-v">{n_goals}</span></div>
          <div class="fx-stat"><span class="fx-stat-k">Fouls (heuristic)</span><span class="fx-stat-v">{n_fouls}</span></div>
        ''', unsafe_allow_html=True)

        st.markdown('<p class="fx-section-label" style="margin-top:16px">Possession</p>', unsafe_allow_html=True)
        if red_pct + blue_pct > 0:
            st.markdown(f'<div class="fx-meter"><i style="width:{meter_w}%"></i></div>'
                        f'<div class="fx-poss-leg"><span><b class="red">Red</b> {red_pct:.0f}%</span>'
                        f'<span><b class="blue">Blue</b> {blue_pct:.0f}%</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<p style="font-size:12px;color:#A39C90">No possession recorded.</p>', unsafe_allow_html=True)

        st.markdown('<hr class="fx-rule"/>', unsafe_allow_html=True)
        st.markdown('<p class="fx-section-label">Events</p>', unsafe_allow_html=True)
        ev = '<div class="fx-tl">'
        if not summary.get("goals") and not summary.get("fouls"):
            ev += '<div class="fx-ev empty">No goals or fouls detected this match.</div>'
        for g in summary.get("goals", []):
            side = "Left" if g["side"] == "left" else "Right"
            ev += f'<div class="fx-ev goal"><div class="fx-ev-t">Goal · frame {g["frame"]}</div><div class="fx-ev-d">{side} side — ball crossed the goal mouth.</div></div>'
        for f in summary.get("fouls", []):
            ev += f'<div class="fx-ev foul"><div class="fx-ev-t">Foul · frame {f["frame"]}</div><div class="fx-ev-d">{f["reason"]}</div></div>'
        ev += '</div>'
        st.markdown(ev, unsafe_allow_html=True)

        st.markdown('<hr class="fx-rule"/>', unsafe_allow_html=True)
        st.markdown('<p class="fx-section-label">Distance &amp; speed</p>', unsafe_allow_html=True)
        if rows:
            body = "".join(
                f'<div class="fx-row"><span class="nm">{nm}<span class="mt">{tm}</span></span>'
                f'<span class="vl">{dist:.0f} m · {mx:.0f} km/h</span></div>'
                for nm, tm, dist, mx in rows)
            st.markdown(f'<div class="fx-rows">{body}</div>', unsafe_allow_html=True)
        else:
            st.info("No tracked players to report.")

        st.markdown('<hr class="fx-rule"/>', unsafe_allow_html=True)
        st.markdown('<p class="fx-section-label">Analytics</p>', unsafe_allow_html=True)
        a, b = st.columns(2)
        if _safe(dist_p): a.image(dist_p, use_container_width=True)
        if _safe(spd_p): a.image(spd_p, use_container_width=True)
        if _safe(poss_p): b.image(poss_p, use_container_width=True)
        if _safe(traj_p): b.image(traj_p, use_container_width=True)
    else:
        st.markdown('<hr class="fx-rule"/><p class="fx-lede">Use <b>Configure &amp; run</b> on the right to upload a match video. '
                    'The analysis renders here as a live match card, event timeline and player ledger.</p>', unsafe_allow_html=True)

# footer (fixed at bottom of flex column)
st.markdown(f'''
  <div class="fx-footer" style="flex:0 0 auto">
    <div>Maidan · <span class="tag">match ka asli report, calmly.</span></div>
    <div>Built by <a href="{GITHUB}" target="_blank" rel="noopener">trippusultan</a> ·
      method after IRJMETS (2024): YOLOv5 · KMeans · SORT · perspective transform</div>
  </div>
''', unsafe_allow_html=True)
