"""
CSS complet — identique au design appi.py v3.0.
Aucune modification de style.
"""
import streamlit as st

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --bg0:    #0b111a;
  --bg1:    #111a26;
  --bg2:    #172231;
  --bg3:    #213044;
  --border: rgba(226,237,248,0.14);
  --flood:  #3b82f6;
  --fdim:   rgba(59,130,246,0.10);
  --ok:     #22c55e;
  --land:   #f97316;
  --crit:   #ef4444;
  --warn:   #f59e0b;
  --text:   #f3f8ff;
  --dim:    #9aabc1;
  --dim2:   #657991;
  --mono:   'JetBrains Mono', monospace;
  --sans:   'Inter', system-ui, sans-serif;
}

html, body, .stApp { background: radial-gradient(circle at 50% 0%, #142033 0%, var(--bg0) 34%, #080d14 100%) !important; color: var(--text) !important; }
.main .block-container { background: var(--bg0); padding: 0 !important; max-width: 100% !important; }
[data-testid="stSidebar"]      { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
#MainMenu, footer, .stDeployButton { display: none !important; }

.topstrip {
  position: sticky; top: 0; z-index: 1000;
  background: rgba(7,9,15,0.97);
  backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--border);
  padding: 0 24px;
  height: 48px;
  display: flex; align-items: center; gap: 16px;
}
.ts-brand { font-family: var(--mono); font-size: 13px; font-weight: 600; color: var(--text); letter-spacing: .04em; display: flex; align-items: center; gap: 8px; white-space: nowrap; }
.ts-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--flood); animation: pulse-dot 2s infinite; }
@keyframes pulse-dot { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.3;transform:scale(.6)} }
.ts-pipe { display: flex; align-items: center; gap: 2px; flex: 1; }
.ts-step { font-family: var(--mono); font-size: 9px; color: var(--dim); padding: 3px 10px; border: 1px solid var(--border); border-radius: 3px; white-space: nowrap; letter-spacing: .04em; transition: all .3s; }
.ts-step.done { color: var(--ok); border-color: rgba(34,197,94,.3); background: rgba(34,197,94,.05); }
.ts-step.run  { color: var(--flood); border-color: rgba(59,130,246,.4); background: var(--fdim); animation: pulse-step 1.5s infinite; }
@keyframes pulse-step { 0%,100%{opacity:1} 50%{opacity:.5} }
.ts-arrow { font-size: 10px; color: var(--dim2); padding: 0 1px; }
.ts-nav-btn { font-family: var(--mono); font-size: 9px; color: var(--dim); padding: 4px 12px; border: 1px solid var(--border); border-radius: 3px; background: transparent; cursor: pointer; white-space: nowrap; letter-spacing: .04em; transition: all .2s; }
.ts-nav-btn:hover { color: var(--text); border-color: rgba(255,255,255,.15); }
.ts-nav-btn.active { color: var(--flood); border-color: rgba(59,130,246,.4); background: var(--fdim); }
.ts-status { font-family: var(--mono); font-size: 9px; padding: 3px 10px; border-radius: 3px; white-space: nowrap; }
.ts-ready { background: rgba(34,197,94,.08); color: var(--ok); border: 1px solid rgba(34,197,94,.2); }
.ts-event { background: rgba(249,115,22,.08); color: var(--land); border: 1px solid rgba(249,115,22,.2); }

.hero { text-align: center; padding: 28px 24px 16px; }
.hero-badge { display: inline-flex; align-items: center; gap: 6px; background: var(--fdim); border: 1px solid rgba(59,130,246,.2); border-radius: 20px; padding: 3px 14px; font-family: var(--mono); font-size: 9px; color: var(--flood); letter-spacing: .12em; text-transform: uppercase; margin-bottom: 12px; }
.hero-badge-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--flood); }
.hero-title { font-family: var(--sans); font-size: 30px; font-weight: 700; color: var(--text); letter-spacing: -.03em; line-height: 1.1; margin-bottom: 8px; }
.hero-title .accent { color: var(--flood); }
.hero-sub { font-family: var(--mono); font-size: 11px; color: var(--dim); letter-spacing: .04em; }
.hero-sep { color: var(--dim2); margin: 0 8px; }

.zone-lbl { font-family: var(--mono); font-size: 10px; letter-spacing: .16em; color: var(--dim); text-transform: uppercase; display: flex; align-items: center; gap: 10px; padding: 20px 24px 12px; }
.zone-lbl::after { content:''; flex:1; height:1px; background:var(--border); }
.zone-num { background: var(--fdim); color: var(--flood); border: 1px solid rgba(59,130,246,.2); border-radius: 3px; padding: 1px 8px; font-size: 8px; font-weight: 600; letter-spacing: .06em; }

[data-testid="stFileUploaderDropzone"] { background: var(--bg0) !important; border: 1px dashed var(--dim2) !important; border-radius: 8px !important; min-height: 54px !important; padding: 8px !important; transition: border-color .2s, background .2s !important; }
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] + div, [data-testid="stFileUploaderDropzone"] button[title="Add file"], [data-testid="stFileUploaderDropzone"] button[aria-label="Add file"] { display: none !important; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--flood) !important; background: var(--fdim) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { font-family: var(--mono) !important; font-size: 0 !important; color: transparent !important; }
[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] div:not(:first-child), [data-testid="stFileUploaderDropzoneInstructions"] span { display: none !important; }
[data-testid="stFileUploaderDropzoneInstructions"] svg { width: 14px !important; height: 14px !important; }
[data-testid="stFileUploaderDropzone"] button { display: none !important; }

.slot-label { font-family: var(--mono); font-size: 18px; font-weight: 800; color: var(--text); display: flex; align-items: center; gap: 5px; margin-bottom: 3px; }
.slot-hint { font-family: var(--mono); font-size: 10px; color: #8ec5ff; margin-bottom: 7px; min-height: 14px; }
.uc-tag { font-size: 12px; border-radius: 2px; padding: 0 5px; font-family: var(--mono); background: var(--bg3); border: 1px solid var(--border); color: var(--dim); }
.uc-sar  { color: #60a5fa; border-color: rgba(96,165,250,.3); }
.uc-opt  { color: #34d399; border-color: rgba(52,211,153,.3); }
.uc-dem  { color: #fb923c; border-color: rgba(251,146,60,.3); }
.uc-opt2 { color: var(--dim); }
.slot-err { font-family: var(--mono); font-size: 8px; color: #ef4444; background: rgba(239,68,68,.08); border: 1px solid rgba(239,68,68,.2); border-radius: 3px; padding: 2px 6px; margin-bottom: 4px; }

.pp-wait    .stButton > button { background: var(--bg0) !important; border: 1px dashed var(--dim2) !important; color: var(--dim2) !important; height: 54px !important; border-radius: 8px !important; font-family: var(--mono) !important; font-size: 10px !important; font-weight: 700 !important; width: 100% !important; }
.pp-ready   .stButton > button { background: var(--fdim) !important; border: 1px solid var(--flood) !important; color: var(--flood) !important; height: 54px !important; border-radius: 8px !important; font-family: var(--mono) !important; font-size: 10px !important; font-weight: 700 !important; width: 100% !important; }
.pp-ready   .stButton > button:hover { background: var(--flood) !important; color: #fff !important; }
.pp-success .stButton > button { background: rgba(34,197,94,.1) !important; border: 1px solid var(--ok) !important; color: var(--ok) !important; height: 54px !important; border-radius: 8px !important; font-family: var(--mono) !important; font-size: 10px !important; font-weight: 700 !important; width: 100% !important; }
.pp-error   .stButton > button { background: rgba(245,158,11,.1) !important; border: 1px solid #f59e0b !important; color: #fbbf24 !important; height: 54px !important; border-radius: 8px !important; font-family: var(--mono) !important; font-size: 10px !important; font-weight: 700 !important; width: 100% !important; }

.tc-button .stButton > button { min-height: 78px !important; width: 100% !important; background: var(--bg1) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; color: var(--text) !important; font-family: var(--sans) !important; font-size: 13px !important; font-weight: 700 !important; text-align: left !important; justify-content: flex-start !important; padding: 14px 16px !important; box-shadow: none !important; }
.tc-button.sel-flood .stButton > button { border-color: var(--flood) !important; background: rgba(59,130,246,.08) !important; }
.tc-button.sel-land .stButton > button { border-color: var(--land) !important; background: rgba(249,115,22,.10) !important; }

.stButton > button[kind="primary"] { background: var(--flood) !important; border: none !important; border-radius: 10px !important; padding: 16px !important; font-family: var(--sans) !important; font-size: 15px !important; font-weight: 700 !important; color: #fff !important; letter-spacing: .02em !important; transition: all .2s !important; }
.stButton > button[kind="primary"]:hover { opacity: .88 !important; transform: translateY(-1px) !important; }
.stButton > button[kind="secondary"] { font-family: var(--mono) !important; font-size: 10px !important; background: var(--bg2) !important; border: 1px solid var(--border) !important; color: var(--dim) !important; border-radius: 5px !important; }
.stButton > button[kind="secondary"]:hover { border-color: rgba(59,130,246,.4) !important; color: var(--flood) !important; }

.m-tile { background: var(--bg1); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.m-tile-lbl { font-family: var(--mono); font-size: 10px; color: var(--dim); text-transform: uppercase; letter-spacing: .08em; margin-bottom: 5px; }
.m-tile-val { font-family: var(--mono); font-size: 21px; font-weight: 600; color: var(--text); line-height: 1; }
.m-tile-sub { font-family: var(--mono); font-size: 10px; color: var(--dim); margin-top: 4px; }

.zone-row { display: flex; align-items: center; gap: 10px; padding: 8px 0; border-bottom: 1px solid rgba(26,37,53,.6); font-family: var(--mono); font-size: 10px; }
.zone-row:last-child { border-bottom: none; }
.zr-rank { width: 18px; color: var(--dim); text-align: right; font-size: 9px; flex-shrink: 0; }
.zr-dot  { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.zr-name { flex: 1; color: var(--text); font-weight: 500; }
.zr-meta { color: var(--dim); font-size: 9px; white-space: nowrap; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 3px; font-family: var(--mono); font-size: 8px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.b-crit { background: rgba(239,68,68,.12); color: #ef4444; border: 1px solid rgba(239,68,68,.3); }
.b-high { background: rgba(245,158,11,.12); color: #f59e0b; border: 1px solid rgba(245,158,11,.3); }
.b-mod  { background: var(--fdim); color: var(--flood); border: 1px solid rgba(59,130,246,.3); }
.b-low  { background: rgba(34,197,94,.1); color: var(--ok); border: 1px solid rgba(34,197,94,.3); }

.disambig-strip { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 8px; background: transparent; border-radius: 8px; overflow: visible; border: none; }
.ds-cell { min-width: 0; background: var(--bg1); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.ds-cell-lbl { font-family: var(--mono); font-size: 8px; color: var(--dim); text-transform: uppercase; letter-spacing: .08em; margin-bottom: 8px; }
.ds-row { display: flex; justify-content: space-between; gap: 8px; font-family: var(--mono); font-size: 10px; padding: 2px 0; white-space: nowrap; }
.ds-k { color: var(--dim); }

.vlm-generate .stButton > button { background: linear-gradient(135deg, rgba(168,85,247,.85), rgba(99,102,241,.85)) !important; border: none !important; border-radius: 8px !important; font-family: var(--sans) !important; font-size: 13px !important; font-weight: 700 !important; color: #fff !important; width: 100% !important; height: 100% !important; min-height: 78px !important; transition: opacity .2s !important; }
.vlm-generate .stButton > button:hover { opacity: .88 !important; }

.sitrep-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; }
.sitrep-col { padding: 14px 16px; border-right: 1px solid var(--border); }
.sitrep-col:last-child { border-right: none; }
.sitrep-col-title { font-family: var(--mono); font-size: 9px; color: var(--dim); text-transform: uppercase; letter-spacing: .1em; margin-bottom: 10px; }
.sitrep-row { display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid rgba(26,37,53,.4); font-family: var(--mono); font-size: 10px; }
.sitrep-row:last-child { border-bottom: none; }
.sr-k { color: var(--dim); }

.action-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 4px; font-family: var(--mono); font-size: 10px; border: 1px solid; }
.ap-crit { border-color: var(--crit); color: var(--crit); background: rgba(239,68,68,.07); }
.ap-warn { border-color: var(--warn); color: var(--warn); background: rgba(245,158,11,.07); }

.cr-row { display: flex; align-items: center; gap: 10px; padding: 6px 0; border-bottom: 1px solid rgba(26,37,53,.4); font-family: var(--mono); font-size: 10px; }
.cr-l { color: var(--dim); width: 130px; flex-shrink: 0; }
.cr-bar { flex:1; height:3px; background:var(--dim2); border-radius:2px; overflow:hidden; }
.cr-fill { height:100%; border-radius:2px; }
.cr-v { width:45px; text-align:right; font-weight:600; }

.plain-heading { margin: 0 24px; padding: 13px 0 10px; text-align: center; font-family: var(--mono); font-size: 18px; font-weight: 800; color: var(--dim); text-transform: uppercase; letter-spacing: .14em; }
.upload-shell { margin:0 24px; background:var(--bg1); border:1px solid var(--border); border-radius:10px; padding:14px 16px 12px; }
.vlm-mode-row [role="radiogroup"] { display: flex !important; flex-direction: row !important; gap: 16px !important; align-items: center !important; flex-wrap: wrap !important; }
.vlm-mode-row label { min-height: 28px !important; align-items: center !important; }
.actions-row { padding:12px 16px; border-top:1px solid var(--border); display:flex; gap:8px; flex-wrap:wrap; align-items:flex-start; }

[data-testid="stMetric"] { background: var(--bg1) !important; border: 1px solid var(--border) !important; border-radius: 6px !important; padding: 10px 14px !important; }
[data-testid="stMetricLabel"] { font-family: var(--mono) !important; font-size: 9px !important; color: var(--dim) !important; text-transform: uppercase !important; letter-spacing: .08em !important; }
[data-testid="stMetricValue"] { font-family: var(--mono) !important; font-size: 18px !important; color: var(--text) !important; }
.stAlert { font-family: var(--mono) !important; font-size: 10px !important; border-radius: 4px !important; }
.stProgress > div > div { background: var(--flood) !important; }
hr { border-color: var(--border) !important; }
[data-testid="stExpander"] { background: var(--bg1) !important; border: 1px solid var(--border) !important; border-radius: 6px !important; }
summary { font-family: var(--mono) !important; font-size: 11px !important; color: var(--dim) !important; }
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: var(--bg0); }
::-webkit-scrollbar-thumb { background: var(--dim2); border-radius: 2px; }
</style>
"""


def inject_css():
    st.markdown(_CSS, unsafe_allow_html=True)
