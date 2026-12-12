"""Supplier Selection DSS - Delta Electronics Egypt
Weighted Decision Matrix + TOPSIS on the same data and the same weights.
Run:  streamlit run app.py
"""
import html
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import run_both, sensitivity_analysis

st.set_page_config(page_title="Supplier Decision Intelligence", page_icon="S", layout="wide")

# ------------------------------------------------------------------ defaults
CRITERIA = ["Cost", "Quality", "Delivery time", "Risk"]
COLS = ["Cost (EGP/unit)", "Quality (0-100)", "Delivery (days)", "Risk (1-5)"]
DEFAULT_DATA = pd.DataFrame(
    [[120, 85, 7, 2], [100, 75, 10, 3], [140, 92, 5, 2], [90, 68, 14, 4]],
    index=["Supplier A", "Supplier B", "Supplier C", "Supplier D"], columns=COLS,
).astype(float)
DEFAULT_TYPES = ["Cost", "Benefit", "Cost", "Cost"]
DEFAULT_WEIGHTS = [30.0, 35.0, 15.0, 20.0]
BAR_COLORS = ["#0B7A6B", "#14B8A6", "#3B7BC4", "#A9B8CC"]
CRIT_COLORS = {"Quality": "#0B7A6B", "Cost": "#F0A93B", "Delivery time": "#3B7BC4", "Risk": "#D94A4A"}
PAGES = ["Overview", "Problem Definition", "Data Input & Criteria Weights",
         "Apply Techniques", "Results & Recommendation", "Export Report"]


def set_base(data):
    """Table fed to the data editor. It only changes on reset/upload (new editor key), never on every edit."""
    t = data.copy()
    t.index.name = "Supplier"
    st.session_state.base = t.reset_index()
    st.session_state.matrix_ver = st.session_state.get("matrix_ver", 0) + 1


def reset_state():
    st.session_state.data = DEFAULT_DATA.copy()
    set_base(DEFAULT_DATA)
    st.session_state.types = list(DEFAULT_TYPES)
    st.session_state.weights = list(DEFAULT_WEIGHTS)
    st.session_state.results = None
    st.session_state.activity = [("Supplier dataset added", datetime.now().strftime("%H:%M"))]


def log(msg):
    st.session_state.activity.insert(0, (msg, datetime.now().strftime("%H:%M")))


def parse_upload(f):
    """Read a CSV / Excel file with columns Supplier + the 4 criteria columns.
    An Excel file may also have a 'Criteria' sheet (Criterion, Weight, Type) like DSS_Project_Data.xlsx."""
    types = weights = None
    if f.name.lower().endswith(".csv"):
        df = pd.read_csv(f)
    else:
        xl = pd.ExcelFile(f)
        df = xl.parse("DecisionMatrix" if "DecisionMatrix" in xl.sheet_names else xl.sheet_names[0])
        if "Criteria" in xl.sheet_names:
            cdf = xl.parse("Criteria")
            if {"Criterion", "Weight", "Type"} <= set(cdf.columns):
                if cdf["Criterion"].astype(str).tolist() != COLS:
                    raise ValueError(f"The Criteria sheet must list exactly these criteria in order: {', '.join(COLS)}.")
                w = cdf["Weight"].astype(float).tolist()
                weights = [round(x * 100, 6) for x in w] if sum(w) <= 1.5 else w
                types = [str(t).strip().capitalize() for t in cdf["Type"]]
                if any(t not in ("Cost", "Benefit") for t in types):
                    raise ValueError("Each criterion Type must be Cost or Benefit.")
    missing = [c for c in ["Supplier"] + COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}. Expected: Supplier, {', '.join(COLS)}.")
    df = df[["Supplier"] + COLS].dropna(how="all")
    df["Supplier"] = df["Supplier"].astype(str).str.strip()
    return df.set_index("Supplier").astype(float), types, weights


def apply_upload(data, types, weights):
    st.session_state.data = data
    set_base(data)
    if types:
        st.session_state.types, st.session_state.weights = list(types), list(weights)
    for k in list(st.session_state.keys()):
        if k.startswith(("w_", "type_")):
            del st.session_state[k]
    st.session_state.results = None
    log(f"Data uploaded ({len(data)} suppliers)")


def goto(page):
    st.session_state.page = page
    st.session_state.nav_main = page if page in PAGES[:5] else None
    st.session_state.nav_tool = page if page == "Export Report" else None


def new_evaluation():
    reset_state()
    for k in list(st.session_state.keys()):
        if k.startswith(("w_", "type_")) or k == "matrix_editor":
            del st.session_state[k]
    goto("Data Input & Criteria Weights")


def _pick_main():
    st.session_state.page = st.session_state.nav_main
    st.session_state.nav_tool = None


def _pick_tool():
    st.session_state.page = st.session_state.nav_tool
    st.session_state.nav_main = None


if "data" not in st.session_state:
    reset_state()
    goto(PAGES[0])


# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root{--navy:#F8FAF9;--teal:#07877D;--ink:#25343A;--muted:#64748B;--line:#E5EAE8;--bg:#F1F5F9;}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,sans-serif;color:var(--ink)}
.stApp{background:var(--bg)}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:3rem}
section[data-testid="stSidebar"]{background:#F8FAF9;min-width:270px;border-right:1px solid #E5EAE8}
section[data-testid="stSidebar"] *{color:#53636A}
.brand{display:flex;gap:12px;align-items:center;padding:6px 4px 18px;border-bottom:1px solid #E5EAE8;margin-bottom:14px}
.brand .logo{width:40px;height:40px;border-radius:10px;background:var(--teal);color:#fff!important;font-weight:700;
 display:flex;align-items:center;justify-content:center;font-size:20px}
.brand b{color:#25343A!important;font-size:15px;letter-spacing:.5px}.brand small{font-size:10px;color:#64748B!important;display:block}
.navhead{font-size:11px;letter-spacing:.08em;color:#64748B!important;margin:14px 4px 6px;font-weight:600}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:2px}
section[data-testid="stSidebar"] div[role="radiogroup"]>label{padding:10px 12px;border-radius:10px;width:238px!important;min-height:42px;margin:2px 4px;cursor:pointer;display:flex!important;align-items:center;box-sizing:border-box}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{width:238px!important;min-height:42px;padding:10px 12px!important;margin:2px 4px!important;border-radius:10px;box-sizing:border-box}
section[data-testid="stSidebar"] div[role="radiogroup"]>label input{position:absolute!important;opacity:0!important;width:1px!important;height:1px!important}
section[data-testid="stSidebar"] div[role="radiogroup"]>label>div:first-child>div:first-child{display:none!important}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child{display:none!important}
section[data-testid="stSidebar"] div[role="radiogroup"]>label:hover{background:#EEF5F2}
section[data-testid="stSidebar"] div[role="radiogroup"]>label:has(input:checked){background:#DDEFEA}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{background:#DDEFEA!important}
section[data-testid="stSidebar"] div[role="radiogroup"]>label:has(input:checked) p{color:#087D72!important;font-weight:600}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p{color:#087D72!important;font-weight:600}
section[data-testid="stSidebar"] div[role="radiogroup"] p{font-size:14px;color:#53636A!important}
.help{background:#E7F3EF;border-radius:12px;padding:14px;margin-top:28px;border:1px solid #D7E9E4}
.help b{color:#25343A!important}.help span{font-size:12px;color:#64748B!important}
.crumb{font-size:11px;letter-spacing:.06em;color:var(--muted);text-transform:uppercase;font-weight:500}
h1.ptitle{font-size:34px;font-weight:700;margin:2px 0 4px;color:var(--ink);padding:0}
.psub{color:var(--muted);margin-bottom:18px;font-size:15px}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid var(--line)!important;border-radius:16px;
 box-shadow:0 1px 2px rgba(18,38,58,.04)}
.card{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px 22px;margin-bottom:16px}
.card h3,.ctitle{font-size:18px;font-weight:600;margin:0 0 2px;color:var(--ink)}
.csub{font-size:12.5px;color:var(--muted);margin-bottom:12px}
.eyebrow{font-size:10.5px;letter-spacing:.07em;color:var(--muted);font-weight:600;text-transform:uppercase}
.pill{display:inline-block;padding:5px 12px;border-radius:999px;font-size:11px;font-weight:600;background:#DDF4EF;color:#08665A}
.pill.warn{background:#FDECC8;color:#8A5A00}.pill.bad{background:#FBE0E0;color:#A12A2A}
.pill.cost{background:#FDEBD0;color:#B26A00;padding:3px 12px}.pill.ben{background:#DDF4EF;color:#08665A;padding:3px 12px}
.row{display:flex;justify-content:space-between;align-items:center;gap:12px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:16px;padding:16px 20px;border-left:4px solid var(--teal)}
.kpi .v{font-size:32px;font-weight:700;margin:4px 0 2px}.kpi .s{font-size:12.5px;color:var(--muted)}
.bar{display:flex;align-items:center;gap:14px;margin:14px 0}.bar .n{width:90px;font-size:13.5px;font-weight:500}
.bar .t{flex:1;height:10px;background:#E8EEF5;border-radius:99px;overflow:hidden}.bar .f{height:100%;border-radius:99px}
.bar .val{width:54px;text-align:right;font-size:13px;font-weight:600}
.wbar{margin:14px 0}.wbar .top{display:flex;justify-content:space-between;font-size:13.5px;font-weight:500;margin-bottom:5px}
.steps{display:flex;gap:0;margin-top:14px}.step{flex:1;text-align:left;position:relative}
.step .c{width:34px;height:34px;border-radius:50%;background:#EAF0F6;color:var(--muted);display:flex;align-items:center;
 justify-content:center;font-size:12px;font-weight:700;margin-bottom:8px}
.step.done .c{background:#D3F0EA;color:var(--teal)}.step b{font-size:14px;display:block}.step span{font-size:12px;color:var(--muted)}
.step.done span{color:var(--teal)}
.act{display:flex;justify-content:space-between;padding:10px 0;border-bottom:1px solid var(--line);font-size:13.5px}
.act:last-child{border:0}.act i{font-style:normal;color:var(--muted);font-size:12px}
table.t{width:100%;border-collapse:collapse;font-size:14px}
table.t th{background:#F4F7FB;text-align:left;padding:11px 14px;font-size:11px;letter-spacing:.06em;color:var(--muted);text-transform:uppercase;font-weight:600}
table.t td{padding:13px 14px;border-bottom:1px solid #EEF2F7}
.rec{border-left:5px solid var(--teal)}
.alt{display:flex;gap:12px;align-items:center;padding:10px 0}.alt .l{width:34px;height:34px;border-radius:9px;background:#DDF4EF;
 color:var(--teal);font-weight:700;display:flex;align-items:center;justify-content:center}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;padding:.55rem 1.2rem}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:#07877D;border:0;color:#fff}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button[kind="primary"]:hover{background:#06766E}
:focus-visible{outline:3px solid #14B8A6!important;outline-offset:2px}
@media (max-width:760px){.steps{flex-direction:column;gap:14px}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def esc(s):
    return html.escape(str(s))


def header(crumb, title, sub, pill=None):
    c1, c2 = st.columns([4, 1.4])
    with c1:
        st.markdown(f'<div class="crumb">{crumb}</div><h1 class="ptitle">{title}</h1><div class="psub">{sub}</div>',
                    unsafe_allow_html=True)
    with c2:
        if pill:
            st.markdown(f'<div style="text-align:right;padding-top:14px"><span class="pill">{pill}</span></div>',
                        unsafe_allow_html=True)


def kpi(label, value, sub, color="#0B7A6B"):
    st.markdown(f'<div class="kpi" style="border-left-color:{color}"><div class="eyebrow">{label}</div>'
                f'<div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def weights_total():
    return float(sum(st.session_state.weights))


def weights_ok():
    return abs(weights_total() - 100.0) < 0.01


def data_problems():
    """Return a list of human-readable problems with the current inputs."""
    d, t, probs = st.session_state.data, st.session_state.types, []
    if len(d) < 2:
        return ["Add at least 2 suppliers to compare."]
    if d.isna().any().any():
        probs.append("Some cells in the supplier matrix are empty.")
        return probs
    if (d.values <= 0).any():
        probs.append("All values must be greater than zero (the methods divide by the values).")
    if len(set(d.index)) != len(d.index) or any(str(i).strip() == "" for i in d.index):
        probs.append("Supplier names must be unique and not empty.")
    if not weights_ok():
        probs.append(f"Criteria weights total {weights_total():.1f}%; they must add up to 100%.")
    if not ((d.iloc[:, 3] >= 1) & (d.iloc[:, 3] <= 5)).all():
        probs.append("Risk must be between 1 and 5.")
    return probs


def signature():
    d = st.session_state.data
    return (tuple(d.index), tuple(map(tuple, d.values.round(6))), tuple(st.session_state.types),
            tuple(round(w, 6) for w in st.session_state.weights))


def run_analysis():
    d = st.session_state.data
    names = list(d.index)
    dm, tp = run_both(d.values, st.session_state.weights, st.session_state.types, names)
    dm_scores, tp_scores = np.asarray(dm["scores"], float), np.asarray(tp["scores"], float)

    def ranks(s):
        order = np.argsort(-s, kind="stable")
        r = np.empty(len(s), int)
        r[order] = np.arange(1, len(s) + 1)
        return r

    st.session_state.results = {
        "sig": signature(), "names": names, "dm": dm, "tp": tp,
        "dm_scores": dm_scores, "tp_scores": tp_scores,
        "dm_rank": ranks(dm_scores), "tp_rank": ranks(tp_scores),
        "time": datetime.now().strftime("%H:%M"),
    }


def current_results():
    r = st.session_state.results
    return r if r and r["sig"] == signature() else None


def explanation(r):
    names, d = r["names"], st.session_state.data
    types, w = st.session_state.types, st.session_state.weights
    best_tp, best_dm = int(np.argmin(r["tp_rank"])), int(np.argmin(r["dm_rank"]))
    second_tp = int(np.argsort(-r["tp_scores"])[1])
    leads = []
    for j, crit in enumerate(CRITERIA):
        col = d.iloc[:, j].values
        top = col.max() if types[j].lower() == "benefit" else col.min()
        if col[best_tp] == top:
            leads.append(crit)
    lead_txt = (f"It is best on {', '.join(leads)}." if leads else "It is not the best on any single criterion, "
                "but it is consistently close to the best on all of them.")
    top_w = CRITERIA[int(np.argmax(w))]
    txt = (f"TOPSIS places {names[best_tp]} first with a closeness coefficient of {r['tp_scores'][best_tp]:.4f} "
           f"(ahead of {names[second_tp]} at {r['tp_scores'][second_tp]:.4f}). {lead_txt} "
           f"{top_w} carries the highest weight ({max(w):.0f}%), so it influences both rankings the most. ")
    if best_dm == best_tp:
        txt += f"The Decision Matrix also ranks {names[best_dm]} first, so both techniques agree."
    else:
        txt += (f"The Decision Matrix ranks {names[best_dm]} first ({r['dm_scores'][best_dm]:.4f}): it adds scores, so a "
                f"strength on some criteria can offset a weakness on another. TOPSIS also penalises the distance from the "
                f"worst solution, which is why the team uses it as the deciding method.")
    return best_tp, txt


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('<div class="brand"><div class="logo">S</div><div><b>SUPPLIER</b><small>DECISION INTELLIGENCE</small></div></div>'
                '<div class="navhead">WORKSPACE</div>', unsafe_allow_html=True)
    st.radio("Navigation", PAGES[:5], key="nav_main", index=None, on_change=_pick_main, label_visibility="collapsed")
    st.markdown('<div class="navhead">TOOLS</div>', unsafe_allow_html=True)
    st.radio("Tools", ["Export Report"], key="nav_tool", index=None, on_change=_pick_tool, label_visibility="collapsed")
    st.markdown('<div class="help"><b>Need a hand?</b><br><span>Review the decision workflow and learn how the scores work '
                'on the Apply Techniques page.</span></div>', unsafe_allow_html=True)

current = st.session_state.page

# ------------------------------------------------------------------ pages
if current == "Overview":
    c1, c2 = st.columns([4, 1.4])
    with c1:
        st.markdown('<div class="crumb">Workspace / Overview</div><h1 class="ptitle">Supplier Selection</h1>'
                    '<div class="psub">Make confident, data-driven supplier decisions.</div>', unsafe_allow_html=True)
    with c2:
        st.write("")
        st.button("+  New evaluation", type="primary", width="stretch", on_click=new_evaluation)

    res = current_results()
    probs = data_problems()
    status = ("IN PROGRESS", "pill") if not res else ("COMPLETE", "pill")
    complete = 100 if not probs else 60
    st.markdown(f'<div class="card"><div class="row"><div><div class="eyebrow">Active decision project</div>'
                f'<div class="ctitle" style="margin-top:6px">Supplier Selection - Q4 Procurement</div></div>'
                f'<div><span class="{status[1]}">{status[0]}</span> &nbsp; <span class="csub">Last updated: '
                f'{st.session_state.activity[0][1]}</span></div></div></div>', unsafe_allow_html=True)

    k = st.columns(4)
    with k[0]:
        kpi("Total suppliers", f"{len(st.session_state.data):02d}", "Available alternatives")
    with k[1]:
        kpi("Decision criteria", f"{len(CRITERIA):02d}", "Evaluation dimensions", "#3B7BC4")
    with k[2]:
        kpi("Methods selected", "02", "Decision Matrix + TOPSIS", "#F0A93B")
    with k[3]:
        kpi("Data completeness", f"{complete}%", "All inputs are ready" if not probs else "Fix the inputs on Data Input")
    st.write("")

    left, right = st.columns([1.55, 1])
    with left:
        # show the live result if analysis was run, otherwise the reference-dataset result
        if res:
            names, scores, ref = res["names"], res["tp_scores"], "Your analysis"
        else:
            _, tp0 = run_both(DEFAULT_DATA.values, DEFAULT_WEIGHTS, DEFAULT_TYPES, list(DEFAULT_DATA.index))
            names, scores, ref = list(DEFAULT_DATA.index), np.asarray(tp0["scores"], float), "Reference dataset"
        order = np.argsort(-scores)
        bars = "".join(
            f'<div class="bar"><div class="n">{esc(names[i])}</div><div class="t"><div class="f" style="width:{scores[i]*100:.1f}%;'
            f'background:{BAR_COLORS[k % 4]}"></div></div><div class="val">{scores[i]:.4f}</div></div>'
            for k, i in enumerate(order))
        st.markdown(f'<div class="card"><h3>Supplier performance overview</h3><div class="csub">TOPSIS closeness coefficient - {ref}</div>'
                    f'{bars}<div class="csub" style="border-top:1px solid var(--line);padding-top:10px;margin:0">'
                    f'<span style="color:var(--teal);font-weight:600">{esc(names[order[0]])} ranks first in TOPSIS</span> for the {ref.lower()}.</div></div>',
                    unsafe_allow_html=True)
    with right:
        wb = "".join(
            f'<div class="wbar"><div class="top"><span>{c}</span><span>{w:.0f}%</span></div><div class="t" style="height:8px;background:#E8EEF5;'
            f'border-radius:99px"><div style="height:100%;width:{min(w,100)}%;background:{CRIT_COLORS[c]};border-radius:99px"></div></div></div>'
            for c, w in sorted(zip(CRITERIA, st.session_state.weights), key=lambda x: -x[1]))
        st.markdown(f'<div class="card"><h3>Decision criteria</h3><div class="csub">Shared criteria weights</div>{wb}</div>',
                    unsafe_allow_html=True)

    l2, r2 = st.columns([1.55, 1])
    with l2:
        done = [True, not probs, bool(res), bool(res)]
        labels = ["Define", "Enter data", "Analyze", "Recommend"]
        steps = "".join(f'<div class="step {"done" if done[i] else ""}"><div class="c">0{i+1}</div><b>{labels[i]}</b>'
                        f'<span>{"Complete" if done[i] else "Pending"}</span></div>' for i in range(4))
        st.markdown(f'<div class="card"><h3>Decision workflow</h3><div class="csub">Your project, from inputs to recommendation</div>'
                    f'<div class="steps">{steps}</div></div>', unsafe_allow_html=True)
    with r2:
        acts = "".join(f'<div class="act"><span>{esc(m)}</span><i>{t}</i></div>' for m, t in st.session_state.activity[:4])
        st.markdown(f'<div class="card"><h3>Project activity</h3><div class="csub">Latest updates</div>{acts}</div>',
                    unsafe_allow_html=True)

elif current == "Problem Definition":
    header("Supplier Selection / Workspace", "Problem Definition",
           "Understand the sourcing decision before evaluating supplier alternatives.", "DELTA ELECTRONICS EGYPT")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="card"><div class="eyebrow">Company introduction</div><div class="ctitle" style="margin-top:6px">Delta Electronics Egypt</div>'
                    '<p class="csub" style="margin-top:8px">A fictional consumer-electronics manufacturer evaluating several suppliers for its production components.</p>'
                    '<span class="pill">SUPPLIER SELECTION</span></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="card"><div class="eyebrow">Business problem</div><div class="ctitle" style="margin-top:6px">How should the company select the most suitable supplier?</div>'
                    '<p class="csub" style="margin-top:8px">The decision involves balancing purchasing cost, product quality, delivery performance, and supplier risk '
                    'rather than choosing based on price alone.</p></div>', unsafe_allow_html=True)
    alts = "".join(f'<div class="alt"><div class="l">{esc(n.replace("Supplier ", "")[:1])}</div><b>{esc(n)}</b></div>' for n in st.session_state.data.index)
    st.markdown(f'<div class="card"><h3>Available alternatives</h3><div class="csub">{len(st.session_state.data)} supplier options are evaluated using the same criteria.</div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:0 24px">{alts}</div></div>', unsafe_allow_html=True)
    hints = ["Lower is better", "Higher is better", "Fewer days is better", "Lower risk is better"]
    crit = "".join(f'<div class="act"><span><b>{c}</b> &nbsp; <span class="pill {"ben" if t=="Benefit" else "cost"}">{t.upper()}</span></span><i>{h}</i></div>'
                   for c, t, h in zip(CRITERIA, st.session_state.types, hints))
    st.markdown(f'<div class="card"><h3>Decision criteria</h3><div class="csub">Each criterion is classified by its decision direction.</div>{crit}</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="card rec"><h3>Decision approach</h3><p class="csub" style="margin:6px 0 0">Weighted Decision Matrix and TOPSIS evaluate the same '
                'suppliers using the same criteria weights. Compare the rankings and use TOPSIS to make the final recommendation for this scenario.</p></div>',
                unsafe_allow_html=True)
    st.button("Continue to Data Input", type="primary", on_click=goto, args=("Data Input & Criteria Weights",))

elif current == "Data Input & Criteria Weights":
    header("Supplier Selection / Workspace", "Data Input",
           "Edit supplier performance data and the criteria weights used by both techniques.", "DELTA ELECTRONICS EGYPT")
    with st.expander("Upload data (CSV or Excel)"):
        st.caption("Columns: Supplier, " + ", ".join(COLS) + ". An Excel file with a Criteria sheet (Criterion, Weight, Type) "
                   "also sets the weights and types, like DSS_Project_Data.xlsx.")
        up = st.file_uploader("Choose a file", type=["csv", "xlsx"], key="uploader", label_visibility="collapsed")
        if up is not None and st.session_state.get("last_upload") != (up.name, up.size):
            try:
                apply_upload(*parse_upload(up))
                st.session_state.last_upload = (up.name, up.size)
                st.success(f"Loaded {len(st.session_state.data)} suppliers from {up.name}.")
            except Exception as e:
                st.error(f"Could not read the file: {e}")
        st.download_button("Download current data (CSV template)",
                           st.session_state.data.rename_axis("Supplier").reset_index().to_csv(index=False),
                           "supplier_data.csv", "text/csv")
    d = st.session_state.data
    st.markdown(f'<div class="card"><div class="row"><div><div class="eyebrow">Supplier evaluation dataset</div>'
                f'<div class="ctitle" style="margin-top:6px">{len(d)} suppliers &nbsp;.&nbsp; {len(CRITERIA)} decision criteria</div></div>'
                f'<span class="pill">EDITABLE INPUTS</span></div></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<h3 class="ctitle">Supplier performance matrix</h3><div class="csub">Edit values, or use the + row at the bottom to add a supplier (select a row and press Delete to remove it)</div>',
                    unsafe_allow_html=True)
        edited = st.data_editor(
            st.session_state.base, hide_index=True, width="stretch", num_rows="dynamic",
            key=f"matrix_editor_{st.session_state.matrix_ver}",
            column_config={"Supplier": st.column_config.TextColumn("Supplier", required=True),
                           COLS[0]: st.column_config.NumberColumn(COLS[0], min_value=0.0, format="%g"),
                           COLS[1]: st.column_config.NumberColumn(COLS[1], min_value=0.0, max_value=100.0, format="%g"),
                           COLS[2]: st.column_config.NumberColumn(COLS[2], min_value=0.0, format="%g"),
                           COLS[3]: st.column_config.NumberColumn(COLS[3], min_value=1.0, max_value=5.0, format="%g")})
        edited = edited.dropna(how="all")
        edited["Supplier"] = edited["Supplier"].fillna("").astype(str).str.strip()
        new = edited.set_index("Supplier")
        if not new.equals(d):
            st.session_state.data = new.astype(float)
            log("Supplier data edited")
        st.caption("Risk is measured from 1 to 5. Higher values mean higher risk and are worse, so Risk is a Cost type criterion.")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('<h3 class="ctitle">Shared criteria weights</h3><div class="csub">Criterion directions and editable weights (%).</div>',
                        unsafe_allow_html=True)
            for j, c in enumerate(CRITERIA):
                a, b, w = st.columns([1.3, 1.2, 1.2])
                a.markdown(f'<div style="padding-top:8px;font-weight:500">{c}</div>', unsafe_allow_html=True)
                t = b.selectbox(f"{c} type", ["Cost", "Benefit"], index=["Cost", "Benefit"].index(st.session_state.types[j]),
                                key=f"type_{j}", label_visibility="collapsed")
                v = w.number_input(f"{c} weight", 0.0, 100.0, float(st.session_state.weights[j]), 1.0,
                                   key=f"w_{j}", label_visibility="collapsed", format="%g")
                if t != st.session_state.types[j] or v != st.session_state.weights[j]:
                    st.session_state.types[j], st.session_state.weights[j] = t, v
                    log("Criteria weights reviewed")
            st.caption("Benefit: higher is better. Cost: lower is better.")
    with right:
        tot, ok = weights_total(), weights_ok()
        bg, fg = ("#DDF4EF", "#08665A") if ok else ("#FBE0E0", "#A12A2A")
        with st.container(border=True):
            st.markdown(f'<h3 class="ctitle">Weight validation</h3><div class="csub">A higher weight gives that criterion more influence in both methods.</div>'
                        f'<div class="row" style="background:{bg};color:{fg};padding:16px 18px;border-radius:12px;font-weight:600">'
                        f'<span class="eyebrow" style="color:{fg}">TOTAL WEIGHT</span><span style="font-size:28px">{tot:g}%</span></div>'
                        f'<p style="margin-top:14px;font-size:14px">{"Weights add up to 100%. You can run the analysis." if ok else f"Weights must add up to 100% before running the analysis ({100-tot:+g}% to go)."}</p>'
                        f'<p class="csub">Defaults reflect the project\'s reference dataset.</p>', unsafe_allow_html=True)
            b_reset, b_clear = st.columns(2)
            if b_clear.button("Clear table", help="Empty all values in the supplier table (weights and types stay)", width="stretch"):
                blank = DEFAULT_DATA.copy()
                blank[:] = np.nan
                st.session_state.data = blank
                set_base(blank)
                st.session_state.results = None
                log("Supplier table cleared")
                st.rerun()
            if b_reset.button("Reset to reference dataset", width="stretch"):
                reset_state()
                for k in list(st.session_state.keys()):
                    if k.startswith(("w_", "type_")) or k == "matrix_editor":
                        del st.session_state[k]
                st.rerun()
    probs = data_problems()
    for p in probs:
        st.warning(p)
    st.button("Continue to Apply Techniques", type="primary", disabled=bool(probs), on_click=goto, args=("Apply Techniques",))

elif current == "Apply Techniques":
    header("Supplier Selection / Workspace", "Apply Techniques",
           "Run both decision-making techniques on the same supplier dataset.", "DELTA ELECTRONICS EGYPT")
    intro, run_area = st.columns([3.2, 1.2])
    with intro:
        st.markdown('<div class="card"><h3>One dataset. Two decision techniques.</h3><div class="csub" style="margin:4px 0 0">'
                    'Both techniques rank the same suppliers using the same data and criteria weights.</div></div>', unsafe_allow_html=True)
    with run_area:
        st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
        probs = data_problems()
        if st.button("Run both techniques", type="primary", disabled=bool(probs), width="stretch"):
            try:
                run_analysis()
                log("Decision Matrix and TOPSIS run completed")
                st.success("Both techniques ran on the same data and weights.")
                _tp = st.session_state.results["tp"]
                if _tp.get("source") == "built-in":
                    st.warning(f"TOPSIS: built-in fallback was used ({_tp.get('fallback_reason', 'unknown reason')}).")
                else:
                    st.caption(f"TOPSIS computed by {_tp['source']}.")
            except Exception as e:
                st.error(f"The calculation failed: {e}")
        if current_results():
            st.button("View results", on_click=goto, args=("Results & Recommendation",), width="stretch")

    a, b = st.columns(2)
    dm_steps = [("Normalization", "Scale benefit and cost criteria"), ("Weighted Normalized Matrix", "Apply the criterion weights"),
                ("Total Scores", "Sum each supplier's weighted values"), ("Final Ranking", "Sort by total score")]
    tp_steps = [("Normalization", "Scale the decision matrix"), ("Weighted Normalized Matrix", "Apply the criterion weights"),
                ("Ideal Solution & Negative Ideal Solution", "Best and worst value per criterion"),
                ("Distance Calculations", "Measure distance to both ideals"), ("Closeness Coefficient", "Calculate relative closeness"),
                ("Final Ranking", "Sort by closeness")]

    def steps_html(steps):
        return "".join(f'<div class="act" style="justify-content:flex-start;gap:12px"><span class="pill" style="padding:3px 10px">{i+1}</span>'
                       f'<span><b>{t}</b><br><span class="csub">{s}</span></span></div>' for i, (t, s) in enumerate(steps))
    with a:
        st.markdown(f'<div class="card"><h3>Weighted Decision Matrix</h3><div class="csub">Adds weighted scores to rank suppliers</div>{steps_html(dm_steps)}</div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown(f'<div class="card"><h3>TOPSIS</h3><div class="csub">Ranks suppliers by closeness to the ideal solution</div>{steps_html(tp_steps)}</div>',
                    unsafe_allow_html=True)

    probs = data_problems()
    if probs:
        for p in probs:
            st.error(p)
        st.markdown('<div class="card"><b>Before running the analysis</b><div class="csub" style="margin:4px 0 0">Check the supplier values in Data Input '
                    'and make sure the criteria weights add up to 100%.</div></div>', unsafe_allow_html=True)
        st.button("Go to Data Input", on_click=goto, args=("Data Input & Criteria Weights",))
    else:
        st.markdown('<div class="card"><b>Before running the analysis</b><div class="csub" style="margin:4px 0 0">'
                    'The calculation will use the supplier values and shared criterion weights shown above.</div></div>',
                    unsafe_allow_html=True)

elif current == "Results & Recommendation":
    header("Supplier Selection / Workspace", "Results & Recommendation",
           "Review calculated rankings, compare methods, and explain the recommended supplier.", "DELTA ELECTRONICS EGYPT")
    r = current_results()
    if not r:
        stale = st.session_state.results is not None
        st.markdown('<div class="card" style="text-align:center;padding:40px"><h3>'
                    + ("Your inputs changed after the last run" if stale else "Your decision results will appear here")
                    + '</h3><div class="csub">Run Decision Matrix and TOPSIS after reviewing the supplier values and shared weights.</div>'
                    '<span class="pill warn">AWAITING ANALYSIS</span></div>', unsafe_allow_html=True)
        st.button("Go to Apply Techniques", type="primary", on_click=goto, args=("Apply Techniques",))
    else:
        names = r["names"]
        bdm, btp = int(np.argmin(r["dm_rank"])), int(np.argmin(r["tp_rank"]))
        rec, why = explanation(r)
        st.markdown('<div class="ctitle" style="margin:6px 0 10px">Calculation Summary</div>', unsafe_allow_html=True)
        k = st.columns(4)
        with k[0]:
            kpi("Decision Matrix final score", f"{r['dm_scores'][bdm]:.4f}", f"{esc(names[bdm])} - Rank 1", "#3B7BC4")
        with k[1]:
            kpi("TOPSIS closeness coefficient", f"{r['tp_scores'][btp]:.4f}", f"{esc(names[btp])} - Rank 1")
        with k[2]:
            kpi("Shared weight total", f"{weights_total():g}%", "Same weights in both methods", "#F0A93B")
        with k[3]:
            kpi("Recommendation", esc(names[rec]), "TOPSIS used as deciding method")
        st.write("")
        a, b = st.columns([1.5, 1])
        with a:
            rows = "".join(
                f'<tr><td><b>{esc(n)}</b></td><td style="{"color:#1F5FA8;font-weight:700" if i==bdm else ""}">{r["dm_scores"][i]:.4f}</td>'
                f'<td style="color:#1F5FA8;font-weight:600">{r["dm_rank"][i]}</td>'
                f'<td style="{"color:#08665A;font-weight:700" if i==btp else ""}">{r["tp_scores"][i]:.4f}</td>'
                f'<td style="color:#08665A;font-weight:600">{r["tp_rank"][i]}</td></tr>' for i, n in enumerate(names))
            st.markdown(f'<div class="card"><h3>Method Comparison</h3><div class="csub">Scores and ranks from both techniques</div>'
                        f'<table class="t"><tr><th>Alternative</th><th>Matrix score</th><th style="color:#1F5FA8">Decision Matrix rank</th>'
                        f'<th>TOPSIS score</th><th style="color:#08665A">TOPSIS rank</th></tr>{rows}</table></div>', unsafe_allow_html=True)
        with b:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r["dm_rank"], y=names, mode="markers", name="Decision Matrix",
                                     marker=dict(symbol="square", size=15, color="#2F63A8")))
            fig.add_trace(go.Scatter(x=r["tp_rank"], y=names, mode="markers", name="TOPSIS",
                                     marker=dict(symbol="circle", size=15, color="#0B7A6B")))
            fig.update_xaxes(range=[0.5, len(names) + 0.5], dtick=1, side="top", gridcolor="#E3EAF1", title=None)
            fig.update_yaxes(autorange="reversed", gridcolor="#E3EAF1", title=None)
            fig.update_layout(height=290, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="white", plot_bgcolor="white",
                              legend=dict(orientation="h", y=-0.08), font=dict(family="Inter", size=12, color="#12263A"))
            with st.container(border=True):
                st.markdown('<h3 class="ctitle">Rank Position</h3><div class="csub">1 is best</div>', unsafe_allow_html=True)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name="Decision Matrix score", x=names, y=r["dm_scores"], marker_color="#2F63A8",
                              text=[f"{v:.4f}" for v in r["dm_scores"]], textposition="outside"))
        fig2.add_trace(go.Bar(name="TOPSIS closeness", x=names, y=r["tp_scores"], marker_color="#0B7A6B",
                              text=[f"{v:.4f}" for v in r["tp_scores"]], textposition="outside"))
        fig2.update_layout(barmode="group", height=340, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="white",
                           plot_bgcolor="white", legend=dict(orientation="h", y=-0.15),
                           font=dict(family="Inter", size=12, color="#12263A"))
        fig2.update_yaxes(range=[0, 1.12], gridcolor="#E3EAF1", title="Score (0-1, higher is better)")
        with st.container(border=True):
            st.markdown('<h3 class="ctitle">Scores by Method</h3><div class="csub">Decision Matrix total score and TOPSIS closeness coefficient for each supplier</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(fig2, width="stretch", config={"displayModeBar": False})
        st.markdown(f'<div class="card rec"><h3>Recommendation: {esc(names[rec])}</h3><b style="font-size:15px">Why This Supplier?</b>'
                    f'<p class="csub" style="font-size:14px;margin-top:6px">{esc(why)}</p><span class="pill">EVIDENCE-BASED DECISION</span></div>',
                    unsafe_allow_html=True)

        # ---- sensitivity analysis (Weighted Decision Matrix, from code/decision_matrix.py)
        with st.container(border=True):
            st.markdown('<h3 class="ctitle">Sensitivity analysis (Decision Matrix)</h3>'
                        '<div class="csub">Change one criterion weight and check whether the ranking changes. '
                        'The other weights are rescaled so the total stays 100%.</div>', unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            crit_sel = s1.selectbox("Criterion to test", CRITERIA, index=1, key="sens_crit")
            delta_pct = s2.slider("Weight change (+/- %)", 5, 30, 10, 5, key="sens_delta")
            sens = sensitivity_analysis(
                st.session_state.data.values, np.asarray(st.session_state.weights, float) / 100.0,
                st.session_state.types, criterion_index=CRITERIA.index(crit_sel), delta=delta_pct / 100.0,
                alternatives=names, criteria_names=CRITERIA)
            base_order = [x["alternative"] for x in sens["baseline_ranking"]]
            rows = [{"Scenario": "Baseline", "Weights (%)": " / ".join(f"{w:g}" for w in st.session_state.weights),
                     "Ranking": " > ".join(base_order), "Ranking changed?": "-"}]
            for label, sc in sens["scenarios"].items():
                rows.append({"Scenario": f"{crit_sel} {label}",
                             "Weights (%)": " / ".join(f"{w * 100:.1f}" for w in sc["adjusted_weights"]),
                             "Ranking": " > ".join(x["alternative"] for x in sc["ranking"]),
                             "Ranking changed?": "Yes" if sc["ranking_changed"] else "No"})
            st.caption("Weights are shown in the order: " + " / ".join(CRITERIA))
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if any(sc["ranking_changed"] for sc in sens["scenarios"].values()):
                st.warning(f"The Decision Matrix ranking is sensitive to the {crit_sel} weight at +/-{delta_pct}%.")
            else:
                st.success(f"The Decision Matrix ranking is stable when the {crit_sel} weight changes by +/-{delta_pct}%.")

        with st.expander("Calculation details (for the live demo)"):
            tp, dm = r["tp"], r["dm"]
            cols = [c.split(" (")[0] for c in COLS]
            st.markdown("**Decision Matrix - normalized matrix**")
            st.dataframe(pd.DataFrame(dm["normalized_matrix"], index=names, columns=cols), width="stretch")
            st.markdown("**Decision Matrix - weighted matrix**")
            st.dataframe(pd.DataFrame(dm["weighted_matrix"], index=names, columns=cols), width="stretch")
            st.markdown("**TOPSIS - weighted normalized matrix**")
            st.dataframe(pd.DataFrame(np.asarray(tp["weighted_matrix"]), index=names, columns=cols).round(4), width="stretch")
            if "ideal" in tp:
                st.markdown("**TOPSIS - ideal (A+) and negative ideal (A-)**")
                st.dataframe(pd.DataFrame([np.asarray(tp["ideal"]), np.asarray(tp["negative_ideal"])], index=["A+", "A-"],
                                          columns=cols).round(4), width="stretch")
            if "s_plus" in tp:
                st.markdown("**TOPSIS - distances and closeness**")
                st.dataframe(pd.DataFrame({"S+": tp["s_plus"], "S-": tp["s_minus"], "C": tp["scores"]}, index=names).round(4),
                             width="stretch")

elif current == "Export Report":
    header("Supplier Selection / Tools", "Export Report", "Download the results of the current analysis.", "DELTA ELECTRONICS EGYPT")
    r = current_results()
    if not r:
        st.markdown('<div class="card" style="text-align:center;padding:40px"><h3>Nothing to export yet</h3>'
                    '<div class="csub">Run both techniques first.</div></div>', unsafe_allow_html=True)
        st.button("Go to Apply Techniques", type="primary", on_click=goto, args=("Apply Techniques",))
    else:
        names = r["names"]
        rec, why = explanation(r)
        comp = pd.DataFrame({"Alternative": names, "Matrix score": r["dm_scores"], "Decision Matrix rank": r["dm_rank"],
                             "TOPSIS score": r["tp_scores"].round(4), "TOPSIS rank": r["tp_rank"]})
        inputs = st.session_state.data.copy()
        inputs.loc["Type"] = st.session_state.types
        inputs.loc["Weight %"] = st.session_state.weights
        lines = [f"# Supplier Selection Report - Delta Electronics Egypt", "", f"Generated: {datetime.now():%Y-%m-%d %H:%M}", "",
                 "## Input data", "", "```", inputs.to_string(), "```", "", "## Method comparison", "", "```",
                 comp.to_string(index=False), "```", "", f"## Recommendation: {names[rec]}", "", why, ""]
        st.markdown(f'<div class="card rec"><h3>Recommendation: {esc(names[rec])}</h3><div class="csub" style="margin:4px 0 0">{esc(why)}</div></div>',
                    unsafe_allow_html=True)
        a, b, _ = st.columns([1, 1, 2])
        a.download_button("Download report (.md)", "\n".join(lines), "supplier_selection_report.md", "text/markdown",
                          type="primary", width="stretch")
        b.download_button("Download results (.csv)", comp.to_csv(index=False), "supplier_selection_results.csv", "text/csv",
                          width="stretch")
