import streamlit as st
import pandas as pd
import numpy as np
import joblib
import html
import altair as alt
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LogisChain AI System",
    page_icon="🐬",
    layout="wide"
)

# ============================================================
# THEME: MARPLE PALETTE
# CA2851 (crimson) | FF6766 (coral) | FFB173 (apricot) | FFE3B3 (cream)
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Rubik:wght@300;400;500;600;700;800&family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=Playfair+Display:ital,wght@1,500&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {
        --c1: #CA2851;
        --c2: #FF6766;
        --c3: #FFB173;
        --c4: #FFE3B3;
        --bg: #232323;
        --glass: rgba(255, 255, 255, 0.055);
        --glass-strong: rgba(255, 255, 255, 0.09);
        --stroke: rgba(255, 227, 179, 0.16);
        --text: #F4EBDD;
        --muted: rgba(255, 227, 179, 0.62);
        --grad: linear-gradient(90deg, #CA2851 0%, #FF6766 35%, #FFB173 70%, #FFE3B3 100%);
    }

    html, body, [class*="css"], .stApp, button, input, textarea, select {
        font-family: 'Rubik', sans-serif !important;
    }

    /* ---------- Canvas ---------- */
    .stApp {
        background:
            radial-gradient(ellipse 60% 45% at 15% 0%, rgba(202, 40, 81, 0.28) 0%, transparent 70%),
            radial-gradient(ellipse 55% 40% at 90% 12%, rgba(255, 177, 115, 0.16) 0%, transparent 70%),
            radial-gradient(ellipse 70% 50% at 50% 100%, rgba(255, 103, 102, 0.14) 0%, transparent 70%),
            var(--bg);
        color: var(--text);
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }

    /* ---------- Typography ---------- */
    h1, h2, h3, h4 { color: var(--text) !important; letter-spacing: -0.01em; }
    h2 {
        font-weight: 700 !important;
        background: var(--grad);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        padding-bottom: 0.2rem;
    }
    h3 { font-weight: 600 !important; color: var(--c4) !important; margin-top: 0.6rem; }
    p, li, label, .stMarkdown { color: var(--text); }
    [data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
    hr {
        border: none !important;
        height: 2px !important;
        background: var(--grad) !important;
        opacity: 0.35;
        border-radius: 99px;
        margin: 1.6rem 0 !important;
    }

    /* ---------- Hero (orange box + editorial typography) ---------- */
    .hero {
        position: relative; display: flex; flex-wrap: wrap; align-items: center;
        justify-content: space-between; gap: 2rem;
        padding: 2.6rem 2.8rem; border-radius: 2rem; overflow: hidden; margin-bottom: 1.6rem;
        background:
            radial-gradient(circle at 88% 8%, rgba(255,255,255,0.38), transparent 42%),
            linear-gradient(160deg, #FF4F00 0%, #FF7A00 60%, #FFB000 100%);
        border: 1px solid rgba(255,255,255,0.35);
        box-shadow: 0 24px 70px rgba(255,79,0,0.28), inset 0 1px 0 rgba(255,255,255,0.5);
    }
    .hero::before {
        content: ""; position: absolute; left: -90px; bottom: -120px;
        width: 340px; height: 340px; border-radius: 50%;
        border: 2px solid rgba(255,255,255,0.22); pointer-events: none;
    }
    .hero-left { flex: 1 1 440px; position: relative; z-index: 1; min-width: 0; }
    .hero-badge {
        display: inline-block; background: #1C1C1C; color: #fff;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.72rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase;
        padding: 0.4rem 1rem; border-radius: 99px;
    }
    .hero-title {
        font-family: 'Bricolage Grotesque', sans-serif !important;
        font-size: clamp(3.2rem, 7.4vw, 6.4rem); font-weight: 800; line-height: 1;
        margin: 1.1rem 0 0.6rem 0; color: #FFFFFF; letter-spacing: -0.03em;
        text-shadow: 0 6px 24px rgba(28,28,28,0.18);
    }
    .hero-title .line {
        display: block; overflow: hidden; padding: 0 0.08em 0.2em 0; margin-bottom: -0.16em;
    }
    .hero-title .line > span {
        display: inline-block; transform-origin: 0 100%;
        animation: lineUp 1.1s cubic-bezier(.2,.8,.2,1) both;
    }
    .hero-title .line:nth-child(1) > span { animation-delay: 0.2s; }
    .hero-title .line:nth-child(2) > span { animation-delay: 0.34s; }
    @keyframes lineUp { from { transform: translateY(115%) rotate(3deg); } }
    .hero-title .serif {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-style: italic; font-weight: 500; letter-spacing: -0.03em;
        color: #1C1C1C; text-shadow: none;
    }
    .hero-title .outline {
        color: transparent; -webkit-text-fill-color: transparent;
        -webkit-text-stroke: 2px #FFFFFF; text-shadow: none;
        letter-spacing: -0.02em; transition: -webkit-text-fill-color 0.5s;
    }
    .hero-title:hover .outline { -webkit-text-fill-color: #FFFFFF; }
    .hero-sub { font-size: 1.08rem; font-weight: 600; color: #1C1C1C; margin-bottom: 0.7rem; }
    .hero-text { color: rgba(28,28,28,0.82); font-size: 0.98rem; max-width: 640px; line-height: 1.65; }
    .hero-text b { color: #1C1C1C; font-weight: 700; background: rgba(255,255,255,0.3); padding: 0 0.3rem; border-radius: 0.3rem; }
    .hero-chips { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.3rem; }
    .hero-chips span {
        background: #1C1C1C; color: #FFC400; font-size: 0.78rem; font-weight: 600;
        padding: 0.42rem 1rem; border-radius: 99px; letter-spacing: 0.03em;
    }
    .hero-right { position: relative; z-index: 1; }

    .hero-capsule {
        display: flex; align-items: center; justify-content: center;
        width: 270px; height: 270px; border-radius: 2.2rem;
        background: rgba(255,255,255,0.2); border: 1px solid rgba(255,255,255,0.45);
        backdrop-filter: blur(10px);
        box-shadow: 0 14px 40px rgba(120,30,0,0.25), inset 0 1px 0 rgba(255,255,255,0.5);
    }
    .hero-orca {
        height: 190px; width: auto;
        filter: drop-shadow(0 12px 18px rgba(28,28,28,0.35));
        animation: orca-float 4.5s ease-in-out infinite;
    }
    @keyframes orca-float {
        0%, 100% { transform: translateY(0) rotate(-2deg); }
        50% { transform: translateY(-10px) rotate(2deg); }
    }

    /* ---------- Tabs (glass pill) ---------- */
    div[data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: var(--glass);
        border: 1px solid var(--stroke);
        border-radius: 99px;
        padding: 0.4rem;
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        width: fit-content;
    }
    button[data-baseweb="tab"] {
        border-radius: 99px !important;
        padding: 0.65rem 1.5rem !important;
        background: transparent !important;
        color: var(--muted) !important;
        font-weight: 600 !important;
        transition: all 0.25s ease;
    }
    button[data-baseweb="tab"]:hover { color: var(--c4) !important; background: var(--glass-strong) !important; }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(90deg, #CA2851, #FF6766 60%, #FFB173) !important;
        color: #fff !important;
        box-shadow: 0 8px 22px rgba(202, 40, 81, 0.45);
    }
    div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none !important; }

    /* ---------- Inputs ---------- */
    div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
        background: var(--glass) !important;
        border: 1px solid var(--stroke) !important;
        border-radius: 0.9rem !important;
        transition: all 0.2s ease;
    }
    div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
        border-color: var(--c2) !important;
        box-shadow: 0 0 0 3px rgba(255, 103, 102, 0.22) !important;
    }
    input, textarea { color: var(--text) !important; background: transparent !important; }
    div[data-testid="stNumberInput"] button {
        background: var(--glass-strong) !important; color: var(--c4) !important; border: none !important;
    }
    div[data-testid="stNumberInput"] button:hover { background: var(--c1) !important; color: #fff !important; }
    label, [data-testid="stWidgetLabel"] p {
        color: var(--c4) !important; font-weight: 500 !important; font-size: 0.86rem !important;
        letter-spacing: 0.02em;
    }
    ul[role="listbox"] {
        background: #2d2a2a !important; border: 1px solid var(--stroke) !important; border-radius: 0.9rem !important;
    }
    li[role="option"]:hover { background: rgba(202, 40, 81, 0.35) !important; }

    /* ---------- Primary button ---------- */
    button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(90deg, #CA2851 0%, #FF6766 55%, #FFB173 100%) !important;
        border: 1px solid rgba(255, 227, 179, 0.35) !important;
        border-radius: 99px !important;
        color: #fff !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        letter-spacing: 0.03em;
        padding: 0.85rem 1.5rem !important;
        box-shadow: 0 12px 30px rgba(202, 40, 81, 0.45), inset 0 1px 0 rgba(255,255,255,0.35);
        transition: all 0.25s ease;
    }
    button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
        transform: translateY(-2px);
        filter: brightness(1.08);
        box-shadow: 0 16px 38px rgba(255, 103, 102, 0.5), inset 0 1px 0 rgba(255,255,255,0.4);
    }
    button[kind="primary"]:active { transform: translateY(0); }

    /* ---------- Metric cards ---------- */
    div[data-testid="stMetric"] {
        position: relative;
        background: linear-gradient(145deg, rgba(255,255,255,0.09), rgba(255,255,255,0.03));
        border: 1px solid var(--stroke);
        border-radius: 1.2rem;
        padding: 1.1rem 1.3rem;
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 28px rgba(0,0,0,0.32), inset 0 1px 0 rgba(255,255,255,0.08);
        overflow: hidden;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    div[data-testid="stMetric"]::before {
        content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
        background: linear-gradient(180deg, #CA2851, #FFB173);
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 36px rgba(202, 40, 81, 0.28), inset 0 1px 0 rgba(255,255,255,0.1);
    }
    div[data-testid="stMetricLabel"] p {
        color: var(--muted) !important; font-size: 0.78rem !important; font-weight: 500 !important;
        text-transform: uppercase; letter-spacing: 0.08em;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 700 !important; color: var(--c4) !important; font-size: 1.75rem !important;
    }

    /* ---------- Alerts ---------- */
    div[data-testid="stAlert"] {
        background: var(--glass) !important;
        border: 1px solid var(--stroke) !important;
        border-left: 4px solid var(--c3) !important;
        border-radius: 1rem !important;
        backdrop-filter: blur(12px);
        color: var(--text) !important;
    }
    div[data-testid="stAlert"] p { color: var(--text) !important; }

    /* ---------- Tables, charts, code ---------- */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--stroke); border-radius: 1rem; overflow: hidden;
        box-shadow: 0 10px 28px rgba(0,0,0,0.3);
    }
    div[data-testid="stArrowVegaLiteChart"], div[data-testid="stVegaLiteChart"] {
        background: var(--glass); border: 1px solid var(--stroke); border-radius: 1.2rem;
        padding: 1rem; backdrop-filter: blur(12px);
    }
    div[data-testid="stCode"], pre {
        background: rgba(0,0,0,0.35) !important; border: 1px solid var(--stroke); border-radius: 0.9rem !important;
    }

    /* ---------- Custom HTML tables ---------- */
    .tbl-wrap {
        overflow: auto;
        border: 1px solid var(--stroke);
        border-radius: 1.2rem;
        background: linear-gradient(145deg, rgba(255,255,255,0.07), rgba(255,255,255,0.025));
        backdrop-filter: blur(14px);
        box-shadow: 0 10px 28px rgba(0,0,0,0.32), inset 0 1px 0 rgba(255,255,255,0.07);
        margin: 0.4rem 0 1.2rem 0;
    }
    .tbl { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
    .tbl thead th {
        position: sticky; top: 0; z-index: 1;
        background: linear-gradient(90deg, #CA2851, #FF6766 60%, #FFB173);
        color: #fff; text-align: left; padding: 0.85rem 1.1rem;
        font-weight: 600; font-size: 0.74rem; letter-spacing: 0.06em; text-transform: uppercase;
    }
    .tbl td { padding: 0.75rem 1.1rem; color: var(--text); border-bottom: 1px solid rgba(255,227,179,0.08); }
    .tbl tbody tr:nth-child(even) { background: rgba(255,255,255,0.025); }
    .tbl tbody tr:hover { background: rgba(255,103,102,0.14); }
    .tbl tbody tr:last-child td { border-bottom: none; }
    .tbl .num { text-align: right; font-variant-numeric: tabular-nums; }
    .badge {
        display: inline-block; padding: 0.22rem 0.85rem; border-radius: 99px;
        font-weight: 600; font-size: 0.78rem; letter-spacing: 0.05em;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }

    /* ---------- Chart wrapper fix (keep chart inside the box) ---------- */
    div[data-testid="stVegaLiteChart"], div[data-testid="stArrowVegaLiteChart"] {
        overflow: hidden !important; box-sizing: border-box;
    }
    .vega-embed, .vega-embed canvas, .vega-embed svg {
        background: transparent !important; max-width: 100% !important;
    }
    .vega-embed { width: 100% !important; padding-right: 0 !important; }

    /* ---------- Meters ---------- */
    .meter {
        background: var(--glass); border: 1px solid var(--stroke);
        border-radius: 1.1rem; padding: 1rem 1.3rem; margin: 0.6rem 0;
    }
    .meter-top {
        display: flex; justify-content: space-between; align-items: baseline;
        color: var(--muted); font-size: 0.8rem; text-transform: uppercase;
        letter-spacing: 0.08em; margin-bottom: 0.6rem;
    }
    .meter-top b { color: var(--c4); font-size: 1.05rem; }
    .meter-bar { height: 12px; border-radius: 99px; background: rgba(255,255,255,0.08); overflow: hidden; }
    .meter-fill {
        height: 100%; border-radius: 99px;
        background: linear-gradient(90deg, #CA2851, #FF6766, #FFB173);
        box-shadow: 0 0 14px rgba(255,103,102,0.5);
    }

    /* ---------- Prediction result ---------- */
    [data-testid="stHeaderActionElements"] { display: none !important; }
    .callout {
        display: flex; align-items: center; gap: 0.8rem;
        padding: 1rem 1.3rem; border-radius: 1.1rem; margin: 0.9rem 0;
        border: 1px solid var(--stroke); backdrop-filter: blur(12px);
        font-weight: 500; color: var(--text);
        box-shadow: 0 10px 28px rgba(0,0,0,0.28);
    }
    .callout.ok { background: linear-gradient(90deg, rgba(255,227,179,0.16), rgba(255,227,179,0.04)); border-left: 5px solid #FFE3B3; }
    .callout.warn { background: linear-gradient(90deg, rgba(202,40,81,0.32), rgba(202,40,81,0.07)); border-left: 5px solid #CA2851; }
    .callout.info { background: linear-gradient(90deg, rgba(255,177,115,0.16), rgba(255,177,115,0.04)); border-left: 5px solid #FFB173; }
    .callout.info::before {
        content: "i"; flex: none; width: 26px; height: 26px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #CA2851, #FFB173); color: #fff;
        font-weight: 700; font-style: italic; font-size: 0.9rem;
        box-shadow: 0 4px 12px rgba(202,40,81,0.4);
    }
    .gauge {
        background: linear-gradient(145deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
        border: 1px solid var(--stroke); border-radius: 1.3rem;
        padding: 1.3rem 1.6rem 1.1rem 1.6rem; margin: 0.8rem 0 1rem 0;
        box-shadow: 0 12px 32px rgba(0,0,0,0.32), inset 0 1px 0 rgba(255,255,255,0.07);
    }
    .gauge-top {
        display: flex; justify-content: space-between; align-items: baseline;
        color: var(--muted); font-size: 0.8rem; text-transform: uppercase;
        letter-spacing: 0.09em; margin-bottom: 1rem;
    }
    .gauge-top b {
        font-size: 1.9rem; font-weight: 800; letter-spacing: -0.01em;
        background: var(--grad); -webkit-background-clip: text;
        -webkit-text-fill-color: transparent; background-clip: text;
    }
    .gauge-track { position: relative; height: 18px; }
    .gauge-zones {
        position: absolute; inset: 0; display: flex;
        border-radius: 99px; overflow: hidden; background: rgba(255,255,255,0.06);
    }
    .gauge-zones i { display: block; height: 100%; border-right: 2px solid rgba(35,35,35,0.9); }
    .gauge-zones i:nth-child(1) { background: rgba(255,227,179,0.20); }
    .gauge-zones i:nth-child(2) { background: rgba(255,177,115,0.20); }
    .gauge-zones i:nth-child(3) { background: rgba(202,40,81,0.26); border-right: none; }
    .gauge-fill {
        position: absolute; left: 0; top: 0; height: 100%; border-radius: 99px;
        background-image: linear-gradient(90deg, #CA2851, #FF6766, #FFB173, #FFE3B3);
        box-shadow: 0 0 18px rgba(255,103,102,0.55);
    }
    .gauge-knob {
        position: absolute; top: 50%; width: 26px; height: 26px; border-radius: 50%;
        transform: translate(-50%, -50%); background: #FFE3B3;
        border: 4px solid #CA2851; box-shadow: 0 4px 14px rgba(0,0,0,0.5);
    }
    .gauge-scale {
        display: flex; margin-top: 0.9rem; font-size: 0.72rem; font-weight: 600;
        letter-spacing: 0.08em; color: var(--muted);
    }
    .gauge-scale span:nth-child(1) { color: #FFE3B3; }
    .gauge-scale span:nth-child(2) { color: #FFB173; }
    .gauge-scale span:nth-child(3) { color: #FF6766; }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center; color: var(--muted); font-size: 0.85rem; padding: 0.4rem 0 0 0;
    }
    .footer b {
        background: var(--grad); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text; font-weight: 700;
    }

    /* ---------- Scrollbar ---------- */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #CA2851, #FFB173); border-radius: 99px; }
    ::-webkit-scrollbar-track { background: transparent; }

    /* ========================================================
       FORM SECTIONS (shipment input cards) - NEW DESIGN
       ======================================================== */

    /* Card shell: only containers that hold a .fs-head */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) {
        position: relative;
        background:
            radial-gradient(ellipse 50% 90% at 0% 0%, rgba(202,40,81,0.14) 0%, transparent 70%),
            linear-gradient(145deg, rgba(255,255,255,0.075), rgba(255,255,255,0.025)) !important;
        border: 1px solid var(--stroke) !important;
        border-radius: 1.5rem !important;
        padding: 1.3rem 1.5rem 0.9rem 1.5rem !important;
        backdrop-filter: blur(16px);
        box-shadow: 0 14px 38px rgba(0,0,0,0.34), inset 0 1px 0 rgba(255,255,255,0.08);
        margin-bottom: 1.1rem;
        overflow: hidden;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head)::before {
        content: ""; position: absolute; left: 0; top: 0; right: 0; height: 3px;
        background: var(--grad); opacity: 0.85;
    }

    /* Section header */
    .fs-head {
        display: flex; align-items: center; gap: 0.95rem;
        padding-bottom: 0.95rem; margin-bottom: 0.7rem;
        border-bottom: 1px dashed rgba(255,227,179,0.16);
    }
    .fs-num {
        flex: none; width: 44px; height: 44px; border-radius: 0.9rem;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #CA2851, #FF6766 60%, #FFB173);
        color: #fff; font-weight: 800; font-size: 1rem; letter-spacing: 0.02em;
        box-shadow: 0 8px 20px rgba(202,40,81,0.45), inset 0 1px 0 rgba(255,255,255,0.35);
    }
    .fs-title { font-size: 1.28rem; font-weight: 700; color: var(--c4); letter-spacing: -0.01em; line-height: 1.2; }
    .fs-sub { font-size: 0.82rem; color: var(--muted); margin-top: 0.15rem; }

    /* Group label above each column */
    .fs-group {
        display: flex; align-items: center; gap: 0.5rem;
        font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.14em; color: var(--c3);
        margin: 0.2rem 0 0.5rem 0;
    }
    .fs-group::before {
        content: ""; width: 8px; height: 8px; border-radius: 50%;
        background: linear-gradient(135deg, #CA2851, #FFB173);
        box-shadow: 0 0 10px rgba(255,103,102,0.6);
    }
    .fs-group::after {
        content: ""; flex: 1; height: 1px;
        background: linear-gradient(90deg, rgba(255,227,179,0.22), transparent);
    }

    /* Inputs inside form cards: darker, taller, pill-ish */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) div[data-baseweb="input"],
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) div[data-baseweb="select"] > div {
        background: rgba(0,0,0,0.28) !important;
        border: 1px solid rgba(255,227,179,0.14) !important;
        border-radius: 0.85rem !important;
        min-height: 2.8rem;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) div[data-baseweb="input"]:hover,
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) div[data-baseweb="select"] > div:hover {
        border-color: rgba(255,177,115,0.45) !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) [data-testid="stWidgetLabel"] p {
        color: rgba(255,227,179,0.85) !important;
        font-size: 0.78rem !important; font-weight: 500 !important;
        text-transform: uppercase; letter-spacing: 0.06em;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) div[data-testid="stNumberInput"] button {
        background: rgba(255,255,255,0.06) !important;
    }

    /* Form footnote */
    .fs-note {
        display: flex; align-items: center; gap: 0.6rem;
        color: var(--muted); font-size: 0.82rem; margin: 0.2rem 0 0.4rem 0.2rem;
    }
    .fs-note::before {
        content: ""; width: 22px; height: 2px; border-radius: 99px; background: var(--grad);
    }

    /* ========================================================
       SECTION TITLES (same typography as the hero)
       ======================================================== */
    .sec-title {
        font-family: 'Bricolage Grotesque', sans-serif !important;
        font-weight: 800; color: #FFFFFF; letter-spacing: -0.03em; line-height: 1.05;
    }
    .sec-title.h { font-size: clamp(2rem, 4.2vw, 3.2rem); margin: 1.4rem 0 0.7rem 0; }
    .sec-title.sub { font-size: clamp(1.4rem, 2.6vw, 1.9rem); margin: 1.6rem 0 0.6rem 0; color: var(--c4); }
    .sec-title .line {
        display: block; overflow: hidden; padding: 0 0.08em 0.2em 0; margin-bottom: -0.1em;
    }
    .sec-title .line > span {
        display: inline-block; transform-origin: 0 100%;
        animation: lineUp 1s cubic-bezier(.2,.8,.2,1) backwards;
    }
    .sec-title .serif {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-style: italic; font-weight: 500; letter-spacing: -0.03em; color: #FFB173;
    }
    .sec-title.h::after {
        content: ""; display: block; height: 3px; width: 72px; margin-top: 0.55rem;
        border-radius: 99px; background: var(--grad);
        animation: barGrow 1.1s 0.5s cubic-bezier(.2,.8,.2,1) backwards;
    }

    /* ========================================================
       ANIMATIONS
       ======================================================== */
    @keyframes fadeIn   { from { opacity: 0; } }
    @keyframes riseIn   { from { opacity: 0; transform: translateY(26px); } }
    @keyframes popIn    { from { opacity: 0; transform: scale(0.88) translateY(10px); } }
    @keyframes slideIn  { from { opacity: 0; transform: translateX(-28px); } }
    @keyframes growW    { from { width: 0; } }
    @keyframes growLeft { from { left: 0; } }
    @keyframes barGrow  { from { width: 0; } }
    @keyframes gradMove { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
    @keyframes sweep    { 0%, 55% { left: -60%; } 100% { left: 130%; } }
    @keyframes floatY   { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
    @keyframes dotPulse { 0%, 100% { box-shadow: 0 0 0 0 rgba(255,103,102,0.55); } 50% { box-shadow: 0 0 0 7px rgba(255,103,102,0); } }
    @keyframes knobPulse { 0% { box-shadow: 0 4px 14px rgba(0,0,0,0.5), 0 0 0 0 rgba(202,40,81,0.65); } 100% { box-shadow: 0 4px 14px rgba(0,0,0,0.5), 0 0 0 16px rgba(202,40,81,0); } }
    @keyframes iconPulse { 0% { box-shadow: 0 4px 12px rgba(202,40,81,0.4), 0 0 0 0 rgba(255,177,115,0.6); } 100% { box-shadow: 0 4px 12px rgba(202,40,81,0.4), 0 0 0 12px rgba(255,177,115,0); } }
    @keyframes btnGlow  { 0%, 100% { box-shadow: 0 12px 30px rgba(202,40,81,0.45), inset 0 1px 0 rgba(255,255,255,0.35); } 50% { box-shadow: 0 14px 44px rgba(255,103,102,0.70), inset 0 1px 0 rgba(255,255,255,0.45); } }
    @keyframes heroShine { 0%, 40% { transform: translateX(-120%) skewX(-20deg); } 100% { transform: translateX(260%) skewX(-20deg); } }
    @keyframes ringPulse { 0%, 100% { transform: scale(1); opacity: 0.22; } 50% { transform: scale(1.12); opacity: 0.4; } }
    @keyframes capsuleIn { from { opacity: 0; transform: scale(0.8) rotate(-6deg); } }
    @keyframes revealUp { from { opacity: 0; transform: translateY(46px) scale(0.97); } }

    /* ---- every element fades in (opacity only, no stacking side-effects) ---- */
    div[data-testid="stElementContainer"], div[data-testid="element-container"] {
        animation: fadeIn 0.7s ease backwards;
    }

/* ---- Created by Dishant Bhere ---- */

    /* ---- hero ---- */
    .hero { animation: riseIn 0.9s cubic-bezier(.2,.8,.2,1) backwards; }
    .hero::after {
        content: ""; position: absolute; top: 0; left: 0; width: 22%; height: 100%;
        background: linear-gradient(100deg, transparent, rgba(255,255,255,0.28), transparent);
        pointer-events: none; animation: heroShine 7s ease-in-out infinite;
    }
    .hero::before { animation: ringPulse 6s ease-in-out infinite; }
    .hero-badge { animation: slideIn 0.8s 0.1s cubic-bezier(.2,.8,.2,1) backwards; }
    .hero-sub { animation: riseIn 0.9s 0.55s cubic-bezier(.2,.8,.2,1) backwards; }
    .hero-text { animation: riseIn 0.9s 0.7s cubic-bezier(.2,.8,.2,1) backwards; }
    .hero-chips span { animation: popIn 0.7s cubic-bezier(.2,1.4,.4,1) backwards; transition: transform 0.25s ease, box-shadow 0.25s ease; }
    .hero-chips span:nth-child(1) { animation-delay: 0.9s; }
    .hero-chips span:nth-child(2) { animation-delay: 1.0s; }
    .hero-chips span:nth-child(3) { animation-delay: 1.1s; }
    .hero-chips span:hover { transform: translateY(-3px) scale(1.05); box-shadow: 0 8px 18px rgba(28,28,28,0.35); }
    .hero-capsule { animation: capsuleIn 1s 0.4s cubic-bezier(.2,1.2,.4,1) backwards; transition: transform 0.4s ease; }
    .hero-capsule:hover { transform: rotate(3deg) scale(1.04); }

    /* ---- tabs ---- */
    div[data-baseweb="tab-list"] { animation: popIn 0.8s 0.2s cubic-bezier(.2,1.2,.4,1) backwards; }
    div[data-baseweb="tab-panel"] { animation: riseIn 0.6s cubic-bezier(.2,.8,.2,1) backwards; }
    button[data-baseweb="tab"] { position: relative; }
    button[data-baseweb="tab"]:hover { transform: translateY(-2px); }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-size: 200% 100% !important; animation: gradMove 6s ease-in-out infinite;
    }

    /* ---- divider ---- */
    hr { background-size: 200% 100% !important; animation: gradMove 8s ease-in-out infinite; }

    /* ---- callouts ---- */
    .callout { position: relative; overflow: hidden; animation: slideIn 0.7s cubic-bezier(.2,.8,.2,1) backwards; transition: transform 0.25s ease; }
    .callout:hover { transform: translateX(5px); }
    .callout::after {
        content: ""; position: absolute; top: 0; left: -60%; width: 35%; height: 100%;
        background: linear-gradient(100deg, transparent, rgba(255,255,255,0.10), transparent);
        transform: skewX(-20deg); animation: sweep 6s ease-in-out infinite; pointer-events: none;
    }
    .callout.info::before { animation: iconPulse 2.4s ease-out infinite; }

    /* ---- form cards ---- */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head) {
        animation: riseIn 0.8s cubic-bezier(.2,.8,.2,1) backwards;
        transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head):hover {
        transform: translateY(-3px); border-color: rgba(255,177,115,0.4) !important;
        box-shadow: 0 20px 48px rgba(202,40,81,0.25), inset 0 1px 0 rgba(255,255,255,0.1);
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head)::before {
        background-size: 200% 100%; animation: gradMove 5s ease-in-out infinite;
    }
    .fs-num { animation: popIn 0.8s 0.2s cubic-bezier(.2,1.4,.4,1) backwards, floatY 4.5s 1s ease-in-out infinite; }
    .fs-title { animation: slideIn 0.8s 0.25s cubic-bezier(.2,.8,.2,1) backwards; }
    .fs-sub { animation: fadeIn 1s 0.5s ease backwards; }
    .fs-group::before { animation: dotPulse 2.6s ease-out infinite; }
    .fs-note::before { animation: barGrow 1s 0.4s ease backwards; }

    /* ---- inputs ---- */
    div[data-baseweb="input"], div[data-baseweb="select"] > div { transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease; }
    div[data-baseweb="input"]:hover, div[data-baseweb="select"] > div:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(0,0,0,0.3); }
    div[data-baseweb="input"]:focus-within { transform: translateY(-2px); }
    div[data-testid="stNumberInput"] button { transition: background 0.2s ease, transform 0.15s ease; }
    div[data-testid="stNumberInput"] button:active { transform: scale(0.85); }

    /* ---- primary button ---- */
    button[kind="primary"], button[data-testid="stBaseButton-primary"] {
        background-size: 200% 100% !important;
        animation: gradMove 5s ease-in-out infinite, btnGlow 3s ease-in-out infinite;
    }
    button[kind="primary"]:active, button[data-testid="stBaseButton-primary"]:active { transform: scale(0.97); }

    /* ---- metrics ---- */
    div[data-testid="stMetric"] { animation: popIn 0.7s cubic-bezier(.2,1.2,.4,1) backwards; }
    div[data-testid="stMetric"]::after {
        content: ""; position: absolute; top: 0; left: -60%; width: 35%; height: 100%;
        background: linear-gradient(100deg, transparent, rgba(255,255,255,0.09), transparent);
        transform: skewX(-20deg); animation: sweep 7s ease-in-out infinite; pointer-events: none;
    }
    div[data-testid="stMetricValue"] { animation: popIn 0.9s 0.25s cubic-bezier(.2,1.4,.4,1) backwards; }
    div[data-testid="stColumn"]:nth-of-type(2) div[data-testid="stMetric"], div[data-testid="column"]:nth-of-type(2) div[data-testid="stMetric"] { animation-delay: 0.10s; }
    div[data-testid="stColumn"]:nth-of-type(3) div[data-testid="stMetric"], div[data-testid="column"]:nth-of-type(3) div[data-testid="stMetric"] { animation-delay: 0.20s; }
    div[data-testid="stColumn"]:nth-of-type(4) div[data-testid="stMetric"], div[data-testid="column"]:nth-of-type(4) div[data-testid="stMetric"] { animation-delay: 0.30s; }

    /* ---- meters ---- */
    .meter { animation: riseIn 0.8s cubic-bezier(.2,.8,.2,1) backwards; transition: transform 0.25s ease, border-color 0.25s ease; }
    .meter:hover { transform: translateY(-3px); border-color: rgba(255,177,115,0.45); }
    .meter-fill {
        background-size: 200% 100%;
        animation: growW 1.6s 0.3s cubic-bezier(.2,.8,.2,1) backwards, gradMove 4s ease-in-out infinite;
    }

    /* ---- gauge ---- */
    .gauge { animation: riseIn 0.9s cubic-bezier(.2,.8,.2,1) backwards; }
    .gauge-fill { animation: growW 1.8s 0.4s cubic-bezier(.2,.8,.2,1) backwards; }
    .gauge-knob { animation: growLeft 1.8s 0.4s cubic-bezier(.2,.8,.2,1) backwards, knobPulse 2s 2.2s ease-out infinite; }
    .gauge-top b { animation: popIn 1s 0.6s cubic-bezier(.2,1.4,.4,1) backwards; display: inline-block; }
    .gauge-scale span { animation: fadeIn 1s 1s ease backwards; }

    /* ---- tables ---- */
    .tbl-wrap { animation: riseIn 0.8s cubic-bezier(.2,.8,.2,1) backwards; }
    .tbl tbody tr { animation: slideIn 0.55s cubic-bezier(.2,.8,.2,1) backwards; transition: background 0.2s ease, transform 0.2s ease; }
    .tbl tbody tr:hover { transform: translateX(4px); }
    .tbl tbody tr:nth-child(1) { animation-delay: 0.04s; }
    .tbl tbody tr:nth-child(2) { animation-delay: 0.08s; }
    .tbl tbody tr:nth-child(3) { animation-delay: 0.12s; }
    .tbl tbody tr:nth-child(4) { animation-delay: 0.16s; }
    .tbl tbody tr:nth-child(5) { animation-delay: 0.20s; }
    .tbl tbody tr:nth-child(6) { animation-delay: 0.24s; }
    .tbl tbody tr:nth-child(7) { animation-delay: 0.28s; }
    .tbl tbody tr:nth-child(8) { animation-delay: 0.32s; }
    .tbl tbody tr:nth-child(9) { animation-delay: 0.36s; }
    .tbl tbody tr:nth-child(10) { animation-delay: 0.40s; }
    .tbl tbody tr:nth-child(11) { animation-delay: 0.44s; }
    .tbl tbody tr:nth-child(12) { animation-delay: 0.48s; }
    .tbl tbody tr:nth-child(13) { animation-delay: 0.52s; }
    .tbl tbody tr:nth-child(14) { animation-delay: 0.56s; }
    .tbl tbody tr:nth-child(15) { animation-delay: 0.60s; }
    .badge { animation: popIn 0.6s 0.3s cubic-bezier(.2,1.4,.4,1) backwards; transition: transform 0.2s ease; }
    .badge:hover { transform: scale(1.12); }

    /* ---- charts ---- */
    div[data-testid="stVegaLiteChart"], div[data-testid="stArrowVegaLiteChart"], div[data-testid="stVegaLiteChart"] + div, iframe[title="altair"] {
        animation: riseIn 0.9s cubic-bezier(.2,.8,.2,1) backwards;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    div[data-testid="stVegaLiteChart"]:hover, div[data-testid="stArrowVegaLiteChart"]:hover {
        transform: translateY(-4px); box-shadow: 0 18px 40px rgba(202,40,81,0.25);
    }

    /* ---- alerts / code ---- */
    div[data-testid="stAlert"] { animation: slideIn 0.6s cubic-bezier(.2,.8,.2,1) backwards; }

    /* ---- footer ---- */
    .footer { animation: riseIn 1s cubic-bezier(.2,.8,.2,1) backwards; }
    .footer b { background-size: 200% 100%; animation: gradMove 5s ease-in-out infinite; }

    /* ---- scroll-driven reveal where the browser supports it ---- */
    @supports (animation-timeline: view()) {
        .tbl-wrap, .meter, .gauge, .callout, div[data-testid="stMetric"],
        div[data-testid="stVegaLiteChart"], div[data-testid="stArrowVegaLiteChart"],
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.fs-head), .sec-title, .footer {
            animation: revealUp linear backwards;
            animation-timeline: view();
            animation-range: entry 0% entry 60%;
        }
    }

    /* ---- respect reduced-motion settings ---- */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation: none !important; transition: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_PATH = MODEL_DIR / "final_logistic_regression.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "final_preprocessor.pkl"
TEMPLATE_PATH = MODEL_DIR / "dashboard_template.pkl"

FINANCIAL_SUMMARY_PATH = REPORT_DIR / "financial_risk_summary.csv"
FINANCIAL_LEVEL_PATH = REPORT_DIR / "financial_risk_by_level.csv"

TRADE_SUMMARY_PATH = REPORT_DIR / "trade_finance_risk_summary.csv"
TRADE_RESULTS_PATH = REPORT_DIR / "trade_finance_risk_results.csv"


# ============================================================
# LOAD SHIPMENT MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    template = joblib.load(TEMPLATE_PATH)

    return model, preprocessor, template


try:

    model, preprocessor, template = load_model()

except Exception as e:

    st.error("Unable to load shipment-risk model files.")
    st.code(str(e))
    st.stop()


# ============================================================
# LOAD FINANCIAL REPORTS
# ============================================================

@st.cache_data
def load_financial_data():

    financial_summary = pd.read_csv(
        FINANCIAL_SUMMARY_PATH
    )

    financial_level = pd.read_csv(
        FINANCIAL_LEVEL_PATH
    )

    return financial_summary, financial_level


@st.cache_data
def load_trade_finance_data():

    trade_summary = pd.read_csv(
        TRADE_SUMMARY_PATH
    )

    trade_results = pd.read_csv(
        TRADE_RESULTS_PATH
    )

    return trade_summary, trade_results


try:

    financial_summary, financial_level = load_financial_data()

except Exception as e:

    financial_summary = pd.DataFrame()
    financial_level = pd.DataFrame()

    callout("warn", "Financial risk reports could not be loaded.")

    st.code(str(e))


try:

    trade_summary, trade_results = load_trade_finance_data()

except Exception as e:

    trade_summary = pd.DataFrame()
    trade_results = pd.DataFrame()

    callout("warn", "Trade finance reports could not be loaded.")

    st.code(str(e))


# ============================================================
# HELPER FUNCTION
# ============================================================

def get_metric(df, metric_name, default=0):

    if df.empty:
        return default

    if "Metric" not in df.columns:
        return default

    row = df[df["Metric"] == metric_name]

    if row.empty:
        return default

    return float(row.iloc[0]["Value"])


# ============================================================
# UI HELPERS (display only)
# ============================================================

BADGE_COLORS = {
    "LOW": ("#FFE3B3", "#4a3510"),
    "MEDIUM": ("#FFB173", "#4a2508"),
    "HIGH": ("#FF6766", "#ffffff"),
    "VERY HIGH": ("#CA2851", "#ffffff"),
}


def _fmt_cell(v):

    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"

    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return ""
        if v != 0 and abs(v) < 1:
            return f"{v:.4f}"
        return f"{v:,.2f}"

    text = html.escape(str(v))
    key = str(v).strip().upper().replace("_", " ")

    if key in BADGE_COLORS:
        bg, fg = BADGE_COLORS[key]
        return (
            f'<span class="badge" style="background:{bg};'
            f'color:{fg}">{text}</span>'
        )

    return text


def render_table(df, index=False, max_height=420):

    if df is None or df.empty:
        return

    if index:
        df = df.reset_index()

    cols = list(df.columns)
    numeric = [pd.api.types.is_numeric_dtype(df[c]) for c in cols]

    head = "".join(
        f'<th class="{"num" if n else ""}">'
        f'{html.escape(str(c).replace("_", " "))}</th>'
        for c, n in zip(cols, numeric)
    )

    rows = ""

    for row in df.itertuples(index=False):
        rows += "<tr>" + "".join(
            f'<td class="{"num" if n else ""}">{_fmt_cell(v)}</td>'
            for v, n in zip(row, numeric)
        ) + "</tr>"

    st.markdown(
        f'<div class="tbl-wrap" style="max-height:{max_height}px">'
        f'<table class="tbl"><thead><tr>{head}</tr></thead>'
        f'<tbody>{rows}</tbody></table></div>',
        unsafe_allow_html=True
    )


def styled_bar_chart(df, height=320):

    d = df.reset_index()
    cat, val = d.columns[0], d.columns[1]

    labels = [str(x) for x in d[cat]]
    keys = [x.strip().upper().replace("_", " ") for x in labels]

    if all(k in BADGE_COLORS for k in keys):
        palette = [BADGE_COLORS[k][0] for k in keys]
    else:
        palette = ["#CA2851", "#FF6766", "#FFB173", "#FFE3B3"]

    chart = (
        alt.Chart(d)
        .mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10)
        .encode(
            x=alt.X(
                f"{cat}:N", sort=None, title=None,
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(f"{val}:Q", title=None),
            color=alt.Color(
                f"{cat}:N", legend=None,
                scale=alt.Scale(domain=list(d[cat]), range=palette)
            ),
            tooltip=[cat, val]
        )
        .properties(height=height)
        .configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#FFE3B3",
            gridColor="rgba(255,227,179,0.10)",
            domain=False,
            tickColor="transparent",
            labelFontSize=12
        )
    )

    st.altair_chart(chart, use_container_width=True, theme=None)


def meter(label, pct):

    p = max(0.0, min(100.0, float(pct)))

    st.markdown(
        f'<div class="meter"><div class="meter-top">'
        f'<span>{html.escape(label)}</span><b>{float(pct):.2f}%</b></div>'
        f'<div class="meter-bar"><div class="meter-fill" '
        f'style="width:{p}%"></div></div></div>',
        unsafe_allow_html=True
    )


def callout(kind, text):

    st.markdown(
        f'<div class="callout {kind}">{html.escape(text)}</div>',
        unsafe_allow_html=True
    )


def gauge(prob):

    p = max(0.0, min(100.0, float(prob) * 100))
    size = 10000 / p if p > 0 else 100

    st.markdown(
        f'<div class="gauge"><div class="gauge-top">'
        f'<span>Late delivery probability</span><b>{p:.2f}%</b></div>'
        f'<div class="gauge-track"><div class="gauge-zones">'
        f'<i style="width:40%"></i><i style="width:30%"></i>'
        f'<i style="width:30%"></i></div>'
        f'<div class="gauge-fill" style="width:{p}%;'
        f'background-size:{size}% 100%"></div>'
        f'<div class="gauge-knob" style="left:{p}%"></div></div>'
        f'<div class="gauge-scale"><span style="width:40%">LOW &lt; 40%</span>'
        f'<span style="width:30%">MEDIUM 40 to 70%</span>'
        f'<span style="width:30%;text-align:right">HIGH &gt; 70%</span>'
        f'</div></div>',
        unsafe_allow_html=True
    )


def _split_title(text):

    """Last word of a heading is set in the italic serif accent."""

    words = str(text).split()

    if len(words) < 2:
        return html.escape(str(text))

    head = html.escape(" ".join(words[:-1]))
    last = html.escape(words[-1])

    return f'{head} <span class="serif">{last}</span>'


def fancy_header(text):

    st.markdown(
        f'<div class="sec-title h" aria-label="{html.escape(str(text))}">'
        f'<span class="line"><span>{_split_title(text)}</span></span></div>',
        unsafe_allow_html=True
    )


def fancy_subheader(text):

    st.markdown(
        f'<div class="sec-title sub" aria-label="{html.escape(str(text))}">'
        f'<span class="line"><span>{_split_title(text)}</span></span></div>',
        unsafe_allow_html=True
    )


def form_section(num, title, subtitle):

    """Numbered header for a form card (display only)."""

    st.markdown(
        f'<div class="fs-head">'
        f'<div class="fs-num">{html.escape(str(num))}</div>'
        f'<div><div class="fs-title">{html.escape(title)}</div>'
        f'<div class="fs-sub">{html.escape(subtitle)}</div></div>'
        f'</div>',
        unsafe_allow_html=True
    )


def form_group(label):

    """Small group label above a column of inputs (display only)."""

    st.markdown(
        f'<div class="fs-group">{html.escape(label)}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_dashboard_features(df):

    """
    Create exactly the same engineered features used
    during model training.
    """

    df = df.copy()

    # --------------------------------------------------------
    # 1. Temporal features
    # --------------------------------------------------------

    date_column = "order date (DateOrders)"

    if date_column in df.columns:

        df[date_column] = pd.to_datetime(
            df[date_column],
            errors="coerce"
        )

        df["Order_Year"] = (
            df[date_column].dt.year
        )

        df["Order_Month"] = (
            df[date_column].dt.month
        )

        df["Order_Quarter"] = (
            df[date_column].dt.quarter
        )

        df["Order_Day"] = (
            df[date_column].dt.day
        )

        df["Order_DayOfWeek"] = (
            df[date_column].dt.dayofweek
        )

        df["Order_WeekOfYear"] = (
            df[date_column]
            .dt.isocalendar()
            .week
            .astype(float)
        )

        df["Is_Weekend"] = (
            df["Order_DayOfWeek"] >= 5
        ).astype(int)

    # --------------------------------------------------------
    # 2. Shipping features
    # --------------------------------------------------------

    scheduled_days = "Days for shipment (scheduled)"

    if scheduled_days in df.columns:

        df["Scheduled_Days_Category"] = pd.cut(
            pd.to_numeric(
                df[scheduled_days],
                errors="coerce"
            ),
            bins=[-1, 2, 4, 6, np.inf],
            labels=[
                "Fast",
                "Standard",
                "Extended",
                "Long"
            ]
        ).astype(object)

        df["Scheduled_Days_Squared"] = (
            pd.to_numeric(
                df[scheduled_days],
                errors="coerce"
            ) ** 2
        )

    # --------------------------------------------------------
    # 3. Quantity and sales features
    # --------------------------------------------------------

    quantity = "Order Item Quantity"
    sales = "Sales"
    product_price = "Product Price"

    if quantity in df.columns and sales in df.columns:

        q = pd.to_numeric(
            df[quantity],
            errors="coerce"
        )

        s = pd.to_numeric(
            df[sales],
            errors="coerce"
        )

        df["Revenue_per_Quantity"] = (
            s / q.replace(0, np.nan)
        )

    if quantity in df.columns and product_price in df.columns:

        q = pd.to_numeric(
            df[quantity],
            errors="coerce"
        )

        p = pd.to_numeric(
            df[product_price],
            errors="coerce"
        )

        df["Price_per_Quantity"] = (
            p / q.replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 4. Financial features
    # --------------------------------------------------------

    discount = "Order Item Discount"
    discount_rate = "Order Item Discount Rate"
    profit = "Order Profit Per Order"
    sales_customer = "Sales per customer"

    if sales in df.columns and discount in df.columns:

        s = pd.to_numeric(
            df[sales],
            errors="coerce"
        )

        d = pd.to_numeric(
            df[discount],
            errors="coerce"
        )

        df["Net_Sales_After_Discount"] = (
            s - d
        )

    if sales in df.columns and discount_rate in df.columns:

        s = pd.to_numeric(
            df[sales],
            errors="coerce"
        )

        dr = pd.to_numeric(
            df[discount_rate],
            errors="coerce"
        )

        df["Discount_Impact"] = (
            s * dr
        )

    if profit in df.columns and quantity in df.columns:

        p = pd.to_numeric(
            df[profit],
            errors="coerce"
        )

        q = pd.to_numeric(
            df[quantity],
            errors="coerce"
        )

        df["Profit_per_Quantity"] = (
            p / q.replace(0, np.nan)
        )

    if profit in df.columns and sales in df.columns:

        p = pd.to_numeric(
            df[profit],
            errors="coerce"
        )

        s = pd.to_numeric(
            df[sales],
            errors="coerce"
        )

        df["Profit_Margin"] = (
            p / s.replace(0, np.nan)
        )

    if sales_customer in df.columns and sales in df.columns:

        sc = pd.to_numeric(
            df[sales_customer],
            errors="coerce"
        )

        s = pd.to_numeric(
            df[sales],
            errors="coerce"
        )

        df["Customer_Sales_Ratio"] = (
            sc / s.replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 5. Product-price features
    # --------------------------------------------------------

    item_price = "Order Item Product Price"

    if item_price in df.columns and product_price in df.columns:

        ip = pd.to_numeric(
            df[item_price],
            errors="coerce"
        )

        pp = pd.to_numeric(
            df[product_price],
            errors="coerce"
        )

        df["Item_vs_Product_Price"] = (
            ip - pp
        )

        df["Item_Product_Price_Ratio"] = (
            ip / pp.replace(0, np.nan)
        )

    # --------------------------------------------------------
    # 6. Geographic features
    # --------------------------------------------------------

    if "Latitude" in df.columns:

        lat = pd.to_numeric(
            df["Latitude"],
            errors="coerce"
        )

        df["Latitude_Absolute"] = lat.abs()

    if "Longitude" in df.columns:

        lon = pd.to_numeric(
            df["Longitude"],
            errors="coerce"
        )

        df["Longitude_Absolute"] = lon.abs()

    if (
        "Latitude" in df.columns
        and "Longitude" in df.columns
    ):

        lat = pd.to_numeric(
            df["Latitude"],
            errors="coerce"
        )

        lon = pd.to_numeric(
            df["Longitude"],
            errors="coerce"
        )

        df["Geographic_Magnitude"] = np.sqrt(
            lat ** 2 + lon ** 2
        )

    # --------------------------------------------------------
    # 7. Order-volume features
    # --------------------------------------------------------

    if (
        "Order Id" in df.columns
        and "Customer Id" in df.columns
    ):

        # For a single dashboard shipment,
        # one item belongs to one order.

        df["Items_Per_Order"] = 1

        df["Customer_Order_Count"] = 1

    elif "Order Id" in df.columns:

        df["Items_Per_Order"] = 1

        df["Customer_Order_Count"] = 1

    else:

        df["Items_Per_Order"] = 1
        df["Customer_Order_Count"] = 1

    # --------------------------------------------------------
    # 8. Interaction features
    # --------------------------------------------------------

    if (
        scheduled_days in df.columns
        and discount_rate in df.columns
    ):

        sd = pd.to_numeric(
            df[scheduled_days],
            errors="coerce"
        )

        dr = pd.to_numeric(
            df[discount_rate],
            errors="coerce"
        )

        df["Shipping_Discount_Interaction"] = (
            sd * dr
        )

    if (
        quantity in df.columns
        and discount_rate in df.columns
    ):

        q = pd.to_numeric(
            df[quantity],
            errors="coerce"
        )

        dr = pd.to_numeric(
            df[discount_rate],
            errors="coerce"
        )

        df["Quantity_Discount_Interaction"] = (
            q * dr
        )

    if (
        product_price in df.columns
        and discount_rate in df.columns
    ):

        pp = pd.to_numeric(
            df[product_price],
            errors="coerce"
        )

        dr = pd.to_numeric(
            df[discount_rate],
            errors="coerce"
        )

        df["Price_Discount_Interaction"] = (
            pp * dr
        )

    # --------------------------------------------------------
    # 9. Clean infinite values
    # --------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


# ============================================================
# PREPARE DASHBOARD INPUT
# ============================================================

def prepare_dashboard_input(
    input_data,
    preprocessor
):

    """
    Create engineered features and then align the dashboard
    input exactly with the columns used by the trained model.
    """

    input_data = input_data.copy()

    # --------------------------------------------------------
    # IMPORTANT:
    # Create engineered features BEFORE selecting columns.
    # --------------------------------------------------------

    input_data = create_dashboard_features(
        input_data
    )

    # --------------------------------------------------------
    # Get training columns
    # --------------------------------------------------------

    if hasattr(
        preprocessor,
        "feature_names_in_"
    ):

        expected_columns = list(
            preprocessor.feature_names_in_
        )

    else:

        # Fallback: inspect transformers
        expected_columns = []

        if hasattr(
            preprocessor,
            "transformers_"
        ):

            for _, transformer, columns in (
                preprocessor.transformers_
            ):

                if columns is not None:

                    expected_columns.extend(
                        list(columns)
                    )

        expected_columns = list(
            dict.fromkeys(expected_columns)
        )

    if not expected_columns:

        expected_columns = list(
            input_data.columns
        )

    # --------------------------------------------------------
    # Columns that are categorical
    # --------------------------------------------------------

    categorical_columns = {
        "Shipping Mode",
        "Customer Segment",
        "Market",
        "Order Country",
        "Customer Country",
        "Order Region",
        "Order State",
        "Category Name",
        "Product Name",
        "Scheduled_Days_Category"
    }

    # --------------------------------------------------------
    # Add missing columns
    # --------------------------------------------------------

    for column in expected_columns:

        if column not in input_data.columns:

            if column in categorical_columns:

                input_data[column] = "Unknown"

            else:

                input_data[column] = 0.0

    # --------------------------------------------------------
    # Fill missing engineered categorical value
    # --------------------------------------------------------

    if (
        "Scheduled_Days_Category"
        in input_data.columns
    ):

        input_data[
            "Scheduled_Days_Category"
        ] = input_data[
            "Scheduled_Days_Category"
        ].fillna("Standard")

    # --------------------------------------------------------
    # Fill numerical NaN values
    # --------------------------------------------------------

    for column in input_data.columns:

        if (
            pd.api.types.is_numeric_dtype(
                input_data[column]
            )
        ):

            input_data[column] = (
                input_data[column]
                .replace(
                    [np.inf, -np.inf],
                    np.nan
                )
                .fillna(0)
            )

    # --------------------------------------------------------
    # Keep EXACT training column order
    # --------------------------------------------------------

    input_data = input_data[
        expected_columns
    ].copy()

    return input_data


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-left">
            <span class="hero-badge">Supply Chain Risk Intelligence</span>
            <div class="hero-title" aria-label="LogisChain AI System"><span class="line"><span>Logis<span class="serif">Chain</span></span></span><span class="line"><span class="outline">AI</span> <span class="serif">System</span></span></div>
            <div class="hero-sub">AI-Powered Supply Chain Risk Intelligence &amp; Financial Decision System</div>
            <div class="hero-text">LogisChain AI System connects <b>operational shipment risk</b> with <b>financial exposure, trade-finance risk, expected loss and financial decision-making</b>.</div>
            <div class="hero-chips"><span>Late Delivery Risk</span><span>Expected Loss</span><span>Trade Finance</span></div>
        </div>
        <div class="hero-right"><div class="hero-capsule">
            <svg class="hero-orca" viewBox="0 0 338 392" xmlns="http://www.w3.org/2000/svg" aria-label="LogisChain AI System mark"><path fill="#1C1C1C" fill-rule="evenodd" d="M152 391C89 384 35 343 12 285C-20 205 14 112 90 73C101 67 116 61 122 60C128 58 132 55 135 50C137 45 137 44 138 24C138 12 139 2 139 1C142 -2 165 2 178 8C199 18 212 33 223 58C224 62 225 63 229 64C235 66 254 76 261 81C308 112 336 161 338 216C339 258 318 289 280 302C272 305 271 305 252 305C220 306 195 299 162 281C147 273 149 273 142 280C132 291 121 297 108 300C91 303 87 300 94 289C96 287 98 281 100 276C103 266 106 264 111 262C121 259 112 254 94 254C80 254 73 257 64 267C55 276 52 283 52 296C52 311 55 318 65 327C76 338 76 338 86 328C98 316 111 310 128 308C150 306 182 324 163 328C156 329 148 332 142 336C132 342 126 345 122 347C116 349 116 351 123 353C131 355 138 359 146 366C158 376 164 379 171 381C178 383 180 385 179 389C178 392 168 393 152 391ZM252 275C263 270 269 254 263 243C255 229 234 219 210 219C198 219 197 219 192 222C180 229 180 240 193 254C209 272 237 281 252 275Z"/></svg>
        </div></div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# NAVIGATION
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🚚 Shipment Risk",
        "💰 Financial Risk",
        "💳 Trade Finance Risk"
    ]
)


# ============================================================
# TAB 1: SHIPMENT RISK
# ============================================================

with tab1:

    fancy_header(
        "Shipment Late Delivery Risk Predictor"
    )

    st.write(
        "Provide shipment and order information to "
        "predict the likelihood of delayed delivery."
    )

    callout("info", "Modify the shipment, order, and financial information below to evaluate a particular delivery.")

    # --------------------------------------------------------
    # SHIPMENT INFORMATION
    # --------------------------------------------------------

    with st.container(border=True):

        form_section(
            "01",
            "Shipment Information",
            "The shipment method and its destination."
        )

        col1, col2, col3 = st.columns(3, gap="large")

        with col1:

            form_group("Shipping")

            shipping_mode = st.selectbox(
                "Shipping Mode",
                [
                    "Standard Class",
                    "Second Class",
                    "First Class",
                    "Same Day"
                ]
            )

            shipment_days = st.number_input(
                "Days for shipment (scheduled)",
                min_value=0,
                max_value=10,
                value=4
            )

            order_quantity = st.number_input(
                "Order Item Quantity",
                min_value=1,
                max_value=100,
                value=1
            )

        with col2:

            form_group("Customer & Market")

            customer_segment = st.selectbox(
                "Customer Segment",
                [
                    "Consumer",
                    "Corporate",
                    "Home Office"
                ]
            )

            market = st.selectbox(
                "Market",
                [
                    "USCA",
                    "LATAM",
                    "Europe",
                    "Africa",
                    "Pacific Asia"
                ]
            )

            order_country = st.text_input(
                "Order Country",
                value="United States"
            )

        with col3:

            form_group("Destination")

            order_region = st.text_input(
                "Order Region",
                value="West"
            )

            order_state = st.text_input(
                "Order State",
                value="California"
            )

            customer_country = st.text_input(
                "Customer Country",
                value="United States"
            )

    # --------------------------------------------------------
    # PRODUCT INFORMATION
    # --------------------------------------------------------

    with st.container(border=True):

        form_section(
            "02",
            "Product & Order Information",
            "The items being transported and their monetary value."
        )

        col4, col5, col6 = st.columns(3, gap="large")

        with col4:

            form_group("Product")

            category_name = st.text_input(
                "Category Name",
                value="Sporting Goods"
            )

            product_name = st.text_input(
                "Product Name",
                value="Product"
            )

        with col5:

            form_group("Pricing")

            product_price = st.number_input(
                "Product Price",
                min_value=0.0,
                value=100.0
            )

            order_item_price = st.number_input(
                "Order Item Product Price",
                min_value=0.0,
                value=100.0
            )

        with col6:

            form_group("Sales")

            sales = st.number_input(
                "Sales",
                min_value=0.0,
                value=100.0
            )

            sales_customer = st.number_input(
                "Sales per customer",
                min_value=0.0,
                value=100.0
            )

    # --------------------------------------------------------
    # FINANCIAL INPUT
    # --------------------------------------------------------

    with st.container(border=True):

        form_section(
            "03",
            "Shipment Financial Information",
            "Order profit margins, applied discounts, and overall profitability."
        )

        col7, col8, col9, col10 = st.columns(4, gap="large")

        with col7:

            form_group("Benefit")

            benefit = st.number_input(
                "Benefit per order",
                value=10.0
            )

        with col8:

            form_group("Discount")

            discount = st.number_input(
                "Order Item Discount",
                min_value=0.0,
                value=5.0
            )

        with col9:

            form_group("Discount Rate")

            discount_rate = st.number_input(
                "Order Item Discount Rate",
                min_value=0.0,
                max_value=1.0,
                value=0.10
            )

        with col10:

            form_group("Profit")

            profit_ratio = st.number_input(
                "Order Item Profit Ratio",
                value=0.10
            )

    st.markdown(
        '<div class="fs-note">The model integrates these operational '
        'and financial details into its established feature processing pipeline.</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    predict_button = st.button(
        "🔮 Predict Delivery Risk",
        type="primary",
        use_container_width=True
    )

    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        try:

            # ------------------------------------------------
            # Start from dashboard template
            # ------------------------------------------------

            if isinstance(
                template,
                pd.DataFrame
            ):

                if len(template) > 0:

                    input_data = (
                        template.iloc[[0]]
                        .copy()
                    )

                else:

                    input_data = pd.DataFrame(
                        [{}]
                    )

            elif isinstance(
                template,
                dict
            ):

                input_data = pd.DataFrame(
                    [template]
                )

            else:

                input_data = pd.DataFrame(
                    [template]
                )

            # ------------------------------------------------
            # USER INPUTS
            # ------------------------------------------------

            input_data["Shipping Mode"] = (
                shipping_mode
            )

            input_data[
                "Days for shipment (scheduled)"
            ] = shipment_days

            input_data[
                "Order Item Quantity"
            ] = order_quantity

            input_data[
                "Customer Segment"
            ] = customer_segment

            input_data["Market"] = market

            input_data["Order Country"] = (
                order_country
            )

            input_data["Customer Country"] = (
                customer_country
            )

            input_data["Order Region"] = (
                order_region
            )

            input_data["Order State"] = (
                order_state
            )

            input_data["Category Name"] = (
                category_name
            )

            input_data["Product Name"] = (
                product_name
            )

            input_data["Product Price"] = (
                product_price
            )

            input_data[
                "Order Item Product Price"
            ] = order_item_price

            input_data["Sales"] = sales

            input_data[
                "Sales per customer"
            ] = sales_customer

            input_data[
                "Benefit per order"
            ] = benefit

            input_data[
                "Order Item Discount"
            ] = discount

            input_data[
                "Order Item Discount Rate"
            ] = discount_rate

            input_data[
                "Order Item Profit Ratio"
            ] = profit_ratio

            # ------------------------------------------------
            # REQUIRED RAW COLUMNS FOR FEATURE ENGINEERING
            # ------------------------------------------------

            input_data[
                "Order Profit Per Order"
            ] = benefit

            input_data[
                "order date (DateOrders)"
            ] = "2017-01-15"

            input_data["Latitude"] = 0.0

            input_data["Longitude"] = 0.0

            input_data["Order Id"] = 1

            input_data["Customer Id"] = 1

            # ------------------------------------------------
            # CREATE ALL ENGINEERED FEATURES
            # ------------------------------------------------

            input_data = create_dashboard_features(
                input_data
            )

            # ------------------------------------------------
            # CHECK IMPORTANT ENGINEERED FEATURES
            # ------------------------------------------------

            required_engineered_features = [
                "Revenue_per_Quantity",
                "Order_Month",
                "Order_Year",
                "Price_Discount_Interaction",
                "Customer_Sales_Ratio",
                "Scheduled_Days_Category",
                "Discount_Impact",
                "Scheduled_Days_Squared",
                "Profit_Margin",
                "Order_Quarter",
                "Price_per_Quantity",
                "Latitude_Absolute",
                "Item_Product_Price_Ratio",
                "Order_WeekOfYear",
                "Shipping_Discount_Interaction",
                "Longitude_Absolute",
                "Order_DayOfWeek",
                "Customer_Order_Count",
                "Quantity_Discount_Interaction",
                "Items_Per_Order",
                "Is_Weekend",
                "Order_Day",
                "Profit_per_Quantity",
                "Net_Sales_After_Discount",
                "Item_vs_Product_Price",
                "Geographic_Magnitude"
            ]

            missing_engineered = [
                column
                for column
                in required_engineered_features
                if column not in input_data.columns
            ]

            if missing_engineered:

                raise ValueError(
                    "Feature engineering failed. "
                    "Missing engineered features: "
                    + str(missing_engineered)
                )

            # ------------------------------------------------
            # ALIGN WITH TRAINING DATA
            # ------------------------------------------------

            input_data = prepare_dashboard_input(
                input_data,
                preprocessor
            )

            # ------------------------------------------------
            # FINAL VALIDATION
            # ------------------------------------------------

            if hasattr(
                preprocessor,
                "feature_names_in_"
            ):

                expected_columns = list(
                    preprocessor.feature_names_in_
                )

                missing_columns = [
                    column
                    for column
                    in expected_columns
                    if column not in input_data.columns
                ]

                if missing_columns:

                    raise ValueError(
                        "Columns are still missing after "
                        "feature engineering: "
                        + str(missing_columns)
                    )

            # ------------------------------------------------
            # PREPROCESS
            # ------------------------------------------------

            processed_data = (
                preprocessor.transform(
                    input_data
                )
            )

            # ------------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------------

            prediction = model.predict(
                processed_data
            )[0]

            probability = model.predict_proba(
                processed_data
            )[0][1]

            # ------------------------------------------------
            # RISK LEVEL
            # ------------------------------------------------

            if probability < 0.40:

                risk = "LOW"
                emoji = "🟢"

            elif probability < 0.70:

                risk = "MEDIUM"
                emoji = "🟡"

            else:

                risk = "HIGH"
                emoji = "🔴"

            # ------------------------------------------------
            # RESULT
            # ------------------------------------------------

            st.markdown("---")

            fancy_subheader(
                "Prediction Result"
            )

            result_col1, result_col2, result_col3 = (
                st.columns(3)
            )

            with result_col1:

                st.metric(
                    "Late Delivery Probability",
                    f"{probability:.2%}"
                )

            with result_col2:

                if prediction == 1:

                    st.metric(
                        "Prediction",
                        "Late Delivery"
                    )

                else:

                    st.metric(
                        "Prediction",
                        "On Time"
                    )

            with result_col3:

                st.metric(
                    "Risk Level",
                    f"{emoji} {risk}"
                )

            if prediction == 1:

                callout(
                    "warn",
                    "⚠️ The model predicts a higher "
                    "likelihood of late delivery."
                )

            else:

                callout(
                    "ok",
                    "✅ The model predicts that this "
                    "shipment is likely to be delivered "
                    "on time."
                )

            fancy_subheader("Late Delivery Probability")

            st.caption(
                "Higher values indicate a greater estimated likelihood of late delivery."
            )

            gauge(
                float(probability)
            )

        except Exception as e:

            st.error(
                "Prediction failed."
            )

            st.code(
                str(e)
            )


# ============================================================
# TAB 2: FINANCIAL RISK
# ============================================================

with tab2:

    fancy_header(
        "Supply Chain Financial Risk"
    )

    st.write(
        "Financial risk arising from shipment delays."
    )

    st.caption(
        "Exposure percentages indicate the proportion of overall revenue or profit impacted by shipment delays."
    )

    if not financial_summary.empty:

        total_revenue = get_metric(
            financial_summary,
            "Total Revenue"
        )

        delayed_revenue = get_metric(
            financial_summary,
            "Delayed Shipment Revenue"
        )

        revenue_exposure = get_metric(
            financial_summary,
            "Revenue Exposure %"
        )

        total_profit = get_metric(
            financial_summary,
            "Total Profit"
        )

        delayed_profit = get_metric(
            financial_summary,
            "Delayed Shipment Profit"
        )

        profit_exposure = get_metric(
            financial_summary,
            "Profit Exposure %"
        )

        # ----------------------------------------------------
        # KPI ROW 1
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Revenue",
                f"${total_revenue:,.2f}"
            )

        with col2:

            st.metric(
                "Delayed Shipment Revenue",
                f"${delayed_revenue:,.2f}"
            )

        with col3:

            st.metric(
                "Revenue Exposure",
                f"{revenue_exposure:.2f}%"
            )

        # ----------------------------------------------------
        # KPI ROW 2
        # ----------------------------------------------------

        col4, col5, col6 = st.columns(3)

        with col4:

            st.metric(
                "Total Profit",
                f"${total_profit:,.2f}"
            )

        with col5:

            st.metric(
                "Delayed Shipment Profit",
                f"${delayed_profit:,.2f}"
            )

        with col6:

            st.metric(
                "Profit Exposure",
                f"{profit_exposure:.2f}%"
            )

        meter("Revenue Exposure", revenue_exposure)
        meter("Profit Exposure", profit_exposure)

        st.markdown("---")

        # ----------------------------------------------------
        # FINANCIAL RISK LEVEL
        # ----------------------------------------------------

        fancy_subheader(
            "Financial Risk by Shipment Level"
        )

        if not financial_level.empty:

            render_table(financial_level)

            if (
                "Revenue at Risk"
                in financial_level.columns
            ):

                chart_data = financial_level[
                    [
                        "Risk Level",
                        "Revenue at Risk"
                    ]
                ].copy()

                chart_data = chart_data.set_index(
                    "Risk Level"
                )

                fancy_subheader(
                    "Revenue at Risk"
                )

                styled_bar_chart(chart_data, height=320)

        else:

            callout("info", "Financial risk-level report is empty.")

    else:

        callout("warn", "Financial risk summary is not available.")


# ============================================================
# TAB 3: TRADE FINANCE RISK
# ============================================================

with tab3:

    fancy_header(
        "Trade Finance Risk Intelligence"
    )

    st.write(
        "Probability of default, financial exposure, anticipated losses, "
        "and decision-making insights."
    )

    callout("info", "Expected Loss is calculated using financial exposure, Default Probability, and the predefined Loss Given Default (LGD) assumption.")

    if not trade_summary.empty:

        total_shipments = get_metric(
            trade_summary,
            "Total Test Shipments"
        )

        total_exposure = get_metric(
            trade_summary,
            "Total Exposure"
        )

        total_expected_loss = get_metric(
            trade_summary,
            "Total Expected Loss"
        )

        average_pd = get_metric(
            trade_summary,
            "Average Probability of Default"
        )

        expected_loss_rate = get_metric(
            trade_summary,
            "Expected Loss Rate"
        )

        higher_risk_shipments = get_metric(
            trade_summary,
            "Higher Risk Shipments"
        )

        higher_risk_percentage = get_metric(
            trade_summary,
            "Higher Risk Shipment Percentage"
        )

        lgd = get_metric(
            trade_summary,
            "LGD Assumption"
        )

        # ----------------------------------------------------
        # KPI ROW 1
        # ----------------------------------------------------

        col1, col2, col3, col4 = (
            st.columns(4)
        )

        with col1:

            st.metric(
                "Test Shipments",
                f"{int(total_shipments):,}"
            )

        with col2:

            st.metric(
                "Total Exposure",
                f"${total_exposure:,.2f}"
            )

        with col3:

            st.metric(
                "Expected Loss",
                f"${total_expected_loss:,.2f}"
            )

        with col4:

            st.metric(
                "Average PD",
                f"{average_pd:.2%}"
            )

        # ----------------------------------------------------
        # KPI ROW 2
        # ----------------------------------------------------

        col5, col6, col7, col8 = (
            st.columns(4)
        )

        with col5:

            st.metric(
                "Expected Loss Rate",
                f"{expected_loss_rate:.2%}"
            )

        with col6:

            st.metric(
                "Higher Risk Shipments",
                f"{int(higher_risk_shipments):,}"
            )

        with col7:

            st.metric(
                "Higher Risk %",
                f"{higher_risk_percentage:.2f}%"
            )

        with col8:

            st.metric(
                "LGD Assumption",
                f"{lgd:.0%}"
            )

        meter("Average Probability of Default", average_pd * 100)
        meter("Higher Risk Shipments", higher_risk_percentage)

        st.markdown("---")

        # ----------------------------------------------------
        # RISK GRADE DISTRIBUTION
        # ----------------------------------------------------

        fancy_subheader(
            "Risk Grade Distribution"
        )

        if not trade_results.empty:

            if "Risk_Grade" in trade_results.columns:

                grade_counts = (
                    trade_results[
                        "Risk_Grade"
                    ]
                    .value_counts()
                    .rename_axis(
                        "Risk Grade"
                    )
                    .to_frame(
                        "Shipments"
                    )
                )

                styled_bar_chart(grade_counts, height=320)

                render_table(grade_counts, index=True)

            # ------------------------------------------------
            # FINANCIAL DECISION DISTRIBUTION
            # ------------------------------------------------

            if (
                "Financial_Decision"
                in trade_results.columns
            ):

                fancy_subheader(
                    "Financial Decision Distribution"
                )

                decision_counts = (
                    trade_results[
                        "Financial_Decision"
                    ]
                    .value_counts()
                    .rename_axis(
                        "Financial Decision"
                    )
                    .to_frame(
                        "Shipments"
                    )
                )

                styled_bar_chart(decision_counts, height=320)

                render_table(decision_counts, index=True)

            # ------------------------------------------------
            # EXPECTED LOSS BY RISK GRADE
            # ------------------------------------------------

            if (
                "Risk_Grade"
                in trade_results.columns
                and
                "Expected_Loss"
                in trade_results.columns
            ):

                fancy_subheader(
                    "Expected Loss by Risk Grade"
                )

                loss_by_grade = (
                    trade_results
                    .groupby(
                        "Risk_Grade"
                    )[
                        "Expected_Loss"
                    ]
                    .sum()
                    .sort_values(
                        ascending=False
                    )
                    .to_frame(
                        "Expected Loss"
                    )
                )

                styled_bar_chart(loss_by_grade, height=320)

                render_table(loss_by_grade, index=True)

            # ------------------------------------------------
            # RISK RESULTS SAMPLE
            # ------------------------------------------------

            fancy_subheader(
                "Trade Finance Risk Results"
            )

            render_table(trade_results.head(100), max_height=520)

        else:

            callout("info", "Trade finance risk results are empty.")

    else:

        callout("warn", "Trade finance risk summary is not available.")


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        <b>LogisChain AI System</b> | Supply Chain Risk Analysis &amp;
        Financial Decision-Making Support System
    </div>
    """,
    unsafe_allow_html=True
)
