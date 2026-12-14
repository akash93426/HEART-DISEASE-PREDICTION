import os
import io
import html
import base64
import datetime
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CardioCare AI | Heart Health",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "heart_disease_cleaned.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "ebm_model.joblib")
FEATURE_PATH = os.path.join(BASE_DIR, "models", "ebm_feature_names.joblib")
RESULTS_PATH = os.path.join(BASE_DIR, "results", "model_evaluation_results.csv")
IMPORTANCE_PATH = os.path.join(
    BASE_DIR, "explainability", "ebm_shap_feature_importance.png"
)
SUMMARY_PATH = os.path.join(
    BASE_DIR, "explainability", "ebm_shap_summary_plot.png"
)

# Colour palette used in charts
PALETTE = ["#7C3AED", "#EC4899", "#F59E0B", "#10B981", "#3B82F6", "#EF4444"]

# ---------------------------------------------------------
# Full-form labels for the coded (short-form) dataset values.
# The model still receives the short codes; only the display changes.
# ---------------------------------------------------------
SEX_LABELS = {
    "M": "Male",
    "F": "Female",
}

CHEST_PAIN_LABELS = {
    "ATA": "Atypical Angina",
    "NAP": "Non-Anginal Pain",
    "ASY": "Asymptomatic (no chest pain symptoms)",
    "TA": "Typical Angina",
}

RESTING_ECG_LABELS = {
    "Normal": "Normal",
    "ST": "ST-T Wave Abnormality",
    "LVH": "Left Ventricular Hypertrophy (thickened heart muscle)",
}

EXERCISE_ANGINA_LABELS = {
    "N": "No",
    "Y": "Yes",
}

ST_SLOPE_LABELS = {
    "Up": "Upsloping",
    "Flat": "Flat",
    "Down": "Downsloping",
}

# Plain-language meaning of each model feature (used in explanations)
FEATURE_DESCRIPTIONS = {
    "Age": "Age (years)",
    "RestingBP": "Resting Blood Pressure",
    "Cholesterol": "Serum Cholesterol",
    "FastingBS": "Fasting Blood Sugar above 120 mg/dL",
    "MaxHR": "Maximum Heart Rate achieved",
    "Oldpeak": "Oldpeak (ST depression during exercise)",
    "Sex_M": "Sex: Male",
    "ChestPainType_ATA": "Chest Pain Type: Atypical Angina",
    "ChestPainType_NAP": "Chest Pain Type: Non-Anginal Pain",
    "ChestPainType_TA": "Chest Pain Type: Typical Angina",
    "ChestPainType_ASY": "Chest Pain Type: Asymptomatic",
    "RestingECG_Normal": "Resting ECG: Normal",
    "RestingECG_ST": "Resting ECG: ST-T Wave Abnormality",
    "RestingECG_LVH": "Resting ECG: Left Ventricular Hypertrophy",
    "ExerciseAngina_Y": "Exercise-Induced Angina: Yes",
    "ST_Slope_Flat": "ST Slope: Flat",
    "ST_Slope_Up": "ST Slope: Upsloping",
    "ST_Slope_Down": "ST Slope: Downsloping",
}


def friendly_feature_name(name):
    """Turn an encoded feature name into a readable label."""
    return FEATURE_DESCRIPTIONS.get(name, str(name).replace("_", " "))


def attribute_label(key, pv):
    """Readable label for one patient attribute, including its entered value."""
    v = pv.get(key)
    if key == "Sex":
        return f"Sex: {SEX_LABELS.get(v, v)}"
    if key == "ChestPainType":
        return f"Chest Pain Type: {CHEST_PAIN_LABELS.get(v, v)}"
    if key == "RestingECG":
        return f"Resting ECG: {RESTING_ECG_LABELS.get(v, v)}"
    if key == "ExerciseAngina":
        return f"Exercise-Induced Angina: {EXERCISE_ANGINA_LABELS.get(v, v)}"
    if key == "ST_Slope":
        return f"ST Slope: {ST_SLOPE_LABELS.get(v, v)}"
    if key == "FastingBS":
        return f"Fasting Blood Sugar > 120 mg/dL: {'Yes' if v == 1 else 'No'}"
    numeric = {
        "Age": "Age (years)",
        "RestingBP": "Resting Blood Pressure (mm Hg)",
        "Cholesterol": "Cholesterol (mg/dL)",
        "MaxHR": "Maximum Heart Rate (bpm)",
        "Oldpeak": "Oldpeak (ST depression)",
    }
    return f"{numeric.get(key, key)} = {v}"


def group_shap_by_attribute(shap_series, pv):
    """Add up the SHAP values of one-hot columns so each patient attribute
    appears once, labelled with the value the user entered."""
    grouped = {}
    for name, value in shap_series.items():
        key = name if name in pv else name.rsplit("_", 1)[0]
        grouped[key] = grouped.get(key, 0.0) + float(value)
    series = pd.Series(
        {attribute_label(k, pv): v for k, v in grouped.items()}
    )
    return series.sort_values(key=lambda s: s.abs(), ascending=False)


def feature_label_with_value(name, patient_values):
    """Readable feature label that also states this patient's value.

    One-hot columns such as ChestPainType_ATA are 1 only for the patient's
    own category and 0 for the others, so the label says Yes/No to avoid
    implying the patient has a category they did not select.
    """
    base = friendly_feature_name(name)
    if name in patient_values:
        return f"{base} = {patient_values[name]}"
    if "_" in name:
        prefix, category = name.rsplit("_", 1)
        if prefix in patient_values:
            active = str(patient_values[prefix]) == category
            return f"{base}? {'Yes' if active else 'No'}"
    return base


def encode_frame(df, feature_names):
    """Encode raw rows into the exact columns the EBM model expects.

    pd.get_dummies(..., drop_first=True) is wrong for a single patient row:
    every categorical column has only one level, so drop_first removes it and
    all categories silently become 0 (e.g. Male is encoded as Female).
    Here each model column is built explicitly instead:
      * numeric column            -> copied as a number
      * 'Prefix_Category' column  -> 1.0 if df[Prefix] == Category else 0.0
    """
    out = {}
    problems = []
    for f in feature_names:
        if f in df.columns:
            out[f] = pd.to_numeric(df[f], errors="coerce").astype(float)
        elif "_" in f and f.rsplit("_", 1)[0] in df.columns:
            prefix, category = f.rsplit("_", 1)
            out[f] = (df[prefix].astype(str) == category).astype(float)
        else:
            problems.append(f)
    if problems:
        raise ValueError(
            "Model feature(s) could not be built from the input: "
            + ", ".join(problems)
        )
    return pd.DataFrame(out, index=df.index)[list(feature_names)]


def build_report_html(result, grouped_shap, chart_png):
    """Self-contained, printable HTML report: result + SHAP explanation."""
    e = html.escape
    pv = result["patient_values"]
    prob = result["probability"]
    present = result["prediction"] == 1
    label = "Heart Disease Present" if present else "Heart Disease Absent"
    stamp = datetime.datetime.now().strftime("%d %b %Y, %H:%M")

    inputs = [
        ("Age", f"{pv['Age']} years"),
        ("Sex", SEX_LABELS.get(pv["Sex"], pv["Sex"])),
        ("Chest Pain Type",
         CHEST_PAIN_LABELS.get(pv["ChestPainType"], pv["ChestPainType"])),
        ("Resting Blood Pressure", f"{pv['RestingBP']} mm Hg"),
        ("Cholesterol", f"{pv['Cholesterol']} mg/dL"),
        ("Fasting Blood Sugar > 120 mg/dL",
         "Yes" if pv["FastingBS"] == 1 else "No"),
        ("Resting ECG",
         RESTING_ECG_LABELS.get(pv["RestingECG"], pv["RestingECG"])),
        ("Maximum Heart Rate", f"{pv['MaxHR']} bpm"),
        ("Exercise-Induced Angina",
         EXERCISE_ANGINA_LABELS.get(pv["ExerciseAngina"],
                                    pv["ExerciseAngina"])),
        ("Oldpeak (ST depression)", f"{pv['Oldpeak']}"),
        ("ST Slope", ST_SLOPE_LABELS.get(pv["ST_Slope"], pv["ST_Slope"])),
    ]
    inputs_rows = "".join(
        f"<tr><td>{e(str(a))}</td><td>{e(str(b))}</td></tr>"
        for a, b in inputs
    )

    prob_html = ""
    if prob is not None:
        prob_html = (
            f"<p><b>Model-estimated probability of heart disease:</b> "
            f"{prob * 100:.1f}%</p>"
        )

    shap_html = ""
    if grouped_shap is not None and len(grouped_shap) > 0:
        rows = ""
        for feat, val in grouped_shap.head(10).items():
            direction = ("Toward heart disease" if val > 0
                         else "Away from heart disease" if val < 0
                         else "No contribution")
            rows += (f"<tr><td>{e(str(feat))}</td><td>{val:+.5f}</td>"
                     f"<td>{direction}</td></tr>")
        img = ""
        if chart_png:
            b64 = base64.b64encode(chart_png).decode()
            img = (f'<img alt="SHAP explanation" style="max-width:100%" '
                   f'src="data:image/png;base64,{b64}">')
        toward = [(f, v) for f, v in grouped_shap.items() if v > 0][:3]
        away = [(f, v) for f, v in grouped_shap.items() if v < 0][:3]
        t_html = "".join(f"<li>{e(str(f))} ({v:+.3f})</li>"
                         for f, v in toward) or "<li>None</li>"
        a_html = "".join(f"<li>{e(str(f))} ({v:+.3f})</li>"
                         for f, v in away) or "<li>None</li>"
        shap_html = f"""
<h2>Why did the model make this prediction? (SHAP)</h2>
<p>SHAP values show how much each patient attribute moved the model output
for this record. Positive values push toward Heart Disease Present; negative
values push away. These describe model behaviour, not medical causes.</p>
{img}
<table><tr><th>Feature</th><th>SHAP contribution</th><th>Direction</th></tr>
{rows}</table>
<table style="margin-top:14px"><tr>
<th>Main factors toward heart disease</th>
<th>Main factors away from heart disease</th></tr>
<tr><td><ul>{t_html}</ul></td><td><ul>{a_html}</ul></td></tr></table>"""
    else:
        shap_html = ("<h2>SHAP explanation</h2><p>The individual SHAP "
                     "explanation could not be calculated for this record."
                     "</p>")

    bg = "#FEE2E2" if present else "#D1FAE5"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>CardioCare AI - Patient Report</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;color:#1E1B4B;max-width:820px;
margin:30px auto;padding:0 20px;line-height:1.5}}
h1{{color:#6D28D9;margin-bottom:0}}
h2{{border-bottom:2px solid #EC4899;padding-bottom:4px;margin-top:28px}}
table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #DDD6FE;padding:6px 10px;text-align:left;
font-size:14px;vertical-align:top}}
th{{background:#F5F3FF}}
.result{{padding:14px;border-radius:10px;font-size:18px;font-weight:bold;
background:{bg}}}
.warn{{background:#FEF3C7;padding:12px;border-radius:8px;font-size:13px}}
small{{color:#6B7280}}
</style></head><body>
<h1>CardioCare AI</h1>
<small>Heart disease prediction - research prototype report</small>
<p><b>Generated:</b> {e(stamp)}<br>
<b>Model:</b> Explainable Boosting Machine</p>

<h2>Prediction result</h2>
<div class="result">{e(label)}</div>
{prob_html}

<h2>Patient details entered</h2>
<table><tr><th>Attribute</th><th>Value</th></tr>{inputs_rows}</table>
{shap_html}

<h2>Important notice</h2>
<div class="warn">This report comes from an academic research prototype. It is
not a medical diagnosis, has not been clinically validated, and must not guide
treatment decisions. Please consult a qualified doctor for any health
concern.</div>
</body></html>"""


# =========================================================
# 2. COLOURFUL THEME
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --violet: #7C3AED;
    --pink: #EC4899;
    --orange: #F59E0B;
    --green: #10B981;
    --blue: #3B82F6;
    --red: #EF4444;
    --ink: #1E1B4B;
    --muted: #6B7280;
    --border: #EDE9FE;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 0%, #FCE7F3 0%, transparent 35%),
        radial-gradient(circle at 95% 10%, #E0E7FF 0%, transparent 40%),
        radial-gradient(circle at 50% 100%, #FEF3C7 0%, transparent 40%),
        #FAF7FF;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #4C1D95 0%, #6D28D9 45%, #DB2777 100%);
    border-right: none;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 10px 14px;
    border-radius: 12px;
    font-weight: 600;
    transition: 0.2s;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.18);
    transform: translateX(3px);
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.25);
}

.brand-box { padding: 12px 0 20px 0; }

.brand-name {
    font-family: 'Manrope', sans-serif;
    font-size: 26px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.8px;
}

.brand-tag {
    font-size: 10px;
    letter-spacing: 2px;
    color: #FBCFE8;
    margin-top: 5px;
}

.sidebar-status {
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 14px;
    padding: 14px;
    margin-top: 20px;
    font-size: 12px;
    line-height: 1.7;
    backdrop-filter: blur(6px);
}

/* ---------- Page headers ---------- */
.page-eyebrow {
    display: inline-block;
    background: linear-gradient(90deg, #7C3AED, #EC4899);
    color: white;
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 2px;
    padding: 5px 12px;
    border-radius: 20px;
    margin-bottom: 12px;
}

.page-title {
    font-family: 'Manrope', sans-serif;
    background: linear-gradient(90deg, #4C1D95, #DB2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 38px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1.1px;
    margin-bottom: 8px;
}

.page-subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 28px;
    line-height: 1.7;
}

/* ---------- Project title ---------- */
.project-title {
    font-family: 'Manrope', sans-serif;
    background: linear-gradient(90deg, #4C1D95, #DB2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 28px;
    line-height: 1.3;
    font-weight: 800;
    letter-spacing: -0.6px;
    margin-bottom: 18px;
}

/* ---------- Hero ---------- */
.hero-banner {
    background: linear-gradient(120deg, #6D28D9 0%, #DB2777 55%, #F59E0B 100%);
    border-radius: 24px;
    padding: 36px 38px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 18px 40px rgba(124,58,237,0.30);
    position: relative;
    overflow: hidden;
}

.hero-banner::after {
    content: "❤";
    position: absolute;
    right: 40px;
    top: 10px;
    font-size: 170px;
    color: rgba(255,255,255,0.13);
}

.hero-kicker {
    color: #FEF3C7;
    font-size: 11px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-bottom: 12px;
}

.hero-title {
    color: #FFFFFF;
    font-family: 'Manrope', sans-serif;
    font-size: 34px;
    font-weight: 800;
    line-height: 1.3;
    margin-bottom: 10px;
}

.hero-description {
    color: #FFF1F9;
    font-size: 14px;
    line-height: 1.8;
    max-width: 700px;
}

.hero-pill {
    display: inline-block;
    background: rgba(255,255,255,0.20);
    color: #FFFFFF;
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 30px;
    padding: 7px 14px;
    margin-top: 16px;
    margin-right: 6px;
    font-size: 11px;
    font-weight: 600;
}

/* ---------- Metric cards ---------- */
.metric-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-top: 5px solid var(--a1);
    border-radius: 18px;
    padding: 20px;
    min-height: 150px;
    box-shadow: 0 8px 24px rgba(124,58,237,0.10);
    transition: 0.25s;
}

.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 14px 30px rgba(124,58,237,0.20);
}

.metric-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
}

.metric-label {
    color: #6B7280;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.metric-icon {
    background: linear-gradient(135deg, var(--a1), var(--a2));
    color: #FFFFFF;
    width: 38px;
    height: 38px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    box-shadow: 0 6px 14px rgba(0,0,0,0.15);
}

.metric-value {
    font-family: 'Manrope', sans-serif;
    background: linear-gradient(90deg, var(--a1), var(--a2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.8px;
}

.metric-note {
    color: #9CA3AF;
    font-size: 11px;
    margin-top: 7px;
}

/* ---------- Sections & panels ---------- */
.section-heading {
    font-family: 'Manrope', sans-serif;
    color: var(--ink);
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.4px;
    margin-top: 30px;
    margin-bottom: 5px;
    padding-left: 12px;
    border-left: 5px solid var(--pink);
}

.section-description {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 17px;
    padding-left: 17px;
}

.panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 16px;
    box-shadow: 0 6px 20px rgba(124,58,237,0.07);
}

.panel-title {
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 17px;
}

.status-tag {
    display: inline-block;
    padding: 6px 13px;
    border-radius: 20px;
    background: linear-gradient(90deg, #10B981, #3B82F6);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 700;
}

/* ---------- Inputs & buttons ---------- */
div.stButton > button,
div[data-testid="stDownloadButton"] button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #7C3AED, #EC4899);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 700;
    transition: 0.25s;
    box-shadow: 0 8px 18px rgba(236,72,153,0.30);
}

div.stButton > button:hover,
div[data-testid="stDownloadButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg, #6D28D9, #DB2777);
    color: white;
    border: none;
    transform: translateY(-2px);
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 10px;
}

.stTabs [data-baseweb="tab-list"] { gap: 12px; }

.stTabs [data-baseweb="tab"] {
    font-weight: 700;
    background: #FFFFFF;
    border-radius: 12px 12px 0 0;
    padding: 8px 18px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #EDE9FE, #FCE7F3);
    color: #6D28D9;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
}

div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #F5F3FF, #FDF2F8);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 8px;
    border: 1px solid var(--border);
}

.footer {
    border-top: 1px solid #E9D5FF;
    padding-top: 20px;
    margin-top: 40px;
    text-align: center;
    color: #8B5CF6;
    font-size: 11px;
    line-height: 1.8;
}

@media (max-width: 768px) {
    .page-title { font-size: 27px; }
    .hero-title { font-size: 24px; }
    .project-title { font-size: 20px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_results(path):
    return pd.read_csv(path)


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="page-eyebrow">{eyebrow}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, icon, note, c1="#7C3AED", c2="#EC4899"):
    st.markdown(f"""
    <div class="metric-card" style="--a1:{c1};--a2:{c2};">
        <div class="metric-top">
            <div class="metric-label">{label}</div>
            <div class="metric-icon">{icon}</div>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def panel_heading(title, subtitle=""):
    st.markdown(f"""
    <div class="panel-title">{title}</div>
    <div class="panel-subtitle">{subtitle}</div>
    """, unsafe_allow_html=True)


required_files = {
    "Dataset": DATA_PATH,
    "Trained EBM model": MODEL_PATH,
    "Model feature names": FEATURE_PATH
}

missing_files = [
    name for name, path in required_files.items()
    if not os.path.exists(path)
]

if missing_files:
    st.error("Some required project files are missing.")

    for name in missing_files:
        st.write(f"**{name}:** {required_files[name]}")

    st.stop()


data = load_data(DATA_PATH)
model = load_model(MODEL_PATH)
feature_names = joblib.load(FEATURE_PATH)

results = None

if os.path.exists(RESULTS_PATH):
    results = load_results(RESULTS_PATH)


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div style="font-size:34px;">❤️</div>
        <div class="brand-name">CardioCare AI</div>
        <div class="brand-tag">HEART HEALTH INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        "<div style='font-size:10px;letter-spacing:1.5px;"
        "color:#FBCFE8;margin-bottom:12px;'>WORKSPACE</div>",
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Heart Disease Prediction",
            "Model Analytics",
            "Explainable AI",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div class="sidebar-status">
        <span style="color:#86EFAC;">●</span>
        <b>Research Workspace</b><br>
        Machine learning dashboard<br>
        <span style="color:#FBCFE8;">Academic prototype</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("CARDIOCARE AI · MSc PROJECT")


# =========================================================
# 5. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="project-title">CardioCare AI: Heart Disease Prediction '
        'Using Explainable Artificial Intelligence (XAI)</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero-banner">
        <div class="hero-kicker">HEART HEALTH ANALYTICS PLATFORM</div>
        <div class="hero-title">Understand the data.<br>Explore the model.</div>
        <div class="hero-description">
            An interactive research dashboard for heart disease
            classification, machine learning evaluation, and
            explainable artificial intelligence.
        </div>
        <div class="hero-pill">● MACHINE LEARNING</div>
        <div class="hero-pill">● EXPLAINABLE AI</div>
        <div class="hero-pill">● RESEARCH PROTOTYPE</div>
    </div>
    """, unsafe_allow_html=True)

    total_records = len(data)
    total_features = len(data.columns) - 1
    missing_values = int(data.isnull().sum().sum())

    total_models = len(results) if results is not None else 1

    if results is not None and "Accuracy" in results.columns:
        best_accuracy = results["Accuracy"].max() * 100
        accuracy_value = f"{best_accuracy:.1f}%"
    else:
        accuracy_value = "N/A"

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "DATASET RECORDS", f"{total_records:,}", "▤",
            "Available patient records", "#7C3AED", "#A78BFA"
        )

    with c2:
        metric_card(
            "INPUT FEATURES", str(total_features), "◈",
            "Predictor variables", "#EC4899", "#F97316"
        )

    with c3:
        metric_card(
            "MODELS EVALUATED", str(total_models), "⌘",
            "Models in results file", "#10B981", "#06B6D4"
        )

    with c4:
        metric_card(
            "BEST REPORTED ACCURACY", accuracy_value, "✓",
            "Highest listed accuracy", "#F59E0B", "#EF4444"
        )

    st.markdown(
        '<div class="section-heading">Dataset Insights</div>'
        '<div class="section-description">'
        'A quick overview of the data used in this research project.'
        '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 0.85])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading(
            "Heart Disease Distribution",
            "Number of records by target class"
        )

        if "HeartDisease" in data.columns:
            counts = data["HeartDisease"].map({
                0: "No Heart Disease",
                1: "Heart Disease"
            }).fillna(
                data["HeartDisease"].astype(str)
            ).value_counts()

            bar_colors = ["#10B981", "#EC4899", "#F59E0B", "#3B82F6"][:len(counts)]
            # Keep colours meaningful when both classes exist
            color_map = {
                "No Heart Disease": "#10B981",
                "Heart Disease": "#EC4899"
            }
            bar_colors = [color_map.get(i, "#7C3AED") for i in counts.index]

            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(9, 3.8),
                gridspec_kw={"width_ratios": [1.2, 1]}
            )
            fig.patch.set_alpha(0)

            bars = ax1.bar(counts.index, counts.values,
                           color=bar_colors, width=0.55)
            for bar in bars:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{int(bar.get_height()):,}",
                    ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#1E1B4B"
                )
            ax1.set_ylabel("Number of Records", color="#6B7280")
            ax1.tick_params(axis="x", rotation=0, labelsize=8)
            ax1.tick_params(axis="y", labelsize=9)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.spines["left"].set_color("#E9D5FF")
            ax1.spines["bottom"].set_color("#E9D5FF")
            ax1.grid(axis="y", alpha=0.2)
            ax1.set_facecolor("none")

            ax2.pie(
                counts.values,
                labels=counts.index,
                colors=bar_colors,
                autopct="%1.1f%%",
                startangle=90,
                wedgeprops={"width": 0.45, "edgecolor": "white"},
                textprops={"fontsize": 8, "color": "#1E1B4B"}
            )

            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            st.warning("HeartDisease target column not found.")

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        panel_heading(
            "Data Quality Summary",
            "Basic dataset checks"
        )

        st.metric("Total records", f"{len(data):,}")
        st.metric("Missing values", f"{missing_values:,}")
        st.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
        st.metric("Dataset columns", str(len(data.columns)))

        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Explore the Dataset</div>'
        '<div class="section-description">'
        'Preview the first records from the current dataset.'
        '</div>',
        unsafe_allow_html=True
    )

    with st.expander("Open dataset preview"):
        st.dataframe(data.head(15), use_container_width=True)

    st.info(
        "Academic prototype only. The model output is not a medical "
        "diagnosis and should not guide treatment decisions."
    )


# =========================================================
# 6. HEART DISEASE PREDICTION
# =========================================================

elif page == "Heart Disease Prediction":

    page_header(
        "PATIENT ASSESSMENT",
        "Heart Disease Prediction",
        "Enter the required patient attributes to view the "
        "classification produced by the trained research model."
    )

    st.warning(
        "Research use only. This model has not been established "
        "as a clinically validated diagnostic tool."
    )

    left, right = st.columns([1.35, 0.8], gap="large")

    with left:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("### Patient Information")
        st.caption("Complete the fields below.")

        with st.form("patient_prediction_form"):

            st.markdown("#### 🟣 01 · Demographic Information")

            a, b = st.columns(2)

            with a:
                age = st.number_input(
                    "Age", min_value=1, max_value=120, value=45
                )

            with b:
                sex = st.selectbox(
                    "Sex", list(SEX_LABELS.keys()),
                    format_func=lambda x: SEX_LABELS[x]
                )

            st.markdown("---")
            st.markdown("#### 🩷 02 · Clinical Measurements")

            a, b = st.columns(2)

            with a:
                resting_bp = st.number_input(
                    "Resting Blood Pressure (mm Hg)",
                    min_value=50, max_value=300, value=120
                )

                cholesterol = st.number_input(
                    "Cholesterol (mg/dL)",
                    min_value=50, max_value=800, value=200
                )

                max_hr = st.number_input(
                    "Maximum Heart Rate",
                    min_value=40, max_value=250, value=150
                )

            with b:
                fasting_bs = st.selectbox(
                    "Fasting Blood Sugar > 120 mg/dL",
                    [0, 1],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

                resting_ecg = st.selectbox(
                    "Resting ECG (Electrocardiogram) Result",
                    list(RESTING_ECG_LABELS.keys()),
                    format_func=lambda x: RESTING_ECG_LABELS[x]
                )

                oldpeak = st.number_input(
                    "Oldpeak",
                    min_value=-5.0, max_value=10.0,
                    value=0.0, step=0.1
                )

            st.markdown("---")
            st.markdown("#### 🟠 03 · Additional Attributes")

            a, b = st.columns(2)

            with a:
                chest_pain = st.selectbox(
                    "Chest Pain Type",
                    list(CHEST_PAIN_LABELS.keys()),
                    format_func=lambda x: CHEST_PAIN_LABELS[x]
                )

                exercise_angina = st.selectbox(
                    "Exercise-Induced Angina (chest pain during exercise)",
                    list(EXERCISE_ANGINA_LABELS.keys()),
                    format_func=lambda x: EXERCISE_ANGINA_LABELS[x]
                )

            with b:
                st_slope = st.selectbox(
                    "ST Slope (slope of the ST segment at peak exercise)",
                    list(ST_SLOPE_LABELS.keys()),
                    format_func=lambda x: ST_SLOPE_LABELS[x]
                )

            submitted = st.form_submit_button(
                "Generate Prediction",
                use_container_width=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    with right:

        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("### Model Information")

        st.markdown(
            '<span class="status-tag">EBM MODEL</span>',
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.write("**Algorithm**")
        st.write("Explainable Boosting Machine")

        st.write("**Task**")
        st.write("Binary classification")

        st.write("**Target variable**")
        st.write("HeartDisease")

        st.markdown("---")

        st.caption(
            "The prediction depends on the dataset, training "
            "process, feature encoding, and model limitations."
        )

        st.markdown('</div>', unsafe_allow_html=True)

        if "prediction_result" not in st.session_state:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("### Prediction Result")
            st.write("Complete the patient form and select Generate Prediction.")
            st.markdown('</div>', unsafe_allow_html=True)

    if submitted:

        patient = pd.DataFrame([{
            "Age": age,
            "Sex": sex,
            "ChestPainType": chest_pain,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "RestingECG": resting_ecg,
            "MaxHR": max_hr,
            "ExerciseAngina": exercise_angina,
            "Oldpeak": oldpeak,
            "ST_Slope": st_slope
        }])

        try:
            # Explicit encoding (see encode_frame): get_dummies on a single
            # row drops every category and encodes all answers as baseline.
            patient_encoded = encode_frame(patient, feature_names)

            prediction = int(model.predict(patient_encoded)[0])

            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(patient_encoded)[0]
                classes = list(model.classes_)
                if 1 in classes:
                    probability = float(probabilities[classes.index(1)])

            # Calculate a local SHAP explanation for this particular record.
            # Use real training data as the reference/background distribution.
            explanation_values = None
            explanation_error = None
            try:
                background_raw = data.drop(columns=["HeartDisease"], errors="ignore")
                background_encoded = encode_frame(
                    background_raw, feature_names
                )
                background = background_encoded.sample(
                    n=min(30, len(background_encoded)),
                    random_state=42
                )

                def positive_class_probability(rows):
                    rows_df = pd.DataFrame(rows, columns=feature_names)
                    probs = model.predict_proba(rows_df)
                    model_classes = list(model.classes_)
                    if 1 in model_classes:
                        return probs[:, model_classes.index(1)]
                    return probs[:, -1]

                explainer = shap.KernelExplainer(
                    positive_class_probability, background
                )
                shap_values = explainer.shap_values(
                    patient_encoded, nsamples=100
                )

                # SHAP versions differ in how binary-classification output is shaped.
                if isinstance(shap_values, list):
                    shap_values = shap_values[-1]
                shap_array = np.asarray(shap_values)
                if shap_array.ndim == 3:
                    shap_array = shap_array[0, :, -1]
                elif shap_array.ndim == 2:
                    shap_array = shap_array[0]
                explanation_values = pd.Series(
                    shap_array.reshape(-1), index=feature_names
                ).sort_values(key=lambda values: values.abs(), ascending=False)
            except Exception as shap_error:
                explanation_error = str(shap_error)

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "probability": probability,
                "shap_values": explanation_values,
                "shap_error": explanation_error,
                "patient_values": patient.iloc[0].to_dict()
            }

        except Exception as e:
            st.error(f"Prediction could not be generated: {e}")

    result = st.session_state.get("prediction_result")

    if result is not None:

        st.markdown(
            '<div class="section-heading">Prediction Output</div>',
            unsafe_allow_html=True
        )

        if result["prediction"] == 1:
            st.error(
                "The model classified the entered record as "
                "**Heart Disease Present**."
            )
        else:
            st.success(
                "The model classified the entered record as "
                "**Heart Disease Absent**."
            )

        if result["probability"] is not None:
            st.metric(
                "Model-estimated probability for class 1",
                f"{result['probability'] * 100:.1f}%"
            )
            st.progress(min(max(result["probability"], 0.0), 1.0))

        st.caption(
            "This probability is the model's output, not a "
            "clinically validated estimate of an individual's risk."
        )

        st.markdown("### Why did the model make this prediction?")
        st.write(
            "The chart below shows the features with the largest local SHAP "
            "contributions for this individual record. Positive values push "
            "the model output toward Heart Disease Present; negative values "
            "push it away. These are model explanations, not medical causes."
        )

        shap_grouped = None      # kept for the downloadable report
        shap_chart_png = None

        local_shap = result.get("shap_values")
        if local_shap is not None and len(local_shap) > 0:
            local_shap = group_shap_by_attribute(
                local_shap, result["patient_values"]
            )
            shap_grouped = local_shap
            top_shap = local_shap.head(10).sort_values()
            fig, ax = plt.subplots(figsize=(9, 5))
            bar_colors = ["#10B981" if value < 0 else "#EC4899"
                          for value in top_shap.values]
            ax.barh(top_shap.index, top_shap.values, color=bar_colors)
            ax.axvline(0, color="#6B7280", linewidth=1)
            ax.set_xlabel("SHAP contribution to model output")
            ax.set_ylabel("Feature")
            ax.set_title("Individual SHAP Explanation (top 10 features)")
            fig.tight_layout()
            png_buffer = io.BytesIO()
            fig.savefig(png_buffer, format="png", dpi=150,
                        bbox_inches="tight")
            shap_chart_png = png_buffer.getvalue()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            explanation_rows = []
            for feature, value in local_shap.head(10).items():
                explanation_rows.append({
                    "Feature": feature,
                    "SHAP contribution": round(float(value), 5),
                    "Direction": (
                        "Toward heart disease" if value > 0
                        else "Away from heart disease" if value < 0
                        else "No contribution"
                    )
                })
            st.dataframe(
                pd.DataFrame(explanation_rows),
                use_container_width=True,
                hide_index=True
            )
            st.caption(
                "Each patient attribute appears once, with the value you "
                "entered. For attributes with several categories (such as "
                "Chest Pain Type), the contributions of all categories are "
                "added together."
            )
        else:
            st.warning(
                "The prediction was generated, but the individual SHAP "
                "explanation could not be calculated."
            )
            if result.get("shap_error"):
                st.caption("SHAP detail: " + result["shap_error"])

        # -----------------------------------------------------
        # Plain-language explanation of the result
        # -----------------------------------------------------
        pv = result["patient_values"]
        prob = result["probability"]

        st.markdown(
            '<div class="section-heading">Result Explanation</div>'
            '<div class="section-description">'
            'A plain-language summary of this prediction.'
            '</div>',
            unsafe_allow_html=True
        )

        # 1. Entered values in full form
        st.markdown("#### 1. Patient details you entered")
        summary_df = pd.DataFrame([
            ("Age", f"{pv['Age']} years"),
            ("Sex", SEX_LABELS.get(pv["Sex"], pv["Sex"])),
            ("Chest Pain Type",
             CHEST_PAIN_LABELS.get(pv["ChestPainType"], pv["ChestPainType"])),
            ("Resting Blood Pressure", f"{pv['RestingBP']} mm Hg"),
            ("Cholesterol", f"{pv['Cholesterol']} mg/dL"),
            ("Fasting Blood Sugar > 120 mg/dL",
             "Yes" if pv["FastingBS"] == 1 else "No"),
            ("Resting ECG",
             RESTING_ECG_LABELS.get(pv["RestingECG"], pv["RestingECG"])),
            ("Maximum Heart Rate", f"{pv['MaxHR']} bpm"),
            ("Exercise-Induced Angina",
             EXERCISE_ANGINA_LABELS.get(
                 pv["ExerciseAngina"], pv["ExerciseAngina"])),
            ("Oldpeak (ST depression)", f"{pv['Oldpeak']}"),
            ("ST Slope", ST_SLOPE_LABELS.get(pv["ST_Slope"], pv["ST_Slope"])),
        ], columns=["Attribute", "Value entered"])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # 2. What the result means
        st.markdown("#### 2. What does this result mean?")
        if result["prediction"] == 1:
            meaning = (
                "Based on the patterns the model learned from the training "
                "data, the combination of values you entered looks similar "
                "to patients who were recorded as **having heart disease**."
            )
        else:
            meaning = (
                "Based on the patterns the model learned from the training "
                "data, the combination of values you entered looks more "
                "similar to patients who were recorded as **not having heart "
                "disease**."
            )
        st.write(meaning)

        if prob is not None:
            if prob >= 0.75:
                level = "high"
            elif prob >= 0.5:
                level = "moderate"
            elif prob >= 0.25:
                level = "low to moderate"
            else:
                level = "low"
            st.write(
                f"The model gives a **{prob * 100:.1f}%** probability of "
                f"heart disease for this record, which falls in the "
                f"**{level}** range. Probabilities close to 50% mean the "
                f"model is uncertain, so the result should be treated with "
                f"extra caution."
            )

        # 3. Key factors, in words
        local_shap = result.get("shap_values")
        if local_shap is not None and len(local_shap) > 0:
            local_shap = group_shap_by_attribute(local_shap, pv)
            st.markdown("#### 3. Main factors behind this prediction")
            toward = [
                (f, v) for f, v in local_shap.items() if v > 0
            ][:3]
            away = [
                (f, v) for f, v in local_shap.items() if v < 0
            ][:3]

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Factors pushing toward heart disease**")
                if toward:
                    for f, v in toward:
                        st.markdown(f"- {f} (+{v:.3f})")
                else:
                    st.write("None of the features pushed in this direction.")
            with col_b:
                st.markdown("**Factors pushing away from heart disease**")
                if away:
                    for f, v in away:
                        st.markdown(f"- {f} ({v:.3f})")
                else:
                    st.write("None of the features pushed in this direction.")

            st.caption(
                "Larger numbers mean a stronger influence on the model's "
                "output for this record. These show how the model behaved, "
                "not what caused any condition."
            )

        # 4. Glossary of terms
        st.markdown("#### 4. What do these medical terms mean?")
        with st.expander("Open glossary of attributes"):
            st.markdown(
                "- **Chest Pain Type:** Typical Angina is classic "
                "exertion-related chest pain; Atypical Angina has some but "
                "not all typical features; Non-Anginal Pain is chest pain "
                "unlikely to be heart-related; Asymptomatic means no chest "
                "pain symptoms.\n"
                "- **Resting Blood Pressure:** Blood pressure measured at "
                "rest, in mm Hg.\n"
                "- **Cholesterol:** Serum cholesterol level, in mg/dL.\n"
                "- **Fasting Blood Sugar > 120 mg/dL:** Whether blood sugar "
                "after fasting was above 120 mg/dL.\n"
                "- **Resting ECG:** Heart's electrical activity at rest. "
                "ST-T wave abnormality and Left Ventricular Hypertrophy "
                "are abnormal readings.\n"
                "- **Maximum Heart Rate:** Highest heart rate reached "
                "during exercise testing.\n"
                "- **Exercise-Induced Angina:** Whether exercise triggered "
                "chest pain.\n"
                "- **Oldpeak:** How much the ST segment on the ECG drops "
                "during exercise compared with rest.\n"
                "- **ST Slope:** Direction of the ST segment at peak "
                "exercise (upsloping, flat, or downsloping)."
            )

        # -----------------------------------------------------
        # Downloadable report (prediction result + SHAP explanation)
        # -----------------------------------------------------
        st.markdown(
            '<div class="section-heading">Download Report</div>'
            '<div class="section-description">'
            'Save this prediction and its SHAP explanation. Open the file '
            'in a browser and use Print → Save as PDF for a PDF copy.'
            '</div>',
            unsafe_allow_html=True
        )
        report_html = build_report_html(result, shap_grouped, shap_chart_png)
        st.download_button(
            "⬇ Download patient report",
            data=report_html.encode("utf-8"),
            file_name=(
                "cardiocare_report_"
                + datetime.datetime.now().strftime("%Y%m%d_%H%M")
                + ".html"
            ),
            mime="text/html",
            use_container_width=True
        )

        st.info(
            "This explanation describes how the research model behaved. "
            "It is not medical advice or a diagnosis. Please consult a "
            "qualified doctor for any health concerns."
        )


# =========================================================
# 7. MODEL ANALYTICS
# =========================================================

elif page == "Model Analytics":

    page_header(
        "MODEL PERFORMANCE",
        "Model Analytics",
        "Compare the recorded evaluation results of the machine "
        "learning models in your project."
    )

    if results is None:

        st.error(
            "Model evaluation results were not found. "
            "Check the results folder."
        )

    else:

        if "Accuracy" in results.columns:

            best_row = results.loc[results["Accuracy"].idxmax()]

            st.markdown('<div class="panel">', unsafe_allow_html=True)

            st.markdown(
                f"### 🏆 Highest Reported Accuracy: {best_row['Model']}"
            )

            st.markdown(
                f"<div style='font-size:44px;font-weight:800;"
                f"font-family:Manrope,sans-serif;"
                f"background:linear-gradient(90deg,#7C3AED,#EC4899,#F59E0B);"
                f"-webkit-background-clip:text;"
                f"-webkit-text-fill-color:transparent;'>"
                f"{best_row['Accuracy'] * 100:.2f}%</div>",
                unsafe_allow_html=True
            )

            st.caption(
                "Based on the values currently recorded in the "
                "model evaluation file."
            )

            st.markdown('</div>', unsafe_allow_html=True)

        metric_options = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC"
        ]

        available_metrics = [
            m for m in metric_options if m in results.columns
        ]

        if available_metrics:

            selected_metric = st.selectbox(
                "Select metric to compare",
                available_metrics
            )

            chart_data = results[["Model", selected_metric]].copy()
            chart_data[selected_metric] *= 100

            st.markdown('<div class="panel">', unsafe_allow_html=True)

            st.markdown("### Performance Comparison")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")

            colors = [
                PALETTE[i % len(PALETTE)]
                for i in range(len(chart_data))
            ]

            bars = ax.bar(
                chart_data["Model"].astype(str),
                chart_data[selected_metric],
                color=colors, width=0.6
            )

            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{bar.get_height():.1f}",
                    ha="center", va="bottom",
                    fontsize=9, fontweight="bold", color="#1E1B4B"
                )

            ax.set_ylabel(f"{selected_metric} (%)", color="#6B7280")
            ax.set_ylim(0, max(100, chart_data[selected_metric].max() * 1.1))
            ax.tick_params(axis="x", rotation=20, labelsize=9)
            ax.tick_params(axis="y", labelsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#E9D5FF")
            ax.spines["bottom"].set_color("#E9D5FF")
            ax.grid(axis="y", alpha=0.2)
            fig.tight_layout()

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("### Detailed Evaluation Results")

        display_results = results.copy()

        for col in available_metrics:
            display_results[col] = (
                display_results[col] * 100
            ).round(2)

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "A fair comparison requires all models to use comparable "
            "data splits and evaluation procedures. These metrics "
            "alone do not establish clinical usefulness."
        )


# =========================================================
# 8. EXPLAINABLE AI
# =========================================================

elif page == "Explainable AI":

    page_header(
        "MODEL INTERPRETABILITY",
        "Explainable AI",
        "Explore the saved visualizations used to investigate "
        "how features relate to the model's predictions."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.markdown("### Why explainability matters")

    st.write(
        "Explainable AI methods can help researchers understand "
        "how a model uses input features. A feature's importance "
        "does not establish causation, and explanations do not "
        "guarantee that a prediction is medically correct."
    )

    st.markdown('</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs([
        "📊 Feature Importance",
        "🌈 SHAP Summary"
    ])

    with tab1:

        if os.path.exists(IMPORTANCE_PATH):

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("### Feature Importance")
            st.image(IMPORTANCE_PATH, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        else:

            st.info(
                "Feature importance image not found: "
                + IMPORTANCE_PATH
            )

    with tab2:

        if os.path.exists(SUMMARY_PATH):

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown("### SHAP Summary Plot")
            st.image(SUMMARY_PATH, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        else:

            st.info(
                "SHAP summary image not found: "
                + SUMMARY_PATH
            )


# =========================================================
# 9. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    page_header(
        "PROJECT INFORMATION",
        "About CardioCare AI",
        "An academic machine learning project focused on "
        "heart disease classification and model interpretability."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write(
        "This project investigates machine learning techniques "
        "for classifying heart disease records using patient "
        "attributes in a structured dataset."
    )

    st.markdown("### Project Objectives")

    objectives = [
        "Inspect and prepare the heart disease dataset.",
        "Train and evaluate machine learning classification models.",
        "Compare reported performance metrics.",
        "Explore feature importance and model explainability.",
        "Build an interactive dashboard to present results."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("### Technologies Used")

    st.write(
        "Python, Pandas, NumPy, Streamlit, Matplotlib, "
        "Explainable Boosting Machine, and SHAP."
    )

    st.markdown("### Research Limitations")

    st.write(
        "Dataset quality, class distribution, training design, "
        "evaluation methods, and population differences can affect "
        "model performance. This prototype has not been established "
        "as clinically validated."
    )

    st.markdown('</div>', unsafe_allow_html=True)


# =========================================================
# 10. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b>CARDIOCARE AI</b> · HEART HEALTH ANALYTICS<br>
    MSc Data Analytics Research Project<br>
    Academic Prototype · Not for Clinical Diagnosis
</div>
""", unsafe_allow_html=True)