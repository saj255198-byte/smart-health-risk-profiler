"""Smart Health Risk Profiler — Standalone Guided Web Application.

One Medical inspired editorial healthcare UI with concise copy,
overlap-free Plotly charts, and guided assessment flow.
"""

import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from feature_config import (
    AGE_OPTIONS,
    EDUCATION_OPTIONS,
    FEATURE_COLUMNS,
    FEATURE_LABELS_ZH,
    GENHLTH_OPTIONS,
    HW3_CLUSTER_FEATURES,
    INCOME_OPTIONS,
    classify_taiwan_bmi,
    classify_who_bmi,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
SCREENING_THRESHOLD = 0.40
PLOTLY_CONFIG = {"displayModeBar": False}

SHORT_LABELS_ZH = {
    "HighBP": "高血壓",
    "HighChol": "高膽固醇",
    "CholCheck": "膽固醇檢查",
    "BMI": "BMI",
    "Smoker": "吸菸習慣",
    "Stroke": "中風病史",
    "HeartDiseaseorAttack": "冠心病／心梗",
    "PhysActivity": "規律運動",
    "Fruits": "每日水果",
    "Veggies": "每日蔬菜",
    "HvyAlcoholConsump": "重度飲酒",
    "AnyHealthcare": "醫療保險",
    "NoDocbcCost": "曾因費未就醫",
    "GenHlth": "自評健康",
    "MentHlth": "心理壓力天數",
    "PhysHlth": "身體不適天數",
    "DiffWalk": "行動困難",
    "Sex": "生理性別",
    "Age": "年齡",
    "Education": "教育程度",
    "Income": "家庭年收入",
}

PALETTE = {
    "teal": "#005450",
    "teal_dark": "#003B38",
    "sage": "#5E8C7F",
    "coral": "#C85A3F",
    "ochre": "#C98A2E",
    "ink": "#1C2B29",
    "muted": "#556663",
}

DEFAULT_FORM_DATA = {
    "Sex": 0,
    "Age": 6,
    "HeightCm": 168.0,
    "WeightKg": 68.0,
    "HighBP": 0,
    "HighChol": 0,
    "CholCheck": 1,
    "Stroke": 0,
    "HeartDiseaseorAttack": 0,
    "PhysActivity": 1,
    "Fruits": 1,
    "Veggies": 1,
    "Smoker": 0,
    "HvyAlcoholConsump": 0,
    "GenHlth": 2,
    "PhysHlth": 2,
    "MentHlth": 2,
    "DiffWalk": 0,
    "AnyHealthcare": 1,
    "NoDocbcCost": 0,
    "Education": 6,
    "Income": 6,
}

st.set_page_config(
    page_title="Smart Health Risk Profiler | 智慧代謝健康初篩助手",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700&family=Noto+Serif+TC:wght@600;700&display=swap');

    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    header[data-testid="stHeader"],
    #MainMenu,
    footer {
        display: none !important;
    }

    html, body, [class*="css"] {
        font-family: 'Noto Sans TC', -apple-system, BlinkMacSystemFont, 'PingFang TC', sans-serif;
        color: #1C2B29;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3.5rem;
        max-width: 1080px;
    }

    h1, h2, h3 {
        font-family: 'Noto Serif TC', Georgia, 'Songti TC', serif !important;
        color: #003B38 !important;
        letter-spacing: -0.01em;
    }

    .brand-name {
        font-family: 'Noto Serif TC', Georgia, serif;
        font-size: 1.22rem;
        font-weight: 700;
        color: #005450;
    }
    .brand-tag {
        font-size: 0.82rem;
        color: #556663;
        margin-left: 0.55rem;
    }

    .hero-card {
        background: linear-gradient(135deg, #004744 0%, #0A6862 100%);
        color: #FFFFFF !important;
        padding: 2.2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 1.2rem;
    }
    .hero-eyebrow {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: #BDE3D8 !important;
        font-weight: 600;
        margin-bottom: 0.55rem;
    }
    .hero-card h1, .hero-title {
        font-family: 'Noto Serif TC', Georgia, serif !important;
        font-size: 2.05rem !important;
        font-weight: 700 !important;
        line-height: 1.3 !important;
        color: #FFFFFF !important;
        margin: 0 0 0.65rem 0 !important;
    }
    .hero-sub {
        font-size: 1rem;
        line-height: 1.65;
        color: #EAF5F2 !important;
        margin: 0;
    }

    .clinical-notice {
        background-color: #FCF6E8;
        border: 1px solid #EBDAB4;
        border-left: 4px solid #C98A2E;
        border-radius: 12px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 1.5rem;
        color: #4A3410;
        font-size: 0.88rem;
        line-height: 1.6;
    }

    .stepper {
        display: flex;
        justify-content: space-between;
        gap: 0.55rem;
        margin: 0.4rem 0 1.4rem 0;
    }
    .step-pill {
        flex: 1;
        text-align: center;
        padding: 0.55rem 0.4rem;
        border-radius: 10px;
        font-size: 0.85rem;
        font-weight: 600;
        background: #F1ECE3;
        color: #6B7C78;
        border: 1px solid #E6E0D6;
    }
    .step-pill.active {
        background: #005450;
        color: #FFFFFF;
        border-color: #005450;
    }
    .step-pill.done {
        background: #EBF3F0;
        color: #005450;
        border-color: #B9D8CE;
    }

    .om-card {
        background-color: #FFFFFF;
        border: 1px solid #E6E0D6;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1rem;
        min-height: 108px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .om-card-title {
        font-family: 'Noto Serif TC', Georgia, serif;
        font-size: 1.2rem;
        font-weight: 700;
        color: #003B38;
        margin: 0 0 0.25rem 0;
    }
    .om-card-caption {
        font-size: 0.86rem;
        color: #556663;
        margin: 0;
    }

    .intro-card {
        background-color: #FFFFFF;
        border: 1px solid #E6E0D6;
        border-radius: 16px;
        padding: 1.3rem 1.4rem;
        height: 100%;
    }
    .intro-badge {
        display: inline-block;
        background-color: #EBF3F0;
        color: #005450;
        font-weight: 700;
        font-size: 0.76rem;
        padding: 0.22rem 0.68rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .intro-heading {
        font-family: 'Noto Serif TC', Georgia, serif;
        font-size: 1.08rem;
        font-weight: 700;
        color: #1C2B29;
        margin-bottom: 0.35rem;
    }
    .intro-body {
        font-size: 0.9rem;
        color: #556663;
        line-height: 1.6;
    }

    .bmi-summary {
        background: #F6FBF9;
        border: 1px solid #C8E2D9;
        border-radius: 14px;
        padding: 1.05rem 1.25rem;
        margin-top: 0.5rem;
    }
    .bmi-val {
        font-family: 'Noto Serif TC', Georgia, serif;
        font-size: 1.9rem;
        font-weight: 700;
        color: #005450;
    }

    .status-pill {
        display: inline-block;
        padding: 0.28rem 0.82rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .status-high { background: #FDF1EE; color: #9E3A23; border: 1px solid #F2C9BE; }
    .status-mid  { background: #FCF6E8; color: #8A5A12; border: 1px solid #EBDAB4; }
    .status-low  { background: #EBF3F0; color: #005450; border: 1px solid #C5DFD6; }

    .result-callout {
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin: 0.5rem 0 0.85rem 0;
        font-size: 0.92rem;
        line-height: 1.65;
    }
    .callout-high { background: #FDF1EE; border-left: 4px solid #C85A3F; color: #4A1C12; }
    .callout-mid  { background: #FCF6E8; border-left: 4px solid #C98A2E; color: #4A3410; }
    .callout-low  { background: #EBF3F0; border-left: 4px solid #005450; color: #0F3430; }

    .chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.45rem;
    }
    .risk-chip {
        background: #F7F2EA;
        border: 1px solid #E4D9C8;
        color: #4A3410;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.83rem;
        font-weight: 500;
    }

    .advice-item {
        background: #FAF8F5;
        border: 1px solid #ECE6DC;
        border-radius: 10px;
        padding: 0.72rem 0.95rem;
        margin-bottom: 0.5rem;
        font-size: 0.91rem;
        line-height: 1.6;
        color: #1C2B29;
    }

    .ai-coach-card {
        background: linear-gradient(180deg, #F4FAF7 0%, #FFFFFF 100%);
        border: 1px solid #C3DFD5;
        border-radius: 16px;
        padding: 1.3rem 1.55rem;
        margin-top: 0.6rem;
        margin-bottom: 1rem;
    }
    .ai-badge {
        display: inline-block;
        background: #005450;
        color: #FFFFFF;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }

    .stButton > button[kind="primary"] {
        background-color: #005450;
        color: #FFFFFF;
        border: none;
        border-radius: 999px;
        padding: 0.58rem 1.4rem;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #003B38;
        color: #FFFFFF;
    }
    .stButton > button[kind="secondary"] {
        border-radius: 999px;
        border: 1px solid #D5CEC2;
        background-color: #FFFFFF;
        color: #1C2B29;
        padding: 0.55rem 1.3rem;
        font-weight: 500;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #005450;
        color: #005450;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state():
    if "page" not in st.session_state:
        st.session_state["page"] = "assessment"
    if "step" not in st.session_state:
        st.session_state["step"] = 0
    if "form" not in st.session_state:
        st.session_state["form"] = dict(DEFAULT_FORM_DATA)


@st.cache_resource
def load_artifacts():
    required_files = [
        "hw1_rf_model.joblib",
        "hw3_scaler.joblib",
        "hw3_kmeans.joblib",
        "cluster_profiles.joblib",
        "insights_bundle.joblib",
    ]
    missing = [f for f in required_files if not os.path.exists(os.path.join(MODELS_DIR, f))]

    def _load_all():
        return {
            "rf_model": joblib.load(os.path.join(MODELS_DIR, "hw1_rf_model.joblib")),
            "hw3_scaler": joblib.load(os.path.join(MODELS_DIR, "hw3_scaler.joblib")),
            "hw3_kmeans": joblib.load(os.path.join(MODELS_DIR, "hw3_kmeans.joblib")),
            "cluster_profiles": joblib.load(os.path.join(MODELS_DIR, "cluster_profiles.joblib")),
            "insights": joblib.load(os.path.join(MODELS_DIR, "insights_bundle.joblib")),
        }

    if not missing:
        try:
            return _load_all(), []
        except (TypeError, ValueError, AttributeError, ModuleNotFoundError):
            # Cross-version sklearn/numpy pickle mismatch (e.g., local Python 3.14 vs Cloud Python 3.12)
            pass

    # Auto-rebuild models using the current environment's exact library versions
    import train_pipeline

    train_pipeline.main()
    return _load_all(), []


def _style_plotly(fig: go.Figure, height: int = 360, top: int = 56, bottom: int = 44) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Noto Sans TC, PingFang TC, sans-serif", color=PALETTE["ink"], size=12),
        title_font=dict(family="Noto Serif TC, Georgia, serif", color=PALETTE["teal_dark"], size=15),
        margin=dict(l=16, r=20, t=top, b=bottom),
    )
    fig.update_xaxes(gridcolor="#EFEAE2", zerolinecolor="#D8D0C5", automargin=True)
    fig.update_yaxes(gridcolor="#EFEAE2", zerolinecolor="#D8D0C5", automargin=True)
    return fig


def render_top_nav():
    c_brand, c_nav1, c_nav2 = st.columns([2.6, 1.0, 1.15], vertical_alignment="center")
    with c_brand:
        st.markdown(
            """
            <div style="padding: 0.2rem 0;">
                <span class="brand-name">🩺 Smart Health Risk Profiler</span>
                <span class="brand-tag">智慧代謝健康初篩助手</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_nav1:
        is_assess = st.session_state["page"] == "assessment"
        if st.button(
            "健康風險評估",
            type="primary" if is_assess else "secondary",
            width="stretch",
            key="nav_assess",
        ):
            st.session_state["page"] = "assessment"
            st.rerun()
    with c_nav2:
        is_prin = st.session_state["page"] == "principles"
        if st.button(
            "系統原理與洞察",
            type="primary" if is_prin else "secondary",
            width="stretch",
            key="nav_principles",
        ):
            st.session_state["page"] = "principles"
            st.rerun()

    st.markdown("<hr style='margin:0.45rem 0 1.2rem 0; border:none; border-top:1px solid #E6E0D6;'>", unsafe_allow_html=True)


def render_disclaimer():
    st.markdown(
        """
        <div class="clinical-notice">
            <strong>使用須知</strong>｜本系統以美國 CDC 25 萬筆公開資料建置，<strong>僅供風險趨勢參考，非臨床診斷</strong>。
            台灣國健署標準為 <strong>BMI ≥ 24 過重、≥ 27 肥胖</strong>，實際健康評估請以醫師與抽血檢驗為準。
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stepper(current_step: int):
    labels = [
        (1, "1. 基本資料"),
        (2, "2. 三高與習慣"),
        (3, "3. 身心與背景"),
        (4, "4. 評估報告"),
    ]
    pills = []
    for num, text in labels:
        cls = "active" if num == current_step else ("done" if num < current_step else "")
        pills.append(f"<div class='step-pill {cls}'>{text}</div>")
    st.markdown(f"<div class='stepper'>{''.join(pills)}</div>", unsafe_allow_html=True)


def render_step_0_intro():
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">SMART HEALTH RISK PROFILER</div>
            <h1 class="hero-title">讓健康風險變得清晰、溫和且可行動</h1>
            <p class="hero-sub">
                花 1 分鐘回答日常健康問題，快速掌握您的代謝與糖尿病初篩趨勢，並取得專屬白話改善建議。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_disclaimer()

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(
            """
            <div class="intro-card">
                <span class="intro-badge">STEP 01</span>
                <div class="intro-heading">免抽血，輕鬆填答</div>
                <div class="intro-body">輸入身高體重與日常習慣，自動對照台灣國健署 BMI 標準。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="intro-card">
                <span class="intro-badge">STEP 02</span>
                <div class="intro-heading">一眼看懂風險與族群</div>
                <div class="intro-body">以白話呈現初篩風險等級與您的生活型態族群位置。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="intro-card">
                <span class="intro-badge">STEP 03</span>
                <div class="intro-heading">個人化衛教建議</div>
                <div class="intro-body">依據您的體位與生活習慣，提供貼近台灣日常的飲食與運動建議。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.3rem'></div>", unsafe_allow_html=True)
    _, c_btn, _ = st.columns([1.2, 1.4, 1.2])
    with c_btn:
        if st.button("開始填寫個人資料 →", type="primary", width="stretch", key="btn_start"):
            st.session_state["step"] = 1
            st.rerun()


def render_step_1_basics(bmi_stats: dict):
    render_stepper(1)
    form = st.session_state["form"]

    st.markdown(
        """
        <div class="om-card">
            <div class="om-card-title">步驟 1：基本資料與 BMI</div>
            <div class="om-card-caption">輸入性別、年齡與身高體重，系統會即時換算 BMI。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        sex_label = st.radio("生理性別", ["女性", "男性"], index=1 if form["Sex"] == 1 else 0, horizontal=True)
        form["Sex"] = 1 if sex_label == "男性" else 0

        age_keys = list(AGE_OPTIONS.keys())
        form["Age"] = st.selectbox(
            "年齡區間", options=age_keys, index=age_keys.index(form["Age"]), format_func=lambda k: AGE_OPTIONS[k]
        )

        c_h, c_w = st.columns(2)
        form["HeightCm"] = c_h.number_input("身高 (cm)", 120.0, 220.0, float(form["HeightCm"]), step=0.5)
        form["WeightKg"] = c_w.number_input("體重 (kg)", 30.0, 200.0, float(form["WeightKg"]), step=0.5)

    with col_right:
        bmi = round(form["WeightKg"] / ((form["HeightCm"] / 100.0) ** 2), 1)
        tw_label, tw_level = classify_taiwan_bmi(bmi)
        who_label = classify_who_bmi(bmi)
        sorted_sample = bmi_stats["sorted_sample"]
        percentile = float(np.searchsorted(sorted_sample, bmi, side="right") / len(sorted_sample) * 100.0)
        color_map = {"success": "#005450", "info": "#2B6CB0", "warning": "#B7791F", "error": "#C85A3F"}

        st.markdown(
            f"""
            <div class="bmi-summary">
                <div style="font-size:0.84rem; color:#556663;">即時計算結果</div>
                <div class="bmi-val">BMI {bmi:.1f}</div>
                <div style="font-size:0.95rem; font-weight:700; color:{color_map[tw_level]}; margin-top:0.3rem;">
                    🇹🇼 國健署：{tw_label}
                </div>
                <div style="font-size:0.84rem; color:#556663; margin-top:0.35rem; line-height:1.6;">
                    WHO：{who_label}<br>
                    高於調查資料約 <strong>{percentile:.0f}%</strong> 受訪者（平均 {bmi_stats['mean']:.1f}）
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    c_prev, _, c_next = st.columns([1, 2, 1.3])
    with c_prev:
        if st.button("← 返回首頁", type="secondary", width="stretch"):
            st.session_state["step"] = 0
            st.rerun()
    with c_next:
        if st.button("下一步：三高與習慣 →", type="primary", width="stretch"):
            st.session_state["step"] = 2
            st.rerun()


def render_step_2_habits():
    render_stepper(2)
    form = st.session_state["form"]

    st.markdown(
        """
        <div class="om-card">
            <div class="om-card-title">步驟 2：三高病史與生活習慣</div>
            <div class="om-card-caption">勾選符合您目前情況的項目。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### 三高與心血管病史")
        form["HighBP"] = 1 if st.checkbox("有高血壓", value=bool(form["HighBP"])) else 0
        form["HighChol"] = 1 if st.checkbox("有高膽固醇／高血脂", value=bool(form["HighChol"])) else 0
        form["CholCheck"] = 1 if st.checkbox("近 5 年曾檢查膽固醇", value=bool(form["CholCheck"])) else 0
        form["Stroke"] = 1 if st.checkbox("曾有中風病史", value=bool(form["Stroke"])) else 0
        form["HeartDiseaseorAttack"] = (
            1 if st.checkbox("曾有冠心病或心肌梗塞", value=bool(form["HeartDiseaseorAttack"])) else 0
        )

    with c2:
        st.markdown("#### 運動與飲食習慣")
        form["PhysActivity"] = 1 if st.checkbox("近 30 天有規律運動", value=bool(form["PhysActivity"])) else 0
        form["Fruits"] = 1 if st.checkbox("每天至少 1 份水果", value=bool(form["Fruits"])) else 0
        form["Veggies"] = 1 if st.checkbox("每天至少 1 份蔬菜", value=bool(form["Veggies"])) else 0
        form["Smoker"] = 1 if st.checkbox("一生累計抽菸 >100 支（約 5 包）", value=bool(form["Smoker"])) else 0
        form["HvyAlcoholConsump"] = 1 if st.checkbox("重度飲酒（男>14杯／女>7杯/週）", value=bool(form["HvyAlcoholConsump"])) else 0

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    c_prev, _, c_next = st.columns([1, 2, 1.3])
    with c_prev:
        if st.button("← 上一步", type="secondary", width="stretch"):
            st.session_state["step"] = 1
            st.rerun()
    with c_next:
        if st.button("下一步：身心與背景 →", type="primary", width="stretch"):
            st.session_state["step"] = 3
            st.rerun()


def render_step_3_wellbeing():
    render_stepper(3)
    form = st.session_state["form"]

    st.markdown(
        """
        <div class="om-card">
            <div class="om-card-title">步驟 3：身心感受與背景</div>
            <div class="om-card-caption">最後一步，填完立即產出您的專屬報告。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### 近期身心狀態")
        form["GenHlth"] = st.select_slider(
            "自評整體健康（1 極佳 ～ 5 較差）",
            options=[1, 2, 3, 4, 5],
            value=int(form["GenHlth"]),
            format_func=lambda k: GENHLTH_OPTIONS[k],
        )
        form["PhysHlth"] = st.slider("近 30 天「身體不適」天數", 0, 30, int(form["PhysHlth"]))
        form["MentHlth"] = st.slider("近 30 天「心理壓力／情緒低落」天數", 0, 30, int(form["MentHlth"]))
        form["DiffWalk"] = 1 if st.checkbox("走路或爬樓梯有嚴重困難", value=bool(form["DiffWalk"])) else 0

    with c2:
        st.markdown("#### 醫療保障與基本背景")
        form["AnyHealthcare"] = 1 if st.checkbox("擁有健康保險（如全民健保）", value=bool(form["AnyHealthcare"])) else 0
        form["NoDocbcCost"] = 1 if st.checkbox("過去一年曾因費用無法就醫", value=bool(form["NoDocbcCost"])) else 0
        edu_keys = list(EDUCATION_OPTIONS.keys())
        form["Education"] = st.selectbox(
            "最高教育程度", options=edu_keys, index=edu_keys.index(form["Education"]), format_func=lambda k: EDUCATION_OPTIONS[k]
        )
        inc_keys = list(INCOME_OPTIONS.keys())
        form["Income"] = st.selectbox(
            "家庭年收入（依台美所得分位數對標）",
            options=inc_keys,
            index=inc_keys.index(form["Income"]),
            format_func=lambda k: INCOME_OPTIONS[k],
            help="依台灣主計總處與美國家庭所得分布（購買力平價分位數）對標換算，而非單純匯率直乘。",
        )
        st.caption("註：因台美物價與薪資水準不同，級距採「所得分位數對標」而非匯率直乘。")

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
    c_prev, _, c_next = st.columns([1, 1.8, 1.5])
    with c_prev:
        if st.button("← 上一步", type="secondary", width="stretch"):
            st.session_state["step"] = 2
            st.rerun()
    with c_next:
        if st.button("✨ 產生專屬評估報告", type="primary", width="stretch"):
            st.session_state["step"] = 4
            st.rerun()


def render_risk_gauge(prob: float) -> go.Figure:
    bar_color = (
        PALETTE["coral"]
        if prob >= SCREENING_THRESHOLD
        else (PALETTE["ochre"] if prob >= 0.25 else PALETTE["teal"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": PALETTE["ink"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["muted"]},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "#F7F4EF",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "#EBF3F0"},
                    {"range": [25, 40], "color": "#FCF6E8"},
                    {"range": [40, 100], "color": "#FDF1EE"},
                ],
                "threshold": {
                    "line": {"color": "#8C2D19", "width": 3.5},
                    "thickness": 0.82,
                    "value": SCREENING_THRESHOLD * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Noto Sans TC, sans-serif"),
        margin=dict(l=20, r=20, t=18, b=8),
    )
    return fig


def render_step_4_results(artifacts: dict):
    render_stepper(4)
    render_disclaimer()

    form = st.session_state["form"]
    bmi = round(form["WeightKg"] / ((form["HeightCm"] / 100.0) ** 2), 1)
    user_features = {k: form[k] for k in FEATURE_COLUMNS if k != "BMI"}
    user_features["BMI"] = bmi

    rf_model = artifacts["rf_model"]
    hw3_scaler = artifacts["hw3_scaler"]
    hw3_kmeans = artifacts["hw3_kmeans"]
    cluster_profiles = artifacts["cluster_profiles"]

    X_hw1 = pd.DataFrame([user_features])[FEATURE_COLUMNS]
    risk_prob = float(rf_model.predict_proba(X_hw1)[0, 1])

    X_hw3 = pd.DataFrame([user_features])[HW3_CLUSTER_FEATURES]
    X_hw3_scaled = hw3_scaler.transform(X_hw3)
    cluster_id = int(hw3_kmeans.predict(X_hw3_scaled)[0])

    persona = cluster_profiles["personas"][cluster_id]
    profile_raw = cluster_profiles["profile_raw"]
    overall_means = cluster_profiles["overall_means"]
    cluster_prevalence = float(profile_raw.loc[cluster_id, "真實糖尿病比例(%)"])
    cluster_share = float(profile_raw.loc[cluster_id, "佔比(%)"])
    overall_prevalence = float(overall_means["真實糖尿病比例(%)"])

    risk_flags = []
    if user_features["HighBP"] == 1:
        risk_flags.append("高血壓")
    if user_features["HighChol"] == 1:
        risk_flags.append("高膽固醇")
    if bmi >= 24.0:
        tw_cat, _ = classify_taiwan_bmi(bmi)
        risk_flags.append(f"BMI {bmi:.1f}（{tw_cat}）")
    if user_features["GenHlth"] >= 4:
        risk_flags.append(f"自評健康較弱")
    if user_features["DiffWalk"] == 1:
        risk_flags.append("行動困難")
    if user_features["PhysActivity"] == 0:
        risk_flags.append("缺乏規律運動")
    if user_features["Age"] >= 9:
        risk_flags.append(f"{AGE_OPTIONS[user_features['Age']]}")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown(
            """
            <div class="om-card">
                <div class="om-card-title">糖尿病／前期初篩風險</div>
                <div class="om-card-caption">紅線為 40% 高敏感度提醒線</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(render_risk_gauge(risk_prob), width="stretch", config=PLOTLY_CONFIG)

        if risk_prob >= SCREENING_THRESHOLD:
            st.markdown(
                f"""
                <span class="status-pill status-high">建議進一步檢查 · ≥ 40%</span>
                <div class="result-callout callout-high">
                    <strong>風險偏高（{risk_prob*100:.1f}%）</strong>：不代表已確診，但建議抽血檢查「空腹血糖」與「糖化血色素（HbA1c）」確認。
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif risk_prob >= 0.25:
            st.markdown(
                f"""
                <span class="status-pill status-mid">中度留意 · 25%–40%</span>
                <div class="result-callout callout-mid">
                    <strong>需要留意（{risk_prob*100:.1f}%）</strong>：尚未達警示線，現在減糖與規律運動最容易把風險拉回安全區。
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <span class="status-pill status-low">低風險 · &lt; 25%</span>
                <div class="result-callout callout-low">
                    <strong>風險偏低（{risk_prob*100:.1f}%）</strong>：目前代謝狀態穩定，請繼續保持運動與均衡飲食。
                </div>
                """,
                unsafe_allow_html=True,
            )

        if risk_flags:
            chips_html = "".join(f"<span class='risk-chip'>{flag}</span>" for flag in risk_flags)
            st.markdown(
                f"<div style='font-size:0.86rem; color:#556663; font-weight:600;'>需留意的指標：</div>"
                f"<div class='chip-wrap'>{chips_html}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown("<div style='font-size:0.88rem; color:#005450; font-weight:600;'>✨ 目前無明顯高風險警訊！</div>", unsafe_allow_html=True)

    with col2:
        diff_pct = cluster_prevalence - overall_prevalence
        diff_word = f"高於全體 {abs(diff_pct):.1f}%" if diff_pct >= 0 else f"低於全體 {abs(diff_pct):.1f}%"
        st.markdown(
            f"""
            <div class="om-card">
                <div class="om-card-title">您的生活族群：{persona['name']}</div>
                <div class="om-card-caption">{persona['badge']} · 佔全體 {cluster_share:.1f}% · 糖尿病比例 {cluster_prevalence:.1f}%（{diff_word}）</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        compare_keys = ["BMI", "GenHlth", "PhysHlth", "MentHlth", "Age", "HighBP", "HighChol", "PhysActivity"]
        compare_labels = [SHORT_LABELS_ZH[k] for k in compare_keys]
        user_z = X_hw3_scaled[0]
        feat_to_idx = {f: i for i, f in enumerate(HW3_CLUSTER_FEATURES)}
        user_z_vals = [float(user_z[feat_to_idx[k]]) for k in compare_keys]
        cluster_z_vals = [float(cluster_profiles["cluster_z_means"].loc[cluster_id, k]) for k in compare_keys]

        fig_cmp = go.Figure()
        fig_cmp.add_trace(go.Bar(name="您的指標", x=compare_labels, y=user_z_vals, marker_color=PALETTE["teal"]))
        fig_cmp.add_trace(go.Bar(name="同族群平均", x=compare_labels, y=cluster_z_vals, marker_color=PALETTE["coral"]))
        fig_cmp.add_hline(y=0, line_dash="dash", line_color=PALETTE["muted"])
        fig_cmp.update_layout(
            barmode="group",
            title="個人指標 vs. 同族群平均（0 為 25 萬人平均）",
            yaxis_title="相對差距",
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        )
        st.plotly_chart(_style_plotly(fig_cmp, height=320, top=74, bottom=36), width="stretch", config=PLOTLY_CONFIG)

    # --- Personalized Health Education Advice ---
    st.markdown(
        """
        <div class="ai-coach-card">
            <span class="ai-badge">個人化衛教建議</span>
            <div class="om-card-title" style="margin-bottom:0.2rem;">您的日常健康行動指南</div>
            <div class="om-card-caption">依據您的體位、風險因子與所屬生活族群整理。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_personalized_advice(persona, user_features, risk_prob)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    b1, _, b2 = st.columns([1.2, 1.4, 1.5])
    with b1:
        if st.button("↺ 重新填寫", type="secondary", width="stretch"):
            st.session_state["step"] = 1
            st.rerun()
    with b2:
        if st.button("🔬 查看系統分析原理 →", type="primary", width="stretch"):
            st.session_state["page"] = "principles"
            st.rerun()


def _render_personalized_advice(persona: dict, user_features: dict, risk_prob: float):
    custom_tips = list(persona["advice"])
    if risk_prob >= SCREENING_THRESHOLD:
        custom_tips.insert(
            0,
            "初篩風險高於 40% 提醒線，建議近期預約家醫科或利用國健署成人健檢，進行空腹血糖與糖化血色素（HbA1c）抽血確認。",
        )
    if user_features["PhysActivity"] == 0:
        custom_tips.append("建議從每週 3 次、餐後快走 15～20 分鐘開始建立規律運動習慣。")
    if user_features["Fruits"] == 0 or user_features["Veggies"] == 0:
        custom_tips.append("外食可優先夾取深綠色蔬菜與蛋白質，採用「先菜、再肉、後飯」順序有助穩定餐後血糖。")
    if user_features["Smoker"] == 1:
        custom_tips.append("抽菸會加重血管發炎與胰島素阻抗，建議善用台灣免費戒菸門診資源。")
    for tip in custom_tips:
        st.markdown(f"<div class='advice-item'>• {tip}</div>", unsafe_allow_html=True)


def render_principles_page(artifacts: dict):
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">SYSTEM PRINCIPLES</div>
            <h1 class="hero-title">系統是如何算出您的風險？</h1>
            <p class="hero-sub">用白話帶您看懂 25 萬筆資料背後的三大核心設計與限制。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    insights = artifacts["insights"]
    cluster_profiles = artifacts["cluster_profiles"]

    tab1, tab2, tab3 = st.tabs([
        "1. 為什麼寧可多提醒，不願漏掉？",
        "2. 哪些因素與 BMI（體位指數）最有關？",
        "3. 如何歸納 4 大生活族群？",
    ])

    # --- Tab 1 ---
    with tab1:
        hw1 = insights["hw1"]
        st.markdown(
            """
            - **避開準確率陷阱**：資料中 86% 的人沒有糖尿病，若全猜健康就有 86% 準確率，卻會漏掉 8 成以上真正病患。
            - **40% 高敏感度門檻**：提高少數病患權重並將提醒線調降至 40%，成功抓出近 **90%（Recall 89.6%）** 的潛在風險者。
            """
        )
        st.dataframe(hw1["comparison_df"], width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig_roc = go.Figure()
            roc_colors = [PALETTE["sage"], PALETTE["teal"]]
            for idx, (label, curve) in enumerate(hw1["roc_data"].items()):
                fig_roc.add_trace(
                    go.Scatter(
                        x=curve["fpr"],
                        y=curve["tpr"],
                        mode="lines",
                        line=dict(width=2.5, color=roc_colors[idx % len(roc_colors)]),
                        name=f"{label} ({curve['auc']:.3f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="隨機猜測 (0.50)", line=dict(dash="dash", color="#9AA5A1"))
            )
            fig_roc.update_layout(
                title="風險辨識曲線（越靠左上越準）",
                xaxis_title="誤報率（FPR）",
                yaxis_title="抓出率（Recall）",
                legend=dict(
                    x=0.98,
                    y=0.04,
                    xanchor="right",
                    yanchor="bottom",
                    bgcolor="rgba(250,248,245,0.88)",
                    bordercolor="#E6E0D6",
                    borderwidth=1,
                ),
            )
            st.plotly_chart(_style_plotly(fig_roc, height=370), width="stretch", config=PLOTLY_CONFIG)

        with c2:
            imp_df = hw1["feature_importance"].copy()
            imp_df["short_zh"] = imp_df["feature"].map(lambda k: SHORT_LABELS_ZH.get(k, k))
            imp_df = imp_df.sort_values("importance", ascending=True)
            fig_imp = px.bar(
                imp_df,
                x="importance",
                y="short_zh",
                orientation="h",
                title="影響風險前 10 大指標",
                labels={"importance": "影響權重", "short_zh": ""},
                color_discrete_sequence=[PALETTE["teal"]],
            )
            st.plotly_chart(_style_plotly(fig_imp, height=370), width="stretch", config=PLOTLY_CONFIG)

        st.markdown("#### 不同提醒門檻的取捨")
        st.dataframe(hw1["threshold_df"], width="stretch", hide_index=True)

    # --- Tab 2 ---
    with tab2:
        hw2 = insights["hw2"]
        st.markdown(
            f"""
            - **體位與慢性病高度連動**：分析 {hw2['filtered_count']:,} 筆資料發現，**高血壓、糖尿病、行動困難與自評健康較弱**是與較高 BMI 最相關的四大訊號。
            - **為何維持健康體位不能只看單一習慣**：即使綜合所有生活問卷指標，也僅能解釋約 **20% 的 BMI 差異（$R^2 \\approx 0.20$）**——其餘約 80% 來自每日熱量攝取、基礎代謝率與遺傳體質。
            """
        )
        st.dataframe(hw2["comparison_df"], width="stretch", hide_index=True)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            sc = hw2["scatter_sample"]
            fig_sc = px.scatter(
                sc,
                x="actual_bmi",
                y="pred_bmi",
                opacity=0.25,
                title="真實 BMI vs. 問卷推估 BMI",
                labels={"actual_bmi": "真實 BMI", "pred_bmi": "推估 BMI"},
                color_discrete_sequence=[PALETTE["sage"]],
            )
            fig_sc.add_trace(
                go.Scatter(x=[15, 60], y=[15, 60], mode="lines", name="完全準確線", line=dict(color=PALETTE["coral"], dash="dash", width=2))
            )
            fig_sc.update_layout(
                legend=dict(x=0.04, y=0.96, xanchor="left", yanchor="top", bgcolor="rgba(250,248,245,0.85)")
            )
            st.plotly_chart(_style_plotly(fig_sc, height=370), width="stretch", config=PLOTLY_CONFIG)

        with c2:
            imp_hw2 = hw2["feature_importance"].copy()
            imp_hw2["short_zh"] = imp_hw2["feature"].map(lambda k: SHORT_LABELS_ZH.get(k, k))
            imp_hw2 = imp_hw2.sort_values("importance", ascending=True)
            fig_imp2 = px.bar(
                imp_hw2,
                x="importance",
                y="short_zh",
                orientation="h",
                title="與 BMI 最相關的前 10 項指標",
                labels={"importance": "關聯權重", "short_zh": ""},
                color_discrete_sequence=[PALETTE["coral"]],
            )
            st.plotly_chart(_style_plotly(fig_imp2, height=370), width="stretch", config=PLOTLY_CONFIG)

    # --- Tab 3 ---
    with tab3:
        st.markdown(
            """
            - **不偷看答案的自然分群**：僅靠 11 項日常健康指標將 25 萬人分為 4 群（全程不放入糖尿病標籤）。
            - **事後驗證差距逾 10 倍**：揭曉真實糖尿病比例後，各群自然從 **2.9%** 一路拉開到 **32.6%**。
            """
        )

        profile_raw = cluster_profiles["profile_raw"].copy()
        display_cols = ["族群名稱", "人數", "佔比(%)", "BMI", "GenHlth", "PhysHlth", "Age", "HighBP", "DiffWalk", "真實糖尿病比例(%)"]
        st.dataframe(profile_raw[display_cols].round(2), width="stretch", hide_index=True)

        c1, c2 = st.columns([1.3, 1.0], gap="large")
        with c1:
            z_df = cluster_profiles["cluster_z_means"].copy()
            z_df.index = [cluster_profiles["personas"][c]["name"] for c in z_df.index]
            z_df.columns = [SHORT_LABELS_ZH.get(c, c) for c in z_df.columns]
            fig_hm = px.imshow(
                z_df,
                text_auto=".2f",
                color_continuous_scale=[[0.0, "#005450"], [0.5, "#FAF8F5"], [1.0, "#C85A3F"]],
                color_continuous_midpoint=0,
                title="四大族群特徵熱力圖（紅＝高於平均、綠＝低於平均）",
                aspect="auto",
            )
            fig_hm.update_xaxes(tickangle=-30)
            st.plotly_chart(_style_plotly(fig_hm, height=380, bottom=60), width="stretch", config=PLOTLY_CONFIG)

        with c2:
            overall_rate = cluster_profiles["overall_means"]["真實糖尿病比例(%)"]
            fig_rate = px.bar(
                profile_raw,
                x="族群名稱",
                y="真實糖尿病比例(%)",
                text=profile_raw["真實糖尿病比例(%)"].map(lambda v: f"{v:.1f}%"),
                title="事後驗證：各族群真實糖尿病比例",
                color="真實糖尿病比例(%)",
                color_continuous_scale=[[0.0, "#A3C9BD"], [0.5, "#D99B52"], [1.0, "#C85A3F"]],
            )
            fig_rate.update_traces(textposition="outside")
            fig_rate.add_hline(
                y=overall_rate,
                line_dash="dash",
                line_color=PALETTE["teal_dark"],
                annotation_text=f"平均 {overall_rate:.1f}%",
            )
            fig_rate.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(profile_raw["真實糖尿病比例(%)"]) * 1.18])
            fig_rate.update_xaxes(tickangle=-20, title="")
            st.plotly_chart(_style_plotly(fig_rate, height=380, bottom=64), width="stretch", config=PLOTLY_CONFIG)

        pca_df = cluster_profiles["pca_sample_df"]
        var_ratio = cluster_profiles["pca_var_ratio"]
        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="族群名稱",
            opacity=0.55,
            color_discrete_sequence=[PALETTE["ochre"], PALETTE["teal"], PALETTE["sage"], PALETTE["coral"]],
            title=f"25 萬人生活型態 2D 分布（保留 {(var_ratio.sum()*100):.1f}% 特徵資訊）",
            labels={
                "PC1": f"健康負荷軸 ({var_ratio[0]*100:.1f}%)",
                "PC2": f"年齡與習慣軸 ({var_ratio[1]*100:.1f}%)",
            },
        )
        fig_pca.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""))
        st.plotly_chart(_style_plotly(fig_pca, height=430, top=78), width="stretch", config=PLOTLY_CONFIG)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    _, c_back, _ = st.columns([1.2, 1.4, 1.2])
    with c_back:
        if st.button("← 回到健康風險評估", type="primary", width="stretch"):
            st.session_state["page"] = "assessment"
            st.rerun()


def main():
    init_state()
    render_top_nav()

    artifacts, missing = load_artifacts()
    if artifacts is None:
        st.error(
            f"找不到預訓練模型檔案：`{', '.join(missing)}`。\n\n"
            "請先於終端機執行 `python3 train_pipeline.py` 完成模型訓練與儲存後，再重新整理本頁面。"
        )
        st.stop()

    if st.session_state["page"] == "principles":
        render_principles_page(artifacts)
    else:
        step = st.session_state["step"]
        if step == 0:
            render_step_0_intro()
        elif step == 1:
            render_step_1_basics(artifacts["insights"]["bmi_stats"])
        elif step == 2:
            render_step_2_habits()
        elif step == 3:
            render_step_3_wellbeing()
        else:
            render_step_4_results(artifacts)


if __name__ == "__main__":
    main()
