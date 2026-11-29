import re

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Credit Wise | Loan Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# LOAD TRAINED MODELS
# ---------------------------------------------------------
@st.cache_resource
def load_models():
    return joblib.load("models/credit_wise.pkl")


model_data = load_models()

log_model = model_data["logistic_regression"]
knn_model = model_data["knn"]
nb_model = model_data["naive_bayes"]

scaler = model_data["scaler"]
ohe = model_data["onehot_encoder"]
le = model_data["education_encoder"]
cols = model_data["categorical_columns"]

# ---------------------------------------------------------
# DESIGN TOKENS
# ---------------------------------------------------------
PRIMARY = "#4F46E5"
ACCENT = "#06B6D4"
SUCCESS = "#10B981"
DANGER = "#EF4444"
WARNING = "#F59E0B"
MODEL_COLORS = [PRIMARY, ACCENT, "#F472B6"]

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
}

/* ---------- App shell ---------- */
.stApp {
    background:
        radial-gradient(900px 400px at 100% -10%, rgba(79,70,229,0.10), transparent 60%),
        radial-gradient(700px 400px at -10% 0%, rgba(6,182,212,0.10), transparent 60%),
        #F6F8FC;
    color: #0F172A;
}
.block-container {
    max-width: 1400px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, h4 { color: #0F172A !important; font-weight: 750 !important; letter-spacing: -0.01em; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1220 0%, #111B3A 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
[data-testid="stSidebar"] h1 { color: #FFFFFF !important; font-size: 24px !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 4px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
    padding: 10px 14px;
    border-radius: 10px;
    width: 100%;
    font-weight: 600;
    transition: all .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,0.07); }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(79,70,229,0.55), rgba(6,182,212,0.35));
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.12);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child { display: none; }
.side-status {
    display: flex; align-items: center; gap: 10px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.35);
    padding: 10px 14px; border-radius: 12px;
    font-size: 13px; font-weight: 600; margin: 6px 0 18px 0;
}
.side-dot { width: 8px; height: 8px; border-radius: 50%; background: #10B981; box-shadow: 0 0 0 4px rgba(16,185,129,0.25); }
.side-foot { font-size: 12px; opacity: .6; margin-top: 30px; line-height: 1.6; }

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #1E1B4B 0%, #4F46E5 55%, #06B6D4 120%);
    padding: 38px 42px; border-radius: 22px; margin-bottom: 26px;
    box-shadow: 0 20px 40px -12px rgba(79,70,229,0.45);
}
.hero::before, .hero::after {
    content: ""; position: absolute; border-radius: 50%;
    background: rgba(255,255,255,0.08);
}
.hero::before { width: 320px; height: 320px; right: -80px; top: -120px; }
.hero::after { width: 200px; height: 200px; right: 160px; bottom: -120px; }
.hero .badge {
    display: inline-block; background: rgba(255,255,255,0.16);
    color: #FFFFFF; font-size: 12px; font-weight: 600; letter-spacing: .08em;
    padding: 6px 14px; border-radius: 999px; margin-bottom: 14px;
    border: 1px solid rgba(255,255,255,0.25);
}
.hero h2 { color: #FFFFFF !important; font-size: 34px !important; margin: 0 0 10px 0 !important; position: relative; }
.hero p { color: #E0E7FF !important; font-size: 16px; margin: 0; max-width: 680px; line-height: 1.6; position: relative; }

/* ---------- Cards ---------- */
.card {
    background: #FFFFFF; border: 1px solid #E5EAF3; border-radius: 18px;
    padding: 22px 24px; box-shadow: 0 6px 20px -8px rgba(15,23,42,0.08);
    height: 100%;
}
.card:hover { box-shadow: 0 14px 30px -10px rgba(79,70,229,0.18); transform: translateY(-2px); transition: all .2s ease; }
.kpi { display: flex; align-items: center; gap: 16px; }
.kpi .icon {
    width: 52px; height: 52px; border-radius: 14px; flex: none;
    display: flex; align-items: center; justify-content: center; font-size: 24px;
}
.kpi .label { font-size: 13px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: .05em; }
.kpi .value { font-size: 30px; font-weight: 800; color: #0F172A; line-height: 1.15; }
.kpi .sub { font-size: 12.5px; color: #94A3B8; margin-top: 2px; }

.section-title { display: flex; align-items: center; gap: 10px; margin: 30px 0 14px 0; }
.section-title .bar { width: 5px; height: 22px; border-radius: 4px; background: linear-gradient(180deg, #4F46E5, #06B6D4); }
.section-title span { font-size: 20px; font-weight: 750; color: #0F172A; }

.step-num {
    width: 38px; height: 38px; border-radius: 12px;
    background: linear-gradient(135deg, #4F46E5, #06B6D4);
    color: #FFFFFF; font-weight: 800; display: flex; align-items: center; justify-content: center; margin-bottom: 12px;
}
.card h4 { margin: 0 0 6px 0 !important; font-size: 16px !important; }
.card p { margin: 0; color: #64748B; font-size: 14px; line-height: 1.55; }

.tag {
    display: inline-block; font-size: 11.5px; font-weight: 700; padding: 4px 10px;
    border-radius: 999px; margin: 10px 6px 0 0;
}
.tag.indigo { background: #EEF2FF; color: #4338CA; }
.tag.cyan { background: #ECFEFF; color: #0E7490; }
.tag.pink { background: #FDF2F8; color: #BE185D; }
.tag.green { background: #ECFDF5; color: #047857; }

/* ---------- Result ---------- */
.result-banner {
    border-radius: 20px; padding: 26px 30px; color: #FFFFFF; margin-bottom: 18px;
    display: flex; align-items: center; gap: 20px;
}
.result-banner.ok { background: linear-gradient(120deg, #059669, #10B981); box-shadow: 0 16px 30px -12px rgba(16,185,129,.55); }
.result-banner.no { background: linear-gradient(120deg, #DC2626, #F87171); box-shadow: 0 16px 30px -12px rgba(239,68,68,.5); }
.result-banner .big { font-size: 40px; }
.result-banner h3 { color: #FFFFFF !important; margin: 0 !important; font-size: 26px !important; }
.result-banner p { margin: 4px 0 0 0; color: rgba(255,255,255,.9); font-size: 14px; }

.ring-wrap { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 6px 0; }
.ring {
    width: 170px; height: 170px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
}
.ring-inner {
    width: 130px; height: 130px; border-radius: 50%; background: #FFFFFF;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
}
.ring-inner .num { font-size: 30px; font-weight: 800; color: #0F172A; }
.ring-inner .cap { font-size: 11.5px; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }

.prob-row { margin: 10px 0 14px 0; }
.prob-head { display: flex; justify-content: space-between; font-size: 13.5px; font-weight: 600; color: #334155; margin-bottom: 6px; }
.prob-track { background: #EEF2F7; height: 10px; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }

.chip-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
.chip { background: #F8FAFC; border: 1px solid #E5EAF3; border-radius: 14px; padding: 14px 16px; }
.chip .k { font-size: 12px; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.chip .v { font-size: 20px; font-weight: 800; color: #0F172A; margin-top: 2px; }
.chip .n { font-size: 12px; margin-top: 2px; font-weight: 600; }
.good { color: #059669; } .mid { color: #D97706; } .bad { color: #DC2626; }

/* ---------- Native widgets ---------- */
div[data-testid="stMetric"] {
    background: #FFFFFF !important; padding: 20px; border-radius: 16px;
    border: 1px solid #E5EAF3; box-shadow: 0 6px 20px -8px rgba(15,23,42,0.08);
}
div[data-testid="stMetricLabel"] p { color: #64748B !important; font-weight: 600 !important; }
div[data-testid="stMetricValue"] { color: #4338CA !important; font-weight: 800 !important; }

[data-testid="stForm"] {
    background: #FFFFFF; padding: 28px; border-radius: 20px;
    border: 1px solid #E5EAF3; box-shadow: 0 10px 30px -12px rgba(15,23,42,0.10);
}
[data-testid="stWidgetLabel"] p { color: #334155 !important; font-weight: 600 !important; font-size: 14px !important; }
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input {
    border-radius: 10px !important; border-color: #D5DDEA !important; background: #F8FAFC !important;
}
div[data-baseweb="select"] > div:focus-within, div[data-testid="stNumberInput"] input:focus {
    border-color: #4F46E5 !important; box-shadow: 0 0 0 3px rgba(79,70,229,0.15) !important;
}

div.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(120deg, #4F46E5, #06B6D4) !important;
    color: #FFFFFF !important; border: none !important; border-radius: 12px !important;
    min-height: 50px; font-weight: 700 !important; font-size: 16px !important;
    box-shadow: 0 10px 20px -8px rgba(79,70,229,0.6);
    transition: all .2s ease;
}
div.stButton > button:hover, .stFormSubmitButton > button:hover {
    filter: brightness(1.08); transform: translateY(-1px);
    box-shadow: 0 14px 24px -8px rgba(79,70,229,0.7);
}
div.stButton > button p, .stFormSubmitButton > button p { color: #FFFFFF !important; }

[data-testid="stDataFrame"] { border: 1px solid #E5EAF3; border-radius: 14px; overflow: hidden; }
hr { border-color: #E5EAF3; }
[data-testid="stSelectbox"] { max-width: 100%; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# UI HELPERS
# ---------------------------------------------------------
def html(markup: str):
    """Render HTML safely (strips indentation so Markdown never treats it as code)."""
    cleaned = re.sub(r"\n\s+", "\n", markup.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def hero(badge: str, title: str, subtitle: str):
    html(
        f"""
<div class="hero">
<div class="badge">{badge}</div>
<h2>{title}</h2>
<p>{subtitle}</p>
</div>
"""
    )


def section(title: str):
    html(f'<div class="section-title"><div class="bar"></div><span>{title}</span></div>')


def kpi(icon: str, label: str, value: str, sub: str, bg: str):
    return f"""
<div class="card kpi">
<div class="icon" style="background:{bg}">{icon}</div>
<div>
<div class="label">{label}</div>
<div class="value">{value}</div>
<div class="sub">{sub}</div>
</div>
</div>
"""


def info_card(title: str, body: str, tags: str = "", step: str = ""):
    step_html = f'<div class="step-num">{step}</div>' if step else ""
    return f"""
<div class="card">
{step_html}
<h4>{title}</h4>
<p>{body}</p>
{tags}
</div>
"""


def chart_theme(chart):
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#64748B", titleColor="#64748B",
            gridColor="#EEF2F7", domainColor="#E5EAF3", labelFontSize=12,
        )
        .configure_legend(labelColor="#334155", titleColor="#334155", orient="bottom")
    )


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.sidebar.title("🏦 Credit Wise")
st.sidebar.caption("INTELLIGENT LOAN PREDICTION")
st.sidebar.markdown(
    '<div class="side-status"><div class="side-dot"></div>ML models loaded</div>',
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "Navigation",
    [
        "📊  Dashboard",
        "📝  Loan Prediction",
        "⚖️  Model Comparison",
        "📈  Analytics",
        "ℹ️  About",
    ],
    label_visibility="collapsed",
)
page = page.split("  ", 1)[1]

st.sidebar.markdown(
    '<div class="side-foot">3 models · 18 features<br>Built with Scikit-learn &amp; Streamlit</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------
if page == "Dashboard":

    hero(
        "AI-POWERED LENDING",
        "Welcome to Credit Wise",
        "Estimate loan approval outcomes in seconds using three trained machine "
        "learning models, built from applicant personal, financial, and loan data.",
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("👥", "Applicants", "1,000", "Records in dataset", "#EEF2FF"), unsafe_allow_html=True)
    k2.markdown(kpi("🤖", "ML Algorithms", "3", "LogReg · KNN · GNB", "#ECFEFF"), unsafe_allow_html=True)
    k3.markdown(kpi("🧬", "Features", "18", "Personal · Financial · Loan", "#FDF2F8"), unsafe_allow_html=True)
    k4.markdown(kpi("🎯", "Best Accuracy", "88%", "Logistic Regression", "#ECFDF5"), unsafe_allow_html=True)

    section("Machine Learning Models")
    m1, m2, m3 = st.columns(3)
    m1.markdown(
        info_card(
            "Logistic Regression",
            "A linear classifier that models approval probability. Fast, interpretable, and the top performer here.",
            '<span class="tag green">Best accuracy · 88%</span><span class="tag indigo">Linear</span>',
        ),
        unsafe_allow_html=True,
    )
    m2.markdown(
        info_card(
            "K-Nearest Neighbors",
            "A distance-based classifier that compares an applicant with the most similar past applicants.",
            '<span class="tag cyan">Distance-based</span><span class="tag indigo">Non-parametric</span>',
        ),
        unsafe_allow_html=True,
    )
    m3.markdown(
        info_card(
            "Gaussian Naive Bayes",
            "A probabilistic classifier built on Bayes' theorem. Highest precision of the three models.",
            '<span class="tag green">Best precision · 81%</span><span class="tag pink">Probabilistic</span>',
        ),
        unsafe_allow_html=True,
    )

    section("How Credit Wise Works")
    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(
        info_card("Applicant Information", "Enter personal, employment and financial details.", step="1"),
        unsafe_allow_html=True,
    )
    s2.markdown(
        info_card("Data Processing", "Inputs are encoded and scaled exactly like the training data.", step="2"),
        unsafe_allow_html=True,
    )
    s3.markdown(
        info_card("Model Prediction", "Pick one of the three trained ML algorithms.", step="3"),
        unsafe_allow_html=True,
    )
    s4.markdown(
        info_card("Prediction Result", "See the loan status, confidence and risk indicators.", step="4"),
        unsafe_allow_html=True,
    )

    st.write("")
    st.info("👉 Open **Loan Prediction** from the sidebar to evaluate an application.")

# ---------------------------------------------------------
# LOAN PREDICTION
# ---------------------------------------------------------
elif page == "Loan Prediction":

    hero(
        "ELIGIBILITY CHECK",
        "Loan Eligibility Assessment",
        "Complete the applicant details, choose a trained model, and get an "
        "instant approval estimate with confidence and risk indicators.",
    )

    # Model selector outside the form so it is available on submit.
    selected_model = st.selectbox(
        "🤖  Select Machine Learning Algorithm",
        ["Logistic Regression", "KNN", "Gaussian Naive Bayes"],
    )

    with st.form("loan_form"):

        st.subheader("👤 Personal Information")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input("Age", 21, 59, 30)
            gender = st.selectbox("Gender", ["Male", "Female"])

        with c2:
            marital = st.selectbox("Marital Status", ["Single", "Married"])
            education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])

        with c3:
            dependents = st.selectbox("Dependents", [0, 1, 2, 3])
            employment = st.selectbox(
                "Employment Status",
                ["Salaried", "Self-employed", "Contract", "Unemployed"],
            )

        st.divider()
        st.subheader("💰 Financial Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            income = st.number_input("Applicant Income", 0, 1000000, 10000)
            co_income = st.number_input("Coapplicant Income", 0, 1000000, 5000)
            credit_score = st.number_input("Credit Score", 300, 900, 680)

        with c2:
            savings = st.number_input("Savings", 0, 1000000, 10000)
            existing_loans = st.number_input("Existing Loans", 0, 20, 1)
            dti = st.number_input("DTI Ratio", 0.0, 1.0, 0.30, step=0.01)

        with c3:
            collateral = st.number_input("Collateral Value", 0, 1000000, 20000)
            loan_amount = st.number_input("Loan Amount", 0, 1000000, 15000)
            loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60, 72, 84])

        st.divider()
        st.subheader("🏠 Additional Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            purpose = st.selectbox(
                "Loan Purpose", ["Personal", "Car", "Business", "Home", "Education"]
            )

        with c2:
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        with c3:
            employer = st.selectbox(
                "Employer Category",
                ["Private", "Government", "Unemployed", "MNC", "Business"],
            )

        submitted = st.form_submit_button("⚡ Predict Loan Approval", use_container_width=True)

    # -----------------------------------------------------
    # PREDICTION AND PREPROCESSING
    # -----------------------------------------------------
    if submitted:

        try:
            # 1. Collect applicant information
            input_data = pd.DataFrame([{
                "Applicant_Income": income,
                "Coapplicant_Income": co_income,
                "Employment_Status": employment,
                "Age": age,
                "Marital_Status": marital,
                "Dependents": dependents,
                "Credit_Score": credit_score,
                "Existing_Loans": existing_loans,
                "DTI_Ratio": dti,
                "Savings": savings,
                "Collateral_Value": collateral,
                "Loan_Amount": loan_amount,
                "Loan_Term": loan_term,
                "Loan_Purpose": purpose,
                "Property_Area": property_area,
                "Education_Level": education,
                "Gender": gender,
                "Employer_Category": employer,
            }])

            # 2. Encode Education Level
            input_data["Education_Level"] = le.transform(input_data["Education_Level"])

            # 3. One-hot encode categorical columns
            encoded = ohe.transform(input_data[cols])
            encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols))

            input_data = pd.concat(
                [
                    input_data.drop(columns=cols).reset_index(drop=True),
                    encoded_df.reset_index(drop=True),
                ],
                axis=1,
            )

            # 4. Same feature engineering as training
            input_data["DTI_Ratio_sq"] = input_data["DTI_Ratio"] ** 2
            input_data["Credit_Score_sq"] = input_data["Credit_Score"] ** 2
            input_data = input_data.drop(columns=["DTI_Ratio", "Credit_Score"])

            # 5. Match the training feature order
            input_data = input_data.reindex(columns=model_data["feature_columns"], fill_value=0)

            # 6. Scale input
            input_scaled = scaler.transform(input_data)

            # 7. Predict using the selected model
            if selected_model == "Logistic Regression":
                prediction = log_model.predict(input_scaled)[0]
                probabilities = log_model.predict_proba(input_scaled)[0]
            elif selected_model == "KNN":
                prediction = knn_model.predict(input_scaled)[0]
                probabilities = knn_model.predict_proba(input_scaled)[0]
            else:
                prediction = nb_model.predict(input_scaled)[0]
                probabilities = nb_model.predict_proba(input_scaled)[0]

            # 8. Display result
            approved = prediction == 1
            confidence = probabilities[int(prediction)] * 100
            p_approve = probabilities[1] * 100 if len(probabilities) > 1 else confidence
            p_reject = 100 - p_approve
            ring_color = SUCCESS if approved else DANGER

            section("Prediction Result")

            if approved:
                html(
                    """
<div class="result-banner ok">
<div class="big">✅</div>
<div><h3>Loan Status: APPROVED</h3>
<p>The selected model predicts this application is likely to be approved.</p></div>
</div>
"""
                )
            else:
                html(
                    """
<div class="result-banner no">
<div class="big">❌</div>
<div><h3>Loan Status: NOT APPROVED</h3>
<p>The selected model predicts this application is unlikely to be approved.</p></div>
</div>
"""
                )

            # Derived indicators (display only, not used by the model)
            total_income = income + co_income
            lti = loan_amount / total_income if total_income else 0
            coverage = collateral / loan_amount if loan_amount else 0
            savings_cover = savings / loan_amount if loan_amount else 0

            def rate(value, good, mid, higher_is_better=True):
                if higher_is_better:
                    return ("good", "Strong") if value >= good else (("mid", "Fair") if value >= mid else ("bad", "Weak"))
                return ("good", "Low") if value <= good else (("mid", "Moderate") if value <= mid else ("bad", "High"))

            lti_c, lti_t = rate(lti, 3, 6, higher_is_better=False)
            cov_c, cov_t = rate(coverage, 1.0, 0.5)
            sav_c, sav_t = rate(savings_cover, 0.5, 0.2)
            dti_c, dti_t = rate(dti, 0.35, 0.5, higher_is_better=False)

            left, mid, right = st.columns([1, 1.2, 1.4])

            with left:
                html(
                    f"""
<div class="card ring-wrap">
<div class="ring" style="background: conic-gradient({ring_color} {confidence * 3.6}deg, #EEF2F7 0deg);">
<div class="ring-inner"><div class="num">{confidence:.1f}%</div><div class="cap">Confidence</div></div>
</div>
<div style="margin-top:14px;font-weight:700;color:#334155">{selected_model}</div>
</div>
"""
                )

            with mid:
                html(
                    f"""
<div class="card">
<h4>Probability Breakdown</h4>
<div class="prob-row">
<div class="prob-head"><span>Approved</span><span>{p_approve:.1f}%</span></div>
<div class="prob-track"><div class="prob-fill" style="width:{p_approve:.1f}%;background:{SUCCESS}"></div></div>
</div>
<div class="prob-row">
<div class="prob-head"><span>Not Approved</span><span>{p_reject:.1f}%</span></div>
<div class="prob-track"><div class="prob-fill" style="width:{p_reject:.1f}%;background:{DANGER}"></div></div>
</div>
<p style="margin-top:14px">Credit score <b>{credit_score}</b> · {loan_term} months · {purpose} loan</p>
</div>
"""
                )

            with right:
                html(
                    f"""
<div class="card">
<h4>Risk Indicators</h4>
<div class="chip-grid">
<div class="chip"><div class="k">Total Income</div><div class="v">{total_income:,}</div><div class="n" style="color:#64748B">Applicant + Co-applicant</div></div>
<div class="chip"><div class="k">Loan-to-Income</div><div class="v">{lti:.1f}x</div><div class="n {lti_c}">{lti_t}</div></div>
<div class="chip"><div class="k">Collateral Cover</div><div class="v">{coverage:.0%}</div><div class="n {cov_c}">{cov_t}</div></div>
<div class="chip"><div class="k">DTI Ratio</div><div class="v">{dti:.0%}</div><div class="n {dti_c}">{dti_t}</div></div>
</div>
</div>
"""
                )

            st.caption(
                "This result is a machine-learning estimate, not a final lending decision. "
                "Risk indicators are for guidance only and are not model inputs."
            )

        except Exception as error:
            st.error("Unable to generate the prediction.")
            st.exception(error)

# ---------------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------------
elif page == "Model Comparison":

    hero(
        "MODEL PERFORMANCE",
        "Model Comparison",
        "Compare accuracy, precision, recall and F1 score across the trained machine learning models.",
    )

    results = pd.DataFrame({
        "Model": ["Logistic Regression", "KNN", "Gaussian Naive Bayes"],
        "Accuracy": [88.0, 78.5, 86.0],
        "Precision": [78.46, 67.31, 81.13],
        "Recall": [83.61, 57.38, 70.49],
        "F1 Score": [80.95, 61.95, 75.44],
    })

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]
    icons = ["🎯", "🔬", "📡", "⚖️"]
    bgs = ["#EEF2FF", "#ECFEFF", "#FDF2F8", "#ECFDF5"]

    cols_k = st.columns(4)
    for col, metric, icon, bg in zip(cols_k, metrics, icons, bgs):
        best = results.loc[results[metric].idxmax()]
        col.markdown(
            kpi(icon, f"Best {metric}", f"{best[metric]:.2f}%", best["Model"], bg),
            unsafe_allow_html=True,
        )

    section("Metrics by Model")
    long_df = results.melt("Model", var_name="Metric", value_name="Score")
    chart = (
        alt.Chart(long_df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("Metric:N", title=None, sort=metrics, axis=alt.Axis(labelAngle=0)),
            xOffset="Model:N",
            y=alt.Y("Score:Q", title="Score (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Model:N", title=None,
                scale=alt.Scale(domain=list(results["Model"]), range=MODEL_COLORS),
            ),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".2f")],
        )
        .properties(height=360)
    )
    st.altair_chart(chart_theme(chart), use_container_width=True)

    section("Detailed Scores")
    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True,
        column_config={
            m: st.column_config.ProgressColumn(m, min_value=0, max_value=100, format="%.2f%%")
            for m in metrics
        },
    )

    st.info(
        "🏆 Logistic Regression has the highest accuracy (88%) and recall. "
        "Gaussian Naive Bayes has the highest precision (81.13%)."
    )

# ---------------------------------------------------------
# ANALYTICS
# ---------------------------------------------------------
elif page == "Analytics":

    hero(
        "DATA EXPLORER",
        "Dataset Analytics",
        "Explore the loan dataset: size, approval distribution and feature behaviour.",
    )

    try:
        df = pd.read_csv("loan_approval_data.csv")

        num_cols = df.select_dtypes("number").columns.tolist()
        cat_cols = [c for c in df.columns if c not in num_cols]

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("🗂️", "Total Records", f"{len(df):,}", "Rows in dataset", "#EEF2FF"), unsafe_allow_html=True)
        k2.markdown(kpi("🧱", "Total Columns", f"{len(df.columns)}", "Features + target", "#ECFEFF"), unsafe_allow_html=True)
        k3.markdown(kpi("🔢", "Numeric", f"{len(num_cols)}", "Numeric columns", "#FDF2F8"), unsafe_allow_html=True)
        k4.markdown(kpi("🏷️", "Categorical", f"{len(cat_cols)}", "Categorical columns", "#ECFDF5"), unsafe_allow_html=True)

        left, right = st.columns([1, 1.4])

        with left:
            section("Loan Approval Distribution")
            if "Loan_Approved" in df.columns:
                counts = df["Loan_Approved"].value_counts()
                dist = pd.DataFrame({"Status": counts.index.astype(str), "Count": counts.values})
                donut = (
                    alt.Chart(dist)
                    .mark_arc(innerRadius=70, outerRadius=120)
                    .encode(
                        theta="Count:Q",
                        color=alt.Color(
                            "Status:N", title=None,
                            scale=alt.Scale(range=[PRIMARY, ACCENT, "#F472B6", WARNING]),
                        ),
                        tooltip=["Status", "Count"],
                    )
                    .properties(height=300)
                )
                st.altair_chart(chart_theme(donut), use_container_width=True)
            else:
                st.warning("The Loan_Approved column was not found in the dataset.")

        with right:
            section("Feature Distribution")
            if num_cols:
                feature = st.selectbox("Choose a numeric feature", num_cols)
                hist = (
                    alt.Chart(df)
                    .mark_bar(color=PRIMARY, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X(f"{feature}:Q", bin=alt.Bin(maxbins=30), title=feature),
                        y=alt.Y("count()", title="Count"),
                        tooltip=[alt.Tooltip("count()", title="Count")],
                    )
                    .properties(height=250)
                )
                st.altair_chart(chart_theme(hist), use_container_width=True)

        section("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        if num_cols:
            section("Summary Statistics")
            st.dataframe(df[num_cols].describe().T.round(2), use_container_width=True)

    except FileNotFoundError:
        st.error(
            "Dataset not found. Keep loan_approval_data.csv "
            "in the same project folder as app.py."
        )

# ---------------------------------------------------------
# ABOUT
# ---------------------------------------------------------
elif page == "About":

    hero(
        "ABOUT",
        "About Credit Wise",
        "A machine-learning educational project built to explore loan approval prediction.",
    )

    a1, a2 = st.columns(2)
    a1.markdown(
        info_card(
            "Machine Learning Algorithms",
            "Three classifiers are trained on the same preprocessed data and can be compared side by side.",
            '<span class="tag indigo">Logistic Regression</span>'
            '<span class="tag cyan">K-Nearest Neighbors</span>'
            '<span class="tag pink">Gaussian Naive Bayes</span>',
        ),
        unsafe_allow_html=True,
    )
    a2.markdown(
        info_card(
            "Technologies",
            "The full pipeline, from data processing to the web interface, is built with open-source tools.",
            '<span class="tag indigo">Python</span><span class="tag cyan">Pandas</span>'
            '<span class="tag cyan">NumPy</span><span class="tag green">Scikit-learn</span>'
            '<span class="tag pink">Altair</span><span class="tag indigo">Streamlit</span>',
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    st.caption("Credit Wise | Machine Learning Project")
