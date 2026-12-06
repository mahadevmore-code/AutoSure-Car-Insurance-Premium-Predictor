
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AutoSure | Car Insurance Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# =====================================================
# 2. MODEL FEATURES
# =====================================================

FEATURES = [
    'Response', 'Gender', 'Income',
    'Months.Since.Last.Claim',
    'Months.Since.Policy.Inception',
    'Number.of.Open.Complaints',
    'Number.of.Policies',
    'Coverage_Extended', 'Coverage_Premium',
    'Education_College', 'Education_Doctor',
    'Education_High School or Below', 'Education_Master',
    'EmploymentStatus_Employed',
    'EmploymentStatus_Medical Leave',
    'EmploymentStatus_Retired',
    'EmploymentStatus_Unemployed',
    'Location.Code_Suburban', 'Location.Code_Urban',
    'Marital.Status_Married', 'Marital.Status_Single',
    'Policy.Type_Personal Auto', 'Policy.Type_Special Auto',
    'Policy_Corporate L2', 'Policy_Corporate L3',
    'Policy_Personal L1', 'Policy_Personal L2',
    'Policy_Personal L3', 'Policy_Special L1',
    'Policy_Special L2', 'Policy_Special L3',
    'Renew.Offer.Type_Offer2', 'Renew.Offer.Type_Offer3',
    'Renew.Offer.Type_Offer4',
    'Sales.Channel_Branch', 'Sales.Channel_Call Center',
    'Sales.Channel_Web',
    'Vehicle.Class_Luxury Car',
    'Vehicle.Class_Luxury SUV',
    'Vehicle.Class_SUV',
    'Vehicle.Class_Sports Car',
    'Vehicle.Class_Two-Door Car',
    'Vehicle.Size_Medsize', 'Vehicle.Size_Small'
]

# =====================================================
# 3. PROFESSIONAL DESIGN
# =====================================================

st.markdown("""
<style>

/* Main page background */
.stApp {
    background: linear-gradient(
        115deg,
        #34485a 0%,
        #293f50 50%,
        #1c303d 100%
    );
    color: #172b45;
}

.block-container {
    max-width: 1500px;
    padding: 1.5rem 3rem 3rem 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Hero banner */
.hero {
    background:
        radial-gradient(circle at 85% 30%, #315c83 0%, transparent 35%),
        linear-gradient(115deg, #10243c, #173c5d 65%, #245878);
    padding: 48px 50px;
    border-radius: 22px;
    color: white;
    min-height: 255px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 12px 30px rgba(18, 43, 70, 0.16);
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: 43px !important;
    font-weight: 800;
    margin: 0;
}

.hero h3 {
    color: #d7e9f8 !important;
    font-size: 21px !important;
    font-weight: 500;
    margin-top: 12px;
}

.hero p {
    color: #e5eef7 !important;
    font-size: 15px;
}

.hero-car {
    position: absolute;
    right: 55px;
    top: 40px;
    font-size: 110px;
    opacity: 0.95;
}

/* Intro strip */
.intro {
    background: white;
    padding: 20px 25px;
    border-radius: 15px;
    border: 1px solid #e0e8f1;
    margin: 20px 0;
}

.intro h3 {
    color: #173451 !important;
    margin-bottom: 5px;
}

.intro p {
    color: #60758a !important;
    margin: 0;
}

/* Form cards */
div[data-testid="stForm"] {
    background: white;
    border: 1px solid #e0e7ef;
    border-radius: 18px;
    padding: 28px;
    box-shadow: 0 5px 20px rgba(27, 55, 83, 0.06);
}

/* Section headings */
.section-heading {
    color: #183c5c;
    font-size: 22px;
    font-weight: 750;
    padding-bottom: 10px;
    border-bottom: 1px solid #e8edf3;
    margin: 12px 0 22px 0;
}

/* Labels */
label, .stSelectbox label, .stNumberInput label {
    color: #263f59 !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

/* Dropdown boxes */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #cbd7e4 !important;
    border-radius: 9px !important;
    min-height: 43px;
}

div[data-baseweb="select"] * {
    color: #172b45 !important;
}

/* Number boxes */
div[data-baseweb="input"] > div {
    background: #ffffff !important;
    border: 1px solid #cbd7e4 !important;
    border-radius: 9px !important;
    min-height: 43px;
}

div[data-baseweb="input"] input {
    color: #172b45 !important;
    background: white !important;
}

/* Focus effects */
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within {
    border-color: #1684d8 !important;
    box-shadow: 0 0 0 2px rgba(22,132,216,0.12);
}

/* Main prediction button */
div[data-testid="stFormSubmitButton"] button {
    width: 100%;
    height: 58px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #087dce, #0758a6);
    color: white !important;
    font-size: 18px;
    font-weight: 750;
    transition: 0.2s ease;
    margin-top: 15px;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(90deg, #0669b1, #064987);
    box-shadow: 0 7px 18px rgba(8, 100, 180, 0.23);
    transform: translateY(-1px);
}

/* Result card */
.result-card {
    background: linear-gradient(120deg, #103c59, #087b73);
    padding: 35px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-top: 28px;
    box-shadow: 0 10px 25px rgba(10, 74, 91, 0.16);
}

.result-card h2 {
    color: #e7f7ff !important;
    font-size: 20px;
}

.result-card h1 {
    color: white !important;
    font-size: 48px !important;
    margin: 10px 0;
}

.result-card p {
    color: #d8f0ed !important;
}

/* =====================================================
   4. PREDICTION SUMMARY - WHITE TEXT FIX
   ===================================================== */

/* Summary heading */
.summary-heading {
    color: #ffffff !important;
    font-size: 25px;
    font-weight: 750;
    margin: 25px 0 18px 0;
}

/* Metric labels */
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label p {
    color: #ffffff !important;
}

/* Metric values */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #ffffff !important;
}

/* Metric supporting text */
div[data-testid="stMetricDelta"] {
    color: #e0edf5 !important;
}

/* Feature expander */
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary svg {
    color: #ffffff !important;
}

/* Caption */
.stApp div[data-testid="stCaptionContainer"],
.stApp div[data-testid="stCaptionContainer"] p {
    color: #ffffff !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #e0eaf2;
    font-size: 13px;
    padding: 25px 0 5px 0;
}

/* Mobile layout */
@media (max-width: 700px) {
    .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 30px 22px;
    }

    .hero h1 {
        font-size: 32px !important;
    }

    .hero-car {
        display: none;
    }
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-car">🚘</div>
    <h1>AutoSure</h1>
    <h3>Intelligent Car Insurance Premium Predictor</h3>
    <br>
    <p>
        Discover an estimated insurance premium using
        machine learning and customer information.
    </p>
    <p>
        ⚡ Quick Estimates &nbsp;&nbsp; | &nbsp;&nbsp;
        📊 Data-Driven Predictions &nbsp;&nbsp; | &nbsp;&nbsp;
        🛡️ Smarter Decisions
    </p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 5. INTRODUCTION
# =====================================================

st.markdown("""
<div class="intro">
    <h3>🚗 Let's calculate your insurance premium</h3>
    <p>
        Complete the information below. Our machine learning
        model will estimate your monthly automobile premium.
    </p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# 6. INPUT FORM
# =====================================================

with st.form("insurance_form"):

    st.markdown(
        '<div class="section-heading">👤 01 — Customer Profile</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])

    with c2:
        response = st.selectbox("Marketing Response", ["No", "Yes"])

    with c3:
        income = st.number_input(
            "Annual Income", min_value=0,
            value=50000, step=1000
        )

    c1, c2, c3 = st.columns(3)

    with c1:
        education = st.selectbox(
            "Education",
            ["Bachelor", "College", "Doctor",
             "High School or Below", "Master"]
        )

    with c2:
        employment = st.selectbox(
            "Employment Status",
            ["Disabled", "Employed", "Medical Leave",
             "Retired", "Unemployed"]
        )

    with c3:
        marital = st.selectbox(
            "Marital Status", ["Divorced", "Married", "Single"]
        )

    c1, c2 = st.columns(2)

    with c1:
        location = st.selectbox(
            "Location", ["Rural", "Suburban", "Urban"]
        )

    with c2:
        complaints = st.number_input(
            "Number of Open Complaints",
            min_value=0, value=0, step=1
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">🚘 02 — Vehicle Information</div>',
        unsafe_allow_html=True
    )

    v1, v2 = st.columns(2)

    with v1:
        vehicle_class = st.selectbox(
            "Vehicle Class",
            ["Four-Door Car", "Luxury Car", "Luxury SUV",
             "SUV", "Sports Car", "Two-Door Car"]
        )

    with v2:
        vehicle_size = st.selectbox(
            "Vehicle Size", ["Large", "Medsize", "Small"]
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">📋 03 — Insurance Policy</div>',
        unsafe_allow_html=True
    )

    p1, p2, p3 = st.columns(3)

    with p1:
        coverage = st.selectbox(
            "Coverage Type", ["Basic", "Extended", "Premium"]
        )

    with p2:
        policy_type = st.selectbox(
            "Policy Type",
            ["Corporate Auto", "Personal Auto", "Special Auto"]
        )

    with p3:
        policy = st.selectbox(
            "Policy Level",
            ["Corporate L1", "Corporate L2", "Corporate L3",
             "Personal L1", "Personal L2", "Personal L3",
             "Special L1", "Special L2", "Special L3"]
        )

    p1, p2, p3 = st.columns(3)

    with p1:
        renewal = st.selectbox(
            "Renewal Offer", ["Offer1", "Offer2", "Offer3", "Offer4"]
        )

    with p2:
        channel = st.selectbox(
            "Sales Channel", ["Agent", "Branch", "Call Center", "Web"]
        )

    with p3:
        policies = st.number_input(
            "Number of Policies",
            min_value=1, value=1, step=1
        )

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">📊 04 — Insurance History</div>',
        unsafe_allow_html=True
    )

    h1, h2 = st.columns(2)

    with h1:
        last_claim = st.number_input(
            "Months Since Last Claim",
            min_value=0, value=12, step=1
        )

    with h2:
        inception = st.number_input(
            "Months Since Policy Inception",
            min_value=0, value=24, step=1
        )

    st.markdown("")
    submitted = st.form_submit_button(
        "🚀  Calculate My Insurance Premium"
    )

# =====================================================
# 7. PREDICTION
# =====================================================

if submitted:

    data = {feature: 0 for feature in FEATURES}

    data.update({
        "Gender": {"Female": 0, "Male": 1}[gender],
        "Response": {"No": 0, "Yes": 1}[response],
        "Income": income,
        "Months.Since.Last.Claim": last_claim,
        "Months.Since.Policy.Inception": inception,
        "Number.of.Open.Complaints": complaints,
        "Number.of.Policies": policies
    })

    selected_categories = {
        "Coverage": coverage,
        "Education": education,
        "EmploymentStatus": employment,
        "Location.Code": location,
        "Marital.Status": marital,
        "Policy.Type": policy_type,
        "Policy": policy,
        "Renew.Offer.Type": renewal,
        "Sales.Channel": channel,
        "Vehicle.Class": vehicle_class,
        "Vehicle.Size": vehicle_size
    }

    for column, category in selected_categories.items():

        feature_name = f"{column}_{category}"

        if feature_name in data:
            data[feature_name] = 1

    input_df = pd.DataFrame([data], columns=FEATURES)

    try:
        if hasattr(model, "feature_names_in_"):
            if list(model.feature_names_in_) != FEATURES:
                st.error(
                    "The model's expected feature names or order "
                    "do not match the application."
                )
                st.stop()

        prediction = float(model.predict(input_df)[0])

        if not pd.notna(prediction):
            raise ValueError("Model returned an invalid prediction.")

        annual_estimate = prediction * 12

        st.markdown(
            f"""
            <div class="result-card">
                <p>YOUR ESTIMATED MONTHLY PREMIUM</p>
                <h1>{prediction:,.2f}</h1>
                <h2>Estimated Annualized Amount: {annual_estimate:,.2f}</h2>
                <p>
                    Your estimate was generated by the trained
                    Stacking Regressor model.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="summary-heading">📌 Your Prediction Summary</div>',
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)

        m1.metric("Monthly Estimate", f"{prediction:,.2f}")
        m2.metric("Annualized Estimate", f"{annual_estimate:,.2f}")
        m3.metric("Vehicle", vehicle_class)

        with st.expander("🔍 View all 44 model input features"):
            st.dataframe(input_df, use_container_width=True)

        st.caption(
            "Annualized estimate is calculated as monthly estimate × 12. "
            "It is not a separate annual policy quotation."
        )

    except Exception as e:
        st.error(f"Unable to generate prediction: {e}")

# =====================================================
# 8. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <h4 style="color:#ffffff;">🚘 AutoSure</h4>
    Machine Learning Based Car Insurance Premium Prediction
    <br><br>
    Built as a machine learning portfolio project.
    <br>
    Predictions are estimates and not actual insurance quotations.
</div>
""", unsafe_allow_html=True)
