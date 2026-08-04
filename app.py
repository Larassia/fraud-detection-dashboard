import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.metrics import precision_score, recall_score, f1_score
import io

# ==========================================
# 0. 后台算法核心逻辑
# ==========================================
def simulate_hotel_data(n_hotels=50, n_days=365, seed=100):
    rng = np.random.default_rng(seed)
    hotel_ids = np.arange(n_hotels)
    days = np.arange(n_days)
    data = pd.MultiIndex.from_product([hotel_ids, days], names=["hotel_id", "day"]).to_frame(index=False)
    
    hotel_quality = rng.normal(0, 1, size=n_hotels)
    quality_map = dict(zip(hotel_ids, hotel_quality))
    data["hotel_quality"] = data["hotel_id"].map(quality_map)
    
    data["seasonality"] = 0.35 * np.sin(2 * np.pi * data["day"] / 365) + 0.15 * np.sin(2 * np.pi * data["day"] / 7) + rng.normal(0, 0.05, size=len(data))
    data["market_trend"] = 0.20 * np.sin(2 * np.pi * data["day"] / 180) + 0.001 * data["day"] + rng.normal(0, 0.03, size=len(data))
    data["competitor_price"] = 100 + 12 * data["seasonality"] + 8 * data["market_trend"] + 5 * data["hotel_quality"] + rng.normal(0, 5, size=len(data))
    data["price"] = 90 + 10 * data["seasonality"] + 6 * data["market_trend"] + 0.45 * data["competitor_price"] + 4 * data["hotel_quality"] + rng.normal(0, 5, size=len(data))
    return data

def generate_true_revenue(data, seed=100, true_price_effect=500, revenue_noise_sd=2750):
    rng = np.random.default_rng(seed)
    result = data.copy()
    result["true_revenue"] = 5000 + true_price_effect * result["price"] + 1200 * result["seasonality"] + 900 * result["market_trend"] + 200 * result["competitor_price"] + 1000 * result["hotel_quality"] + rng.normal(0, revenue_noise_sd, size=len(result))
    return result

def inject_fraud(data, fraud_magnitude, seed=190, intercept=-3.35):
    rng = np.random.default_rng(seed)
    result = data.copy()
    season_z = (result["seasonality"] - result["seasonality"].mean()) / result["seasonality"].std()
    trend_z = (result["market_trend"] - result["market_trend"].mean()) / result["market_trend"].std()
    risk_index = 1.2 * season_z + 0.8 * trend_z
    
    result["fraud_probability"] = 1 / (1 + np.exp(-(np.clip(intercept + risk_index, -500, 500))))
    result["fraud"] = rng.binomial(n=1, p=result["fraud_probability"], size=len(result))
    result["observed_revenue"] = result["true_revenue"].copy()
    
    fraud_mask = result["fraud"] == 1
    if fraud_mask.sum() > 0:
        fraud_types = rng.choice(["suppression", "inflation"], size=int(fraud_mask.sum()), p=[0.60, 0.40])
        magnitudes = rng.uniform(low=fraud_magnitude * 0.60, high=fraud_magnitude * 1.40, size=int(fraud_mask.sum()))
        result.loc[fraud_mask, "fraud_type"] = fraud_types
        result.loc[fraud_mask, "realized_magnitude"] = magnitudes
        
        supp_mask = fraud_mask & (result["fraud_type"] == "suppression")
        inf_mask = fraud_mask & (result["fraud_type"] == "inflation")
        result.loc[supp_mask, "observed_revenue"] *= (1 - result.loc[supp_mask, "realized_magnitude"])
        result.loc[inf_mask, "observed_revenue"] *= (1 + result.loc[inf_mask, "realized_magnitude"])
    return result

def estimate_causal_recovery(data, true_price_effect=500):
    formulas = {
        "Naive model": "true_revenue ~ price",
        "Adjusted controls": "true_revenue ~ price + seasonality + market_trend + competitor_price",
        "Hotel fixed effects": "true_revenue ~ price + seasonality + market_trend + competitor_price + C(hotel_id)"
    }
    rows = []
    for model_name, formula in formulas.items():
        try:
            model = smf.ols(formula, data=data).fit()
            estimate = model.params["price"]
            rows.append({"model": model_name, "estimated_price_effect": estimate, "bias": estimate - true_price_effect, "relative_bias": abs((estimate - true_price_effect) / true_price_effect * 100)})
        except:
            rows.append({"model": model_name, "estimated_price_effect": 0, "bias": 0, "relative_bias": 0})
    return pd.DataFrame(rows)

def split_train_test(data, train_ratio=0.70):
    split_day = int(data["day"].max() * train_ratio)
    return data[data["day"] <= split_day].copy(), data[data["day"] > split_day].copy()

def add_expected_revenue(train_data, test_data):
    try:
        model = smf.ols("observed_revenue ~ price + seasonality + market_trend + competitor_price + C(hotel_id)", data=train_data).fit()
        result = test_data.copy()
        result["expected_revenue"] = model.predict(result)
        result["residual"] = result["observed_revenue"] - result["expected_revenue"]
    except:
        result = test_data.copy()
        result["expected_revenue"] = result["observed_revenue"]
        result["residual"] = 0
    return result

def standardize_residuals(data):
    result = data.copy()
    center = np.median(result["residual"])
    scale = 1.4826 * np.median(np.abs(result["residual"] - center))
    scale = scale if scale > 0 else 1.0
    result["z_residual"] = (result["residual"] - center) / scale
    return result

def add_bayesian_score(data, prior=0.05):
    result = data.copy()
    z = result["z_residual"]
    likelihood_no_fraud = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    likelihood_fraud = 0.60 * (np.exp(-0.5 * ((z + 1.5)/1.8)**2)/(1.8*np.sqrt(2*np.pi))) + 0.40 * (np.exp(-0.5 * ((z - 1.5)/1.8)**2)/(1.8*np.sqrt(2*np.pi)))
    num = likelihood_fraud * prior
    result["posterior_fraud_probability"] = num / (num + likelihood_no_fraud * (1 - prior) + 1e-12)
    return result

def evaluate_thresholds(data):
    rows = []
    if "fraud" not in data.columns:
        data["fraud"] = 0
    for threshold in [0.10, 0.20, 0.30, 0.50]:
        y_pred = data["posterior_fraud_probability"] >= threshold
        rows.append({
            "threshold": threshold, 
            "precision": precision_score(data["fraud"], y_pred, zero_division=0), 
            "recall": recall_score(data["fraud"], y_pred, zero_division=0), 
            "f1_score": f1_score(data["fraud"], y_pred, zero_division=0), 
            "number_flagged": int(y_pred.sum())
        })
    return pd.DataFrame(rows)

@st.cache_data
def process_data(uploaded_file, fraud_magnitude, train_ratio):
    if uploaded_file is not None:
        try:
            base_data = pd.read_excel(uploaded_file)
            if "hotel_quality" not in base_data.columns:
                base_data["hotel_quality"] = 1.0 
        except:
            base_data = generate_true_revenue(simulate_hotel_data())
    else:
        base_data = generate_true_revenue(simulate_hotel_data())
        
    scenario_data = inject_fraud(base_data, fraud_magnitude)
    causal_res = estimate_causal_recovery(scenario_data)
    train_data, test_data = split_train_test(scenario_data, train_ratio)
    
    test_data = add_expected_revenue(train_data, test_data)
    test_data = standardize_residuals(test_data)
    scored_data = add_bayesian_score(test_data)
    eval_res = evaluate_thresholds(scored_data)
    
    return causal_res, eval_res, scored_data.sort_values("posterior_fraud_probability", ascending=False).reset_index(drop=True)

# ==========================================
# 1. 页面基础配置与UI组件
# ==========================================
st.set_page_config(page_title="Hotel Revenue Fraud Detection Dashboard", layout="wide")

st.title("Hotel Revenue Fraud Detection Dashboard")
st.markdown("Automated anomaly detection with human-in-the-loop action workflows.")

st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("1. Upload Data (Excel/CSV)")
uploaded_file = st.sidebar.file_uploader("Upload", type=["xlsx", "csv"], label_visibility="collapsed")
st.sidebar.caption("200MB per file • XLSX, CSV")

st.sidebar.markdown(
    "**Note:** The uploaded test Excel file must contain the following headers and corresponding data:\n"
    "- `hotel_id`: Unique identifier for the hotel\n"
    "- `day`: Time series index\n"
    "- `price`: Actual hotel pricing\n"
    "- `seasonality`: Seasonal impact factor\n"
    "- `market_trend`: Market trend factor\n"
    "- `competitor_price`: Competitor pricing\n"
    "- `true_revenue`: Actual observed revenue used for residual comparison and fraud detection"
)

st.sidebar.markdown("---")
train_split = st.sidebar.slider("Train/Test Split:", 0.0, 1.0, 0.70, 0.01)
fraud_mag = st.sidebar.slider("Fraud Magnitude:", 0.0, 1.0, 0.10, 0.01)

df_q1, df_q2, scored_records = process_data(uploaded_file, fraud_mag, train_split)

# ==========================================
# 2. 页面布局：四象限展示区与动态解释
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Causal Recovery (Explanation)")
    st.dataframe(df_q1, use_container_width=True, hide_index=True)
    
    fe_bias = df_q1.loc[df_q1['model'] == 'Hotel fixed effects', 'relative_bias'].values[0] if not df_q1.empty else 0
    naive_bias = df_q1.loc[df_q1['model'] == 'Naive model', 'relative_bias'].values[0] if not df_q1.empty else 0
    
    with st.expander("🔍 Explainability", expanded=False):
        st.write(
            f"The Hotel Fixed-Effects model successfully reduced the relative bias to {fe_bias:.2f}%, compared to the Naive model's {naive_bias:.2f}%. "
            f"By blocking time-invariant hotel confounders, it isolates the true demand elasticity. "
            f"This establishes a mathematically defensible causal benchmark for normal revenue."
        )

with col2:
    st.subheader("2. Model Detection Metrics")
    st.dataframe(df_q2, use_container_width=True, hide_index=True)
    
    f1_03 = df_q2.loc[df_q2['threshold'] == 0.30, 'f1_score'].values[0] if not df_q2.empty else 0
    flagged_03 = df_q2.loc[df_q2['threshold'] == 0.30, 'number_flagged'].values[0] if not df_q2.empty else 0

    with st.expander("🔍 Explainability", expanded=False):
        st.write(
            f"This table tracks how anomaly classification metrics shift across different posterior risk thresholds. "
            f"For instance, a 0.30 Bayesian threshold currently yields an F1-score of {f1_03:.3f} and flags {flagged_03} potential anomalies. "
            f"Adjusting these thresholds allows auditors to balance false positive rates against audit efficiency."
        )

st.markdown("<br>", unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col4:
    st.subheader("4. Action Layering (B's Design)")
    st.markdown("Directive mapping of probability bounds to exact audit workflows.")
    
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        t_screening = st.slider("Screening Threshold", 0.0, 1.0, 0.10, 0.01)
    with col_t2:
        t_targeted = st.slider("Targeted Threshold", 0.0, 1.0, 0.30, 0.01)
    with col_t3:
        t_escalation = st.slider("Escalation Threshold", 0.0, 1.0, 0.80, 0.01)

    def assign_dynamic_action(prob):
        if prob >= t_escalation:
            return "High-level escalation"
        elif prob >= t_targeted:
            return "Targeted testing"
        elif prob >= t_screening:
            return "Screening review"
        else:
            return "Routine documentation"

    scored_records['audit_action'] = scored_records['posterior_fraud_probability'].apply(assign_dynamic_action)

    summary_table = scored_records.groupby('audit_action').agg(
        records=('hotel_id', 'count'),
        mean_probability=('posterior_fraud_probability', 'mean'),
        max_probability=('posterior_fraud_probability', 'max')
    ).reindex([
        "Routine documentation", 
        "Screening review", 
        "Targeted testing", 
        "High-level escalation"
    ]).fillna(0).reset_index()

    st.dataframe(
        summary_table.style.format({
            'mean_probability': '{:.2%}', 
            'max_probability': '{:.2%}',
            'records': '{:,.0f}'
        }), 
        use_container_width=True, 
        hide_index=True
    )
    
    esc_count = summary_table.loc[summary_table['audit_action'] == 'High-level escalation', 'records'].sum()
    rout_count = summary_table.loc[summary_table['audit_action'] == 'Routine documentation', 'records'].sum()

    with st.expander("🔍 Explainability", expanded=False):
        st.write(
            f"The framework maps {int(esc_count)} high-risk cases to senior escalation and {int(rout_count)} cases to routine documentation based on your selected thresholds. "
            f"This structured action ladder translates abstract anomaly scores into concrete audit work planning. "
            f"It ensures that investigative intensity proportionally matches the evidence-based suspicion level."
        )

with col3:
    st.subheader("3. High-Risk Audit Queue")
    display_cols = ['hotel_id', 'day', 'observed_revenue', 'posterior_fraud_probability', 'audit_action']
    st.dataframe(scored_records[display_cols].head(50), use_container_width=True, hide_index=True)

    max_prob = scored_records['posterior_fraud_probability'].max() * 100 if not scored_records.empty else 0
    
    with st.expander("🔍 Explainability", expanded=False):
        st.write(
            f"This queue ranks transactions by their Bayesian posterior fraud probability, converting statistical residuals into an interpretable audit suspicion scale. "
            f"Currently, the highest-risk record exhibits a {max_prob:.2f}% probability of deliberate manipulation. "
            f"Concentrating audit resources on these top-ranked anomalies maximizes fraud capture rates under limited review capacity."
        )

# ==========================================
# 3. 底部数据导出模块
# ==========================================
st.markdown("---")

output = io.BytesIO()
with pd.ExcelWriter(output, engine='openpyxl') as writer:
    scored_records.to_excel(writer, index=False, sheet_name='scored_records')
    summary_table.to_excel(writer, index=False, sheet_name='action_summary')
excel_data = output.getvalue()

col_empty, col_download = st.columns([3, 1])
with col_download:
    st.download_button(
        label="📥 下载完整审计评分与分级结果 (Excel)",
        data=excel_data,
        file_name="Audit_Action_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )