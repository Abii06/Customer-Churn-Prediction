import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import plotly.express as px
import plotly.graph_objects as go

# -------------------
# CONFIG
# -------------------
st.set_page_config(page_title="Churn Dashboard", layout="wide")
st.title("📊 AI-Powered Customer Churn System")

# -------------------
# SESSION STATE
# -------------------
if "data" not in st.session_state:
    st.session_state.data = None

# -------------------
# LOAD MODEL
# -------------------
model = pickle.load(open("model.pkl", "rb"))

with open("features.json") as f:
    features = json.load(f)

# -------------------
# LOAD DATA
# -------------------
df = pd.read_csv("churn.csv")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.fillna(df["TotalCharges"].median(), inplace=True)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}

df["Contract"] = df["Contract"].map(contract_map)
df["InternetService"] = df["InternetService"].map(internet_map)

# -------------------
# TABS
# -------------------
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔮 Predict", "📂 Bulk"])

# =========================
# 📊 DASHBOARD
# =========================
with tab1:

    st.header("📊 Executive Dashboard")

    if st.session_state.data is not None:
        data = st.session_state.data
        st.success("📂 Using uploaded dataset")
    else:
        data = df
        st.info("Using default dataset")

    target = "Prediction" if "Prediction" in data else "Churn"

    # KPI
    col1, col2, col3, col4 = st.columns(4)

    total = len(data)
    churn_rate = data[target].mean() * 100
    high_risk = data["Probability"].gt(0.7).sum() if "Probability" in data else 0
    revenue_risk = (data["MonthlyCharges"] * data[target]).sum()

    col1.metric("👥 Customers", total)
    col2.metric("📉 Churn Rate", f"{churn_rate:.2f}%")
    col3.metric("🔴 High Risk", high_risk)
    col4.metric("💰 Revenue at Risk", f"{revenue_risk:.0f}")

    st.divider()

    # ROW 1
    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.pie(data, names=target, title="Customer Distribution"),
        use_container_width=True
    )

    col2.plotly_chart(
        px.histogram(data, x="tenure", color=target,
                     title="Tenure Distribution"),
        use_container_width=True
    )

    # ROW 2
    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.histogram(data, x="Contract", color=target, barmode="group",
                     title="Contract vs Churn"),
        use_container_width=True
    )

    col2.plotly_chart(
        px.box(data, x=target, y="MonthlyCharges",
               title="Monthly Charges vs Churn"),
        use_container_width=True
    )

    # ROW 3
    col1, col2 = st.columns(2)

    col1.plotly_chart(
        px.histogram(data, x="InternetService", color=target, barmode="group",
                     title="Internet Service vs Churn"),
        use_container_width=True
    )

    # Tenure Group
    data["Tenure Group"] = pd.cut(
        data["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1 yr", "1-2 yr", "2-4 yr", "4-6 yr"]
    )

    col2.plotly_chart(
        px.histogram(data, x="Tenure Group", color=target, barmode="group",
                     title="Tenure Group vs Churn"),
        use_container_width=True
    )

    # EXTRA (only after bulk)
    if "Probability" in data:

        st.subheader("📌 Risk Analysis")

        col1, col2 = st.columns(2)

        col1.plotly_chart(
            px.histogram(data, x="Risk Level", color="Risk Level",
                         title="Risk Segmentation"),
            use_container_width=True
        )

        col2.plotly_chart(
            px.box(data, x="Risk Level", y="MonthlyCharges",
                   title="Revenue at Risk"),
            use_container_width=True
        )

        st.subheader("🔝 Top 10 High Risk Customers")

        top = data.sort_values(by="Probability", ascending=False).head(10)
        st.dataframe(top, use_container_width=True)

# =========================
# 🔮 PREDICT
# =========================
with tab2:

    st.header("🔮 Predict Customer Churn")

    col1, col2, col3 = st.columns(3)

    tenure = col1.slider("Tenure", 0, 72)
    monthly = col2.number_input("Monthly Charges")
    total = col3.number_input("Total Charges")

    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet", ["DSL", "Fiber optic", "No"])

    contract_val = contract_map[contract]
    internet_val = internet_map[internet]

    if st.button("🚀 Predict"):

        input_data = np.array(
            [tenure, monthly, total, contract_val, internet_val]
        ).reshape(1, -1)

        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        col1, col2 = st.columns(2)

        col1.metric("📊 Probability", f"{prob:.2f}")

        if pred == 1:
            col2.error("🔴 High Risk")
        else:
            col2.success("🟢 Low Risk")

        # Gauge
        st.plotly_chart(go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Churn Risk %"},
            gauge={'axis': {'range': [0, 100]}}
        )), use_container_width=True)

        # SHAP
        st.subheader("📌 Feature Impact (SHAP)")

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)

        if isinstance(shap_values, list):
            values = shap_values[1][0]
        else:
            values = shap_values[0]

        values = np.array(values).reshape(-1)

        shap_df = pd.DataFrame({
            "Feature": features,
            "Impact": values[:len(features)]
        }).sort_values(by="Impact", key=abs, ascending=False)

        st.plotly_chart(
            px.bar(shap_df, x="Impact", y="Feature",
                   orientation="h", title="Feature Impact"),
            use_container_width=True
        )

        # OFFLINE AI
        st.subheader("🤖 AI Explanation")

        top_features = shap_df.head(3)

        reasons = []
        actions = []

        for _, row in top_features.iterrows():
            f = row["Feature"]
            imp = row["Impact"]

            if f == "MonthlyCharges":
                if imp > 0:
                    reasons.append("💸 High monthly charges increase churn risk")
                    actions.append("Offer discounts or flexible pricing")
            elif f == "tenure":
                if imp > 0:
                    reasons.append("🆕 New customer → higher churn risk")
                    actions.append("Improve onboarding")
            elif f == "Contract":
                if imp > 0:
                    reasons.append("📉 Month-to-month contract increases churn")
                    actions.append("Promote long-term plans")

        st.markdown("### 🔍 Key Reasons")
        for r in reasons:
            st.write(r)

        st.markdown("### 🛠 Recommendations")
        for a in actions:
            st.write("✔️ " + a)

# =========================
# 📂 BULK
# =========================
with tab3:

    st.header("📂 Bulk Prediction + AI")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:

        data = pd.read_csv(file)

        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data.fillna(data["TotalCharges"].median(), inplace=True)

        data["Contract"] = data["Contract"].map(contract_map)
        data["InternetService"] = data["InternetService"].map(internet_map)

        X_input = data[features]

        data["Prediction"] = model.predict(X_input)
        data["Probability"] = model.predict_proba(X_input)[:, 1]

        data["Risk Level"] = pd.cut(
            data["Probability"],
            bins=[0, 0.4, 0.7, 1],
            labels=["Low", "Medium", "High"]
        ).astype(str)

        def recommend(row):
            rec = []
            if row["Probability"] > 0.7:
                rec.append("Offer discount")
            if row["Contract"] == 0:
                rec.append("Long-term plan")
            if row["tenure"] < 12:
                rec.append("Improve onboarding")
            if row["MonthlyCharges"] > 80:
                rec.append("Adjust pricing")
            return ", ".join(rec) if rec else "Stable"

        data["AI Recommendation"] = data.apply(recommend, axis=1)

        st.session_state.data = data

        st.success("✅ Dataset Processed & Dashboard Updated")

        st.subheader("📊 Full Dataset")
        st.dataframe(data, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Customers", len(data))
        col2.metric("High Risk", (data["Probability"] > 0.7).sum())
        col3.metric("Avg Risk", f"{data['Probability'].mean():.2f}")

        csv = data.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download Results", csv, "predictions.csv")