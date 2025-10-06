import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from prophet import Prophet
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 🔹 PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Analytics & Forecast Dashboard",
    layout="wide",
    page_icon="📊"
)

st.title("📊 Machine Learning & Forecast Dashboard")
st.markdown("This app displays predictions, Prophet forecasts, and summary analytics.")

# -----------------------------
# 🔹 FILE UPLOAD
# -----------------------------
uploaded_file = st.file_uploader("Upload your CSV or Excel dataset", type=["csv", "xlsx"])

if uploaded_file:
    # Load data
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()

    st.success("✅ File uploaded successfully!")
    st.subheader("📋 Preview of Dataset")
    st.dataframe(df.head())

    # -----------------------------
    # 🔹 BASIC SUMMARY
    # -----------------------------
    st.markdown("### 🧮 Summary Metrics")
    st.write(df.describe(include="all"))

    # -----------------------------
    # 🔹 MACHINE LEARNING SECTION
    # -----------------------------
    st.markdown("---")
    st.header("🤖 Machine Learning Predictions")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(numeric_cols) >= 2:
        target_col = st.selectbox("Select Target Variable", options=numeric_cols)
        feature_cols = st.multiselect(
            "Select Feature Columns",
            [col for col in numeric_cols if col != target_col],
            default=[col for col in numeric_cols if col != target_col]
        )

        if st.button("Train Model"):
            X = df[feature_cols]
            y = df[target_col]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model = LogisticRegression(max_iter=2000)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            st.metric("Model Accuracy", f"{acc:.2%}")
            st.text("Classification Report:")
            st.text(classification_report(y_test, y_pred))

            fig = px.scatter(x=y_test, y=y_pred, title="Actual vs Predicted")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Please upload a dataset with at least two numeric columns.")

    # -----------------------------
    # 🔹 PROPHET FORECAST SECTION
    # -----------------------------
    st.markdown("---")
    st.header("📈 Time Series Forecasting with Prophet")

    date_col = st.selectbox("Select Date Column", options=df.columns)
    value_col = st.selectbox("Select Value Column", options=numeric_cols)

    if st.button("Generate Forecast"):
        forecast_df = df[[date_col, value_col]].rename(columns={date_col: "ds", value_col: "y"})
        model = Prophet()
        model.fit(forecast_df)

        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)

        st.subheader("🔮 Forecast Results")
        fig1 = model.plot(forecast)
        st.pyplot(fig1)

        fig2 = model.plot_components(forecast)
        st.pyplot(fig2)

        st.write("Forecast Data:")
        st.dataframe(forecast.tail(10))

    # -----------------------------
    # 🔹 CORRELATION HEATMAP
    # -----------------------------
    st.markdown("---")
    st.header("📊 Correlation Heatmap")

    if len(numeric_cols) > 1:
        fig, ax = plt.subplots(figsize=(10, 5))
        corr = df[numeric_cols].corr()
        im = ax.imshow(corr, cmap="coolwarm", interpolation="nearest")
        plt.colorbar(im)
        ax.set_xticks(np.arange(len(numeric_cols)))
        ax.set_yticks(np.arange(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha="right")
        ax.set_yticklabels(numeric_cols)
        st.pyplot(fig)

else:
    st.info("👆 Please upload a dataset to begin.")


