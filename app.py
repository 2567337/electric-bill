from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.model import load_data, train_model, predict_bill

st.set_page_config(
    page_title="Electricity Bill Predictor",
    page_icon="⚡",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "electricity_data.csv"

st.title("⚡ Electricity Bill Prediction")
st.caption("A simple Linear Regression app built from the uploaded Google Colab notebook.")

df = load_data(DATA_PATH)
model, X_train, X_test, y_train, y_test, metrics = train_model(df)

st.info(
    "This app uses the same 20-row Units/Bill sample dataset and "
    "LinearRegression workflow from your notebook. The sample values are illustrative; "
    "they are not an official electricity tariff."
)

left, right = st.columns([1, 1])

with left:
    st.subheader("Predict your bill")
    units = st.number_input(
        "Electricity consumption (units)",
        min_value=0.0,
        max_value=2000.0,
        value=250.0,
        step=10.0,
        help="Enter the number of electricity units consumed.",
    )
    if st.button("Predict bill", type="primary", use_container_width=True):
        estimate = predict_bill(model, units)
        st.metric("Estimated electricity bill", f"₹{estimate:,.2f}")
        st.caption(
            "Estimate from the fitted linear regression model. Actual bills may differ "
            "because real tariffs can include slabs, fixed charges, taxes and subsidies."
        )

with right:
    st.subheader("Model performance")
    m1, m2 = st.columns(2)
    m1.metric("R² score", f"{metrics['r2']:.3f}")
    m2.metric("Mean squared error", f"{metrics['mse']:,.2f}")
    st.caption("Metrics are calculated on the 20% test split (random_state=42).")

st.divider()

tab1, tab2, tab3 = st.tabs(["Dataset", "Visualization", "Model details"])

with tab1:
    st.subheader("Electricity dataset")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="electricity_data.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Units vs Bill")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(df["Units"], df["Bill"], label="Actual sample data")
    x_line = pd.DataFrame({"Units": sorted(df["Units"].tolist())})
    ax.plot(x_line["Units"], model.predict(x_line), label="Linear regression")
    ax.set_xlabel("Units")
    ax.set_ylabel("Bill (₹)")
    ax.set_title("Electricity units vs bill")
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with tab3:
    st.subheader("How the notebook workflow is used")
    st.markdown(
        """
        1. Read the `Units` and `Bill` dataset.
        2. Use `Units` as the input feature (**X**).
        3. Use `Bill` as the target (**y**).
        4. Split data into 80% training and 20% testing (`random_state=42`).
        5. Fit `LinearRegression` on the training data.
        6. Evaluate test predictions with mean squared error and R².
        7. Use the trained model to estimate a bill for entered units.
        """
    )
    st.write(f"Training rows: **{len(X_train)}**")
    st.write(f"Testing rows: **{len(X_test)}**")
    st.write("Learned coefficient:", float(model.coef_[0]))
    st.write("Learned intercept:", float(model.intercept_))
    st.code("Predicted Bill = (coefficient × Units) + intercept", language="text")

st.caption("Built with Python, pandas, scikit-learn, Matplotlib and Streamlit.")
