import streamlit as st
import pandas as pd
from src.infer import load_bundle, predict_df

st.title("California Housing — Random Forest Regressor")

model, feature_names = load_bundle()

st.subheader("Expected feature columns")
st.code(", ".join(feature_names), language="text")

uploaded = st.file_uploader("Upload CSV with the above columns", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
    try:
        preds = predict_df(df, model, feature_names)
        out = df.copy()
        out["predicted_price_$"] = preds * 100000.0  # target units are in 100k
        st.success("Inference complete.")
        st.dataframe(out.head(20))
        st.download_button("Download predictions CSV", out.to_csv(
            index=False), "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Column mismatch or data issue: {e}")
