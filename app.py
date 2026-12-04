import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Varietas Kacang Kering",
    page_icon="🫘",
    layout="wide",
)

@st.cache_resource
def load_model():
    return joblib.load("dry_bean_svm_model.joblib")

bundle = load_model()
model = bundle["final_model"]
feature_columns = bundle["feature_columns"]
model_name = bundle.get("model_name", "SVM RBF")
f1_macro = bundle.get("f1_macro", 0.0)

st.title("🫘 Klasifikasi Varietas Kacang Kering (Dry Bean)")
st.markdown(
    f"Model aktif: **{model_name}** ({bundle.get('selected_version', 'Final')}) "
    f"| **F1 Macro Testing:** `{f1_macro * 100:.2f}%`"
)

# Nilai default diambil dari median dataset Dry Bean di notebook Anda
default_values = {
    "Area": 44652.0,
    "Perimeter": 794.94,
    "MajorAxisLength": 296.90,
    "MinorAxisLength": 192.42,
    "AspectRation": 1.55,
    "Eccentricity": 0.76,
    "ConvexArea": 45200.0,
    "EquivDiameter": 238.41,
    "Extent": 0.76,
    "Solidity": 0.988,
    "roundness": 0.883,
    "Compactness": 0.801,
    "ShapeFactor1": 0.0066,
    "ShapeFactor2": 0.0017,
    "ShapeFactor3": 0.642,
    "ShapeFactor4": 0.996,
}

st.subheader("Masukkan 16 Fitur Fisik Kacang")

with st.form("prediction_form"):
    cols = st.columns(4)
    input_data = {}

    for idx, col_name in enumerate(feature_columns):
        with cols[idx % 4]:
            input_data[col_name] = st.number_input(
                label=col_name,
                value=float(default_values.get(col_name, 0.0)),
                format="%.6f",
            )

    submitted = st.form_submit_button("Prediksi Varietas", type="primary")

if submitted:
    input_df = pd.DataFrame([input_data])[feature_columns]
    prediction = model.predict(input_df)[0]
    st.success(f"Hasil Prediksi Varietas Kacang: **{prediction}**")
    with st.expander("Lihat Data Input"):
        st.dataframe(input_df)