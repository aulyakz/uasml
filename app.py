import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Klasifikasi Varietas Dry Bean",
    page_icon="🌱",
    layout="wide",
)


@st.cache_resource
def load_model_bundle(model_path: str = "dry_bean_svm_model.joblib"):
    return joblib.load(model_path)


bundle = load_model_bundle()
model = bundle["final_model"]
feature_columns = bundle["feature_columns"]
classes = bundle["classes"]
model_name = bundle.get("model_name", "SVM RBF")
f1_macro = bundle.get("f1_macro", 0.0)

PRESETS = {
    "Nilai Median Dataset": {
        "Area": 44652.0,
        "Perimeter": 794.94,
        "MajorAxisLength": 296.8993,
        "MinorAxisLength": 192.4225,
        "AspectRation": 1.5513,
        "Eccentricity": 0.7645,
        "ConvexArea": 45200.0,
        "EquivDiameter": 238.4113,
        "Extent": 0.7599,
        "Solidity": 0.9883,
        "roundness": 0.8831,
        "Compactness": 0.8012,
        "ShapeFactor1": 0.006647,
        "ShapeFactor2": 0.001694,
        "ShapeFactor3": 0.6421,
        "ShapeFactor4": 0.9964,
    },
    "Sampel Varietas SEKER": {
        "Area": 28395.0,
        "Perimeter": 610.291,
        "MajorAxisLength": 208.178117,
        "MinorAxisLength": 173.888747,
        "AspectRation": 1.197191,
        "Eccentricity": 0.549812,
        "ConvexArea": 28715.0,
        "EquivDiameter": 190.141097,
        "Extent": 0.763923,
        "Solidity": 0.988856,
        "roundness": 0.958027,
        "Compactness": 0.913358,
        "ShapeFactor1": 0.007332,
        "ShapeFactor2": 0.003147,
        "ShapeFactor3": 0.834222,
        "ShapeFactor4": 0.998724,
    },
    "Sampel Varietas BOMBAY": {
        "Area": 185000.0,
        "Perimeter": 1650.0,
        "MajorAxisLength": 620.0,
        "MinorAxisLength": 380.0,
        "AspectRation": 1.6316,
        "Eccentricity": 0.7902,
        "ConvexArea": 188000.0,
        "EquivDiameter": 485.34,
        "Extent": 0.7610,
        "Solidity": 0.9840,
        "roundness": 0.8538,
        "Compactness": 0.7828,
        "ShapeFactor1": 0.003351,
        "ShapeFactor2": 0.000776,
        "ShapeFactor3": 0.6128,
        "ShapeFactor4": 0.9951,
    },
}

with st.sidebar:
    st.header("Spesifikasi Model")
    st.metric("Algoritma Final", model_name)
    st.metric("F1-Score Macro", f"{f1_macro * 100:.2f}%")
    st.divider()
    st.subheader("Daftar Kelas Target")
    for cls_name in classes:
        st.markdown(f"- **{cls_name}**")

st.title("Sistem Klasifikasi Varietas Kacang Kering")
st.write(
    "Aplikasi prediksi jenis kacang kering berdasarkan 16 karakteristik "
    "morfologi menggunakan pipeline Support Vector Machine kernel RBF."
)

tab_single, tab_batch = st.tabs(["Prediksi Tunggal", "Prediksi Batch CSV"])

with tab_single:
    selected_preset = st.selectbox(
        "Isi otomatis nilai contoh untuk pengujian cepat:",
        options=list(PRESETS.keys()),
    )
    defaults = PRESETS[selected_preset]

    with st.form("single_prediction_form"):
        cols = st.columns(4)
        input_values = {}
        for idx, col_name in enumerate(feature_columns):
            with cols[idx % 4]:
                input_values[col_name] = st.number_input(
                    label=col_name,
                    value=float(defaults[col_name]),
                    format="%.6f",
                )

        submitted = st.form_submit_button(
            "Prediksi Varietas Kacang", type="primary", use_container_width=True
        )

    if submitted:
        input_df = pd.DataFrame([input_values])[feature_columns]
        prediction = model.predict(input_df)[0]
        st.success(f"Hasil Klasifikasi Varietas: **{prediction}**")

with tab_batch:
    st.write(
        "Unggah berkas CSV yang memuat 16 kolom fitur morfologi kacang kering "
        "untuk melakukan klasifikasi secara massal."
    )
    sample_template = pd.DataFrame([PRESETS["Nilai Median Dataset"]])[feature_columns]
    st.download_button(
        label="Unduh Template CSV 16 Fitur",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="template_dry_bean.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Pilih berkas CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            batch_df = pd.read_csv(uploaded_file, encoding="latin-1")

        batch_df.columns = [c.strip() for c in batch_df.columns]
        missing_cols = [c for c in feature_columns if c not in batch_df.columns]

        if missing_cols:
            st.error(f"Kolom fitur berikut tidak ditemukan: {', '.join(missing_cols)}")
        else:
            features_only = batch_df[feature_columns].apply(
                pd.to_numeric, errors="coerce"
            )
            predictions = model.predict(features_only)

            result_df = batch_df.copy()
            result_df["Predicted_Class"] = predictions

            st.subheader("Ringkasan Distribusi Hasil Prediksi")
            summary_counts = (
                result_df["Predicted_Class"]
                .value_counts()
                .rename_axis("Varietas")
                .reset_index(name="Jumlah Sampel")
            )
            col_chart, col_table = st.columns([2, 1])
            with col_chart:
                st.bar_chart(summary_counts.set_index("Varietas"))
            with col_table:
                st.dataframe(summary_counts, use_container_width=True, hide_index=True)

            st.subheader("Pratinjau Data Hasil Prediksi")
            st.dataframe(result_df.head(50), use_container_width=True)

            st.download_button(
                label="Unduh Hasil Prediksi CSV",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_dry_bean.csv",
                mime="text/csv",
                type="primary",
            )