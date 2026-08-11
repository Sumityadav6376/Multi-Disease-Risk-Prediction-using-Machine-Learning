"""
Multi-Disease Risk Predictor — Streamlit App
==============================================
Loads the three deployment bundles produced by analysis.py (models/*.pkl) and
lets the user pick a disease, enter raw values, and get a predicted risk
probability. Feature engineering at inference time mirrors analysis.py exactly,
and each bundle's stored column lists (numeric_cols / passthrough_categorical_cols
/ onehot_cols / feature_list) drive preprocessing — so the app never has to
guess which features survived chi-square/VIF filtering during training.

Run:
    streamlit run app.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

MODELS_DIR = "models"


def sanitize_feature_names(columns):
    """Must exactly mirror analysis.py's sanitize_feature_names. Column names
    from OneHotEncoder can contain '<', '>', '[', ']' (e.g. from age_group
    bins like '<30'), which XGBoost rejects -- so training sanitizes them
    before fitting. We have to apply the same sanitization here before
    reindexing to bundle['feature_list'], or the names won't match what the
    model was actually fit on."""
    return (
        pd.Index(columns)
        .astype(str)
        .str.replace("[", "_", regex=False)
        .str.replace("]", "_", regex=False)
        .str.replace("<", "lt_", regex=False)
        .str.replace(">", "gt_", regex=False)
    )

st.set_page_config(page_title="Multi-Disease Risk Predictor", page_icon="🩺", layout="centered")


# ----------------------------------------------------------------------
# Feature engineering — must exactly match analysis.py
# ----------------------------------------------------------------------

def engineer_diabetes_features(df):
    df = df.copy()
    df["BMI_category"] = pd.cut(
        df["BMI"], bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    ).astype(str)
    df["BP_Chol_combo"] = ((df["HighBP"] == 1) & (df["HighChol"] == 1)).astype(int)
    df["PoorHealth_combo"] = ((df["GenHlth"] >= 4) & (df["PhysHlth"] >= 15)).astype(int)
    df["LifestyleRisk"] = (
        df["Smoker"] + df["HvyAlcoholConsump"] +
        (1 - df["PhysActivity"]) + (1 - df["Fruits"]) + (1 - df["Veggies"])
    )
    return df


def engineer_heart_features(df):
    df = df.copy()
    df["hr_reserve"] = (220 - df["age"]) - df["thalach"]
    df["chol_category"] = pd.cut(
        df["chol"], bins=[0, 200, 240, 1000], labels=["Normal", "Borderline", "High"]
    ).astype(str)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 40, 50, 60, 100], labels=["<40", "40-50", "50-60", "60+"]
    ).astype(str)
    df["exercise_stress_combo"] = ((df["exang"] == 1) & (df["oldpeak"] >= 1.0)).astype(int)
    return df


def engineer_stroke_features(df):
    df = df.copy()
    df["bmi_category"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 100],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    ).astype(str)
    df["glucose_category"] = pd.cut(
        df["avg_glucose_level"], bins=[0, 100, 126, 500],
        labels=["Normal", "Prediabetic", "Diabetic"],
    ).astype(str)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 30, 45, 60, 75, 120],
        labels=["<30", "30-45", "45-60", "60-75", "75+"],
    ).astype(str)
    df["vascular_risk_combo"] = ((df["hypertension"] == 1) & (df["heart_disease"] == 1)).astype(int)
    return df


ENGINEER_FNS = {
    "Diabetes": engineer_diabetes_features,
    "Heart Disease": engineer_heart_features,
    "Stroke": engineer_stroke_features,
}


# ----------------------------------------------------------------------
# Bundle loading + generic preprocessing/prediction
# ----------------------------------------------------------------------

@st.cache_resource
def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_risk(bundle, raw_row_df, disease_name):
    """Applies the same numeric/passthrough/one-hot -> scale -> model pipeline
    used during training, using only the columns the bundle actually kept."""
    engineered = ENGINEER_FNS[disease_name](raw_row_df)

    numeric_part = engineered[bundle["numeric_cols"]]
    passthrough_part = engineered[bundle["passthrough_categorical_cols"]]

    if bundle["onehot_cols"]:
        ohe_arr = bundle["onehot_encoder"].transform(engineered[bundle["onehot_cols"]])
        ohe_df = pd.DataFrame(
            ohe_arr,
            columns=bundle["onehot_encoder"].get_feature_names_out(bundle["onehot_cols"]),
            index=engineered.index,
        )
    else:
        ohe_df = pd.DataFrame(index=engineered.index)

    X = pd.concat([numeric_part, passthrough_part, ohe_df], axis=1)
    X.columns = sanitize_feature_names(X.columns)  # match training-time column names
    X = X.reindex(columns=bundle["feature_list"], fill_value=0)  # exact training column order

    X_scaled = pd.DataFrame(bundle["scaler"].transform(X), columns=X.columns, index=X.index)
    proba = bundle["model"].predict_proba(X_scaled)[:, 1][0]
    return float(proba)


def risk_label(proba):
    if proba < 0.25:
        return "Low", "🟢"
    elif proba < 0.5:
        return "Moderate", "🟡"
    elif proba < 0.75:
        return "High", "🟠"
    else:
        return "Very High", "🔴"


def show_result(proba, disease_name, best_model_name):
    level, emoji = risk_label(proba)
    st.metric(f"Predicted {disease_name} risk", f"{proba * 100:.1f}%", label_visibility="visible")
    st.progress(min(max(proba, 0.0), 1.0))
    st.markdown(f"### {emoji} Risk level: **{level}**")
    st.caption(f"Model: {best_model_name} · This is a statistical estimate, not a medical diagnosis. "
               f"Please consult a healthcare professional for medical advice.")


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------

st.title("🩺 Multi-Disease Risk Predictor")
st.write("Estimate risk for **Diabetes**, **Heart Disease**, or **Stroke** from health indicators.")

disease = st.sidebar.selectbox("Choose a disease", ["Diabetes", "Heart Disease", "Stroke"])

bundle_paths = {
    "Diabetes": f"{MODELS_DIR}/diabetes_bundle.pkl",
    "Heart Disease": f"{MODELS_DIR}/heart_bundle.pkl",
    "Stroke": f"{MODELS_DIR}/stroke_bundle.pkl",
}
bundle_path = bundle_paths[disease]

if not os.path.exists(bundle_path):
    st.error(
        f"Couldn't find `{bundle_path}`. Run `python analysis.py` first "
        f"(with the CSVs in `./data/`) to train the models and create the bundles."
    )
    st.stop()

bundle = load_bundle(bundle_path)
st.sidebar.info(f"Model: **{bundle['model_name']}**\n\n{len(bundle['feature_list'])} features used")

st.divider()

# ---------------- Diabetes form ----------------
if disease == "Diabetes":
    st.subheader("Diabetes risk — health indicators")
    col1, col2 = st.columns(2)
    with col1:
        HighBP = st.selectbox("High blood pressure?", ["No", "Yes"])
        HighChol = st.selectbox("High cholesterol?", ["No", "Yes"])
        CholCheck = st.selectbox("Cholesterol checked in last 5 yrs?", ["No", "Yes"])
        BMI = st.number_input("BMI", min_value=10.0, max_value=70.0, value=27.0, step=0.1)
        Smoker = st.selectbox("Smoked 100+ cigarettes lifetime?", ["No", "Yes"])
        Stroke = st.selectbox("Ever had a stroke?", ["No", "Yes"])
        HeartDiseaseorAttack = st.selectbox("Coronary heart disease / MI?", ["No", "Yes"])
        PhysActivity = st.selectbox("Physical activity in last 30 days?", ["Yes", "No"])
        Fruits = st.selectbox("Eats fruit 1+ times/day?", ["Yes", "No"])
        Veggies = st.selectbox("Eats vegetables 1+ times/day?", ["Yes", "No"])
    with col2:
        HvyAlcoholConsump = st.selectbox("Heavy alcohol consumption?", ["No", "Yes"])
        AnyHealthcare = st.selectbox("Has any healthcare coverage?", ["Yes", "No"])
        NoDocbcCost = st.selectbox("Skipped doctor due to cost?", ["No", "Yes"])
        GenHlth = st.slider("General health (1=Excellent .. 5=Poor)", 1, 5, 3)
        MentHlth = st.slider("Poor mental health days (last 30)", 0, 30, 0)
        PhysHlth = st.slider("Poor physical health days (last 30)", 0, 30, 0)
        DiffWalk = st.selectbox("Serious difficulty walking/climbing stairs?", ["No", "Yes"])
        Sex = st.selectbox("Sex", ["Female", "Male"])
        Age = st.slider("Age category (1=18-24 ... 13=80+, 5-yr bands)", 1, 13, 7)
        Education = st.slider("Education level (1=none .. 6=college grad)", 1, 6, 4)
        Income = st.slider("Income level (1=lowest .. 8=highest)", 1, 8, 5)

    if st.button("Predict Diabetes Risk", type="primary"):
        yn = lambda v: 1 if v == "Yes" else 0
        raw = {
            "HighBP": yn(HighBP), "HighChol": yn(HighChol), "CholCheck": yn(CholCheck),
            "BMI": BMI, "Smoker": yn(Smoker), "Stroke": yn(Stroke),
            "HeartDiseaseorAttack": yn(HeartDiseaseorAttack),
            "PhysActivity": yn(PhysActivity), "Fruits": yn(Fruits), "Veggies": yn(Veggies),
            "HvyAlcoholConsump": yn(HvyAlcoholConsump), "AnyHealthcare": yn(AnyHealthcare),
            "NoDocbcCost": yn(NoDocbcCost), "GenHlth": GenHlth, "MentHlth": MentHlth,
            "PhysHlth": PhysHlth, "DiffWalk": yn(DiffWalk),
            "Sex": 1 if Sex == "Male" else 0, "Age": Age, "Education": Education, "Income": Income,
        }
        raw_df = pd.DataFrame([raw])
        proba = predict_risk(bundle, raw_df, "Diabetes")
        show_result(proba, "Diabetes", bundle["model_name"])

# ---------------- Heart Disease form ----------------
elif disease == "Heart Disease":
    st.subheader("Heart disease risk — clinical indicators")
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=54)
        sex = st.selectbox("Sex", ["Female", "Male"])
        cp = st.selectbox(
            "Chest pain type",
            [0, 1, 2, 3],
            format_func=lambda x: {0: "Typical angina", 1: "Atypical angina",
                                    2: "Non-anginal pain", 3: "Asymptomatic"}[x],
        )
        trestbps = st.number_input("Resting blood pressure (mm Hg)", min_value=80, max_value=220, value=130)
        chol = st.number_input("Serum cholesterol (mg/dl)", min_value=100, max_value=600, value=246)
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl?", ["No", "Yes"])
        restecg = st.selectbox(
            "Resting ECG",
            [0, 1, 2],
            format_func=lambda x: {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}[x],
        )
    with col2:
        thalach = st.number_input("Max heart rate achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise-induced angina?", ["No", "Yes"])
        oldpeak = st.number_input("ST depression (oldpeak)", min_value=0.0, max_value=8.0, value=1.0, step=0.1)
        slope = st.selectbox(
            "Slope of peak exercise ST segment",
            [0, 1, 2],
            format_func=lambda x: {0: "Upsloping", 1: "Flat", 2: "Downsloping"}[x],
        )
        ca = st.selectbox("Major vessels colored by fluoroscopy (0-3)", [0, 1, 2, 3])
        thal = st.selectbox(
            "Thalassemia",
            [0, 1, 2],
            format_func=lambda x: {0: "Normal", 1: "Fixed defect", 2: "Reversible defect"}[x],
        )

    if st.button("Predict Heart Disease Risk", type="primary"):
        raw = {
            "age": age, "sex": 1 if sex == "Male" else 0, "cp": cp,
            "trestbps": trestbps, "chol": chol, "fbs": 1 if fbs == "Yes" else 0,
            "restecg": restecg, "thalach": thalach, "exang": 1 if exang == "Yes" else 0,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }
        raw_df = pd.DataFrame([raw])
        proba = predict_risk(bundle, raw_df, "Heart Disease")
        show_result(proba, "Heart Disease", bundle["model_name"])

# ---------------- Stroke form ----------------
else:
    st.subheader("Stroke risk — health & demographic indicators")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=0, max_value=100, value=50)
        hypertension = st.selectbox("Hypertension?", ["No", "Yes"])
        heart_disease = st.selectbox("Heart disease?", ["No", "Yes"])
        ever_married = st.selectbox("Ever married?", ["Yes", "No"])
    with col2:
        work_type = st.selectbox("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        Residence_type = st.selectbox("Residence type", ["Urban", "Rural"])
        avg_glucose_level = st.number_input("Average glucose level", min_value=50.0, max_value=300.0, value=100.0)
        bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=27.0, step=0.1)
        smoking_status = st.selectbox("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"])

    if st.button("Predict Stroke Risk", type="primary"):
        raw = {
            "gender": gender, "age": age,
            "hypertension": 1 if hypertension == "Yes" else 0,
            "heart_disease": 1 if heart_disease == "Yes" else 0,
            "ever_married": ever_married, "work_type": work_type,
            "Residence_type": Residence_type, "avg_glucose_level": avg_glucose_level,
            "bmi": bmi, "smoking_status": smoking_status,
        }
        raw_df = pd.DataFrame([raw])
        proba = predict_risk(bundle, raw_df, "Stroke")
        show_result(proba, "Stroke", bundle["model_name"])

st.divider()
st.caption("Multi-Disease Risk Predictor · trained via analysis.py · for educational purposes only.")
