import streamlit as st
import numpy as np
import joblib
import time
import os

# Config page
st.set_page_config(page_title="Sonar AI", layout="wide")

st.title("🚢 Sonar AI — Détection Mine vs Rocher")

# Chemins
MODEL_PATH = "sonar_outputs/sonar_svm_model.pkl"
SCALER_PATH = "sonar_outputs/sonar_scaler.pkl"
ENCODER_PATH = "sonar_outputs/sonar_label_encoder.pkl"

# Vérification fichiers
if not os.path.exists(MODEL_PATH):
    st.error("❌ Modèle introuvable. Lance d'abord sonar_classification.py")
    st.stop()

# Charger modèle
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)

# Sidebar
mode = st.sidebar.selectbox("Mode", ["Manuel", "Temps réel"])

# Affichage images
st.subheader("📊 Résultats du modèle")

col1, col2, col3 = st.columns(3)

with col1:
    if os.path.exists("sonar_outputs/01_eda.png"):
        st.image("sonar_outputs/01_eda.png", caption="EDA")

with col2:
    if os.path.exists("sonar_outputs/02_evaluation.png"):
        st.image("sonar_outputs/02_evaluation.png", caption="Evaluation")

with col3:
    if os.path.exists("sonar_outputs/03_gridsearch.png"):
        st.image("sonar_outputs/03_gridsearch.png", caption="GridSearch")

# Fonction prédiction
def predict(values):
    values = np.array(values).reshape(1, -1)
    values = scaler.transform(values)
    pred = model.predict(values)
    proba = model.predict_proba(values)[0]
    label = encoder.inverse_transform(pred)[0]
    return label, proba

# MODE MANUEL

if mode == "Manuel":
    st.subheader(" Test manuel")

    data = st.text_area("Entrer 60 valeurs séparées par virgule")

    if st.button("Prédire"):
        try:
            values = [float(x) for x in data.split(",")]

            if len(values) != 60:
                st.error("❌ 60 valeurs nécessaires")
            else:
                label, proba = predict(values)

                if label == "M":
                    st.error(f"💣 MINE ({proba[1]*100:.1f}%)")
                else:
                    st.success(f"🪨 ROCHER ({proba[0]*100:.1f}%)")

        except:
            st.error("Format incorrect")

# MODE TEMPS RÉEL
if mode == "Temps réel":
    st.subheader("🔄 Simulation temps réel")

    placeholder = st.empty()

    if st.button("Démarrer"):
        for i in range(30):
            signal = np.random.rand(60)

            label, proba = predict(signal)

            with placeholder.container():
                st.write(f"Signal #{i+1}")

                if label == "M":
                    st.error(f"💣 MINE ({proba[1]*100:.1f}%)")
                else:
                    st.success(f"🪨 ROCHER ({proba[0]*100:.1f}%)")

            time.sleep(1)
