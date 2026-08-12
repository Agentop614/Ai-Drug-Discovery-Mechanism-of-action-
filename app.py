import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from scikeras.wrappers import KerasClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.constraints import max_norm

# --- 1. SETUP PAGE ---
st.set_page_config(page_title="Drug MoA Predictor", page_icon="🧬")
st.title("🧪 Drug Mechanism of Action (MoA) Predictor")
st.write("Upload a CSV containing cellular and genetic data to instantly predict how the drug works.")

# --- 2. THE BLUEPRINT ---
def create_model(neurons=600, dropout_rate=0.1, weight_constraint=1):
    model = Sequential()
    model.add(Dense(neurons, input_dim=872, activation='relu', kernel_initializer='glorot_uniform', kernel_constraint=max_norm(weight_constraint)))
    model.add(Dropout(dropout_rate))
    model.add(Dense(206, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# --- 3. LOAD THE MODEL & DICTIONARY ---
@st.cache_resource
def load_assets():
    loaded_model = joblib.load('moa_tuned_model.pkl')
    loaded_names = joblib.load('target_names.pkl')
    return loaded_model, loaded_names

model, target_names = load_assets()

# --- 4. FILE UPLOADER ---
uploaded_file = st.file_uploader("Upload your drug data (CSV format)", type="csv")

if uploaded_file is not None:
    input_data = pd.read_csv(uploaded_file)
    st.success("Data successfully loaded!")
    
    st.write("Preview of the uploaded cellular data:")
    st.dataframe(input_data.head(3))
    
    # --- 5. MAKE PREDICTIONS ---
    # --- 5. MAKE PREDICTIONS ---
    if st.button("Predict Mechanism 🔬"):
        with st.spinner('Analyzing 600 neurons to find the mechanism...'):
            
            # --- THE FIX: Drop the text columns so only the 872 numbers remain ---
            clean_data = input_data.drop(columns=['sig_id', 'cp_type', 'cp_time', 'cp_dose'], errors='ignore')
            
            # Feed the clean numerical data into your model
            predictions = model.predict(clean_data)
            
            st.subheader("Results:")
            
            for i in range(len(predictions)):
                st.markdown(f"**Drug Sample #{i+1}**")
                
                active_indexes = np.where(predictions[i] == 1)[0]
                
                if len(active_indexes) > 0:
                    for idx in active_indexes:
                        st.write(f"- ✅ **{target_names[idx]}**")
                else:
                    st.write("- ❌ *No active mechanisms detected (Likely a control vehicle).*")
                st.write("---")