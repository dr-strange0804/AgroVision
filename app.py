import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 1. Load the trained models
crop_model = pickle.load(open('models/crop_model.pkl', 'rb'))
yield_model = pickle.load(open('models/yield_model.pkl', 'rb'))
fertilizer_model = pickle.load(open('models/fertilizer_model.pkl', 'rb'))

# --- CROP TRANSLATION MAP ---
crop_to_fert_map = {
    'rice': 'Paddy', 'maize': 'Maize', 'chickpea': 'Pulses', 'kidneybeans': 'Pulses',
    'pigeonpeas': 'Pulses', 'mothbeans': 'Pulses', 'mungbean': 'Pulses',
    'blackgram': 'Pulses', 'lentil': 'Pulses', 'pomegranate': 'Fruits',
    'banana': 'Fruits', 'mango': 'Fruits', 'grapes': 'Fruits', 'watermelon': 'Fruits',
    'muskmelon': 'Fruits', 'apple': 'Fruits', 'orange': 'Fruits', 'papaya': 'Fruits',
    'coconut': 'Coconut', 'cotton': 'Cotton', 'jute': 'Tobacco', 'coffee': 'Oil seeds'
}

# --- FERTILIZER INFO MAP ---
# Adds descriptive names to the technical numbers predicted by the model
fert_info_map = {
    'Urea': 'Urea (46-0-0) - High Nitrogen',
    'DAP': 'DAP (18-46-0) - High Phosphorus',
    '14-35-14': 'NPK 14-35-14 (Grade I Complex)',
    '28-28': 'NPK 28-28-0 (Ammonium Phosphate Sulfate)',
    '17-17-17': 'NPK 17-17-17 (Balanced Fertilizer)',
    '20-20': 'NPK 20-20-0 (Ammonium Phosphate Phosphate)',
    '10-26-26': 'NPK 10-26-26 (Potassic Complex)'
}

st.set_page_config(page_title="AgroVision Pro", layout="centered")
st.title("🌱 AgroVision: Smart Farming System")

if 'calculated' not in st.session_state:
    st.session_state.calculated = False
    st.session_state.rec_crop = ""
    st.session_state.base_yield = 0.0
    st.session_state.fert_name = ""

# --- STEP 1: INPUT DATA ---
st.subheader("1. Enter Environmental & Soil Details")
col1, col2, col3 = st.columns(3)

with col1:
    n = st.number_input("Nitrogen (N)", 0, 150, 90)
    p = st.number_input("Phosphorus (P)", 0, 150, 42)
    k = st.number_input("Potassium (K)", 0, 250, 43)
    temp = st.number_input("Temperature (°C)", 0.0, 50.0, 20.0)

with col2:
    hum = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    rain = st.number_input("Rainfall (mm)", 0.0, 500.0, 202.0)
    moisture = st.slider("Soil Moisture Content:", 0, 100, 45)

with col3:
    soil_type = st.selectbox("Soil Type:", ['Sandy', 'Loamy', 'Black', 'Red', 'Clay'])
    state_input = st.selectbox("State:", ['Maharashtra', 'Andhra Pradesh', 'Tamil Nadu', 'Uttar Pradesh', 'Gujarat'])
    season_input = st.selectbox("Season:", ['Kharif', 'Rabi', 'Summer', 'Whole Year'])

st.markdown("---")

# --- STEP 2: CALCULATION TRIGGER ---
if st.button("Generate Full AgroVision Report"):
    input_features = np.array([[n, p, k, temp, hum, ph, rain]])
    recommended_crop = crop_model.predict(input_features)[0]
    st.session_state.rec_crop = recommended_crop
    
    yield_input = pd.DataFrame([[recommended_crop.capitalize(), season_input, state_input]], 
                               columns=['Crop', 'Season', 'State'])
    st.session_state.base_yield = yield_model.predict(yield_input)[0]
    
    fert_crop_name = crop_to_fert_map.get(recommended_crop, 'Paddy')
    
    model_soil_type = 'Clayey' if soil_type == 'Clay' else soil_type
    # Ensure column names match your fertilizer training script exactly
    fert_input = pd.DataFrame([[n, k, p, temp, hum, moisture, soil_type, fert_crop_name]], 
                               columns=['Nitrogen', 'Potassium', 'Phosphorous', 'Temperature', 'Humidity', 'Moisture', 'Soil Type', 'Crop Type'])
    
    raw_fert_name = fertilizer_model.predict(fert_input)[0]
    # Use map to get full description, default to raw name if not in map
    st.session_state.fert_name = fert_info_map.get(raw_fert_name, raw_fert_name)
    
    st.session_state.calculated = True

# --- STEP 3: PERSISTENT DISPLAY ---
if st.session_state.calculated:
    st.header(f"Results for: {st.session_state.rec_crop.capitalize()}")
    
    res_col1, res_col2, res_col3 = st.columns([1, 1, 1])
    
    with res_col1:
        st.success(f"**Optimal Crop:** \n\n {st.session_state.rec_crop.capitalize()}")
    
    with res_col2:
        unit = st.selectbox("Yield Unit:", ["t/ha", "kg/acre", "q/ha", "kg/ha"])
        display_yield = st.session_state.base_yield
        u_label = unit
        if unit == "kg/acre": display_yield = (st.session_state.base_yield * 1000) / 2.471
        elif unit == "q/ha": display_yield = st.session_state.base_yield * 10
        elif unit == "kg/ha": display_yield = st.session_state.base_yield * 1000
        st.metric(label="Predicted Yield", value=f"{display_yield:.2f} {u_label}")

    with res_col3:
        st.warning(f"**Best Fertilizer:** \n\n {st.session_state.fert_name}")

    st.markdown("---")
    st.info(f"💡 **Recommendation:** For {st.session_state.rec_crop} in {soil_type} soil, use **{st.session_state.fert_name}** to reach a yield of ~{display_yield:.2f} {u_label}.")