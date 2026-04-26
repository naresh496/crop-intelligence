import streamlit as st
import pandas as pd
import joblib
import os
from utils.preprocess import load_and_clean_data, get_unique_values
from utils.llm_explainer import get_explanation

# --- Configuration & Styling ---
st.set_page_config(
    page_title="Crop Intelligence System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design
st.markdown("""
<style>
    /* Modern Dark Theme Overrides */
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    /* Glowing Primary Button */
    div.stButton > button {
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        color: #121212 !important;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 15px rgba(0, 201, 255, 0.3);
        transition: all 0.3s ease;
    }
    div.stButton > button:hover {
        box-shadow: 0 6px 20px rgba(0, 201, 255, 0.5);
        transform: translateY(-2px);
    }
    
    /* Dark Results Box */
    .result-box {
        padding: 20px;
        background: rgba(30, 30, 30, 0.8);
        border-radius: 12px;
        border-left: 5px solid #92FE9D;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
        margin: 20px 0;
    }
    
    /* Dark Explanation Box */
    .explanation-box {
        padding: 20px;
        background: rgba(45, 55, 72, 0.8);
        border-radius: 12px;
        border-left: 5px solid #00C9FF;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
        margin: 20px 0;
    }
    
    /* Fix inline texts */
    .explanation-box p {
        color: #E2E8F0 !important;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Data & Models ---
@st.cache_resource
def load_models():
    try:
        yield_model = joblib.load('models/yield_model.pkl')
        crop_model = joblib.load('models/crop_model.pkl')
        return yield_model, crop_model
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure models are trained.")
        return None, None

@st.cache_data
def get_data_metadata():
    try:
        df = load_and_clean_data('data/crop_yield.csv')
        return get_unique_values(df)
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

yield_model, crop_model = load_models()
metadata = get_data_metadata()

if not metadata or not yield_model or not crop_model:
    st.warning("System initialization incomplete. Please run standard setup.")
    st.stop()

# --- Sidebar Navigation ---
st.sidebar.title("🌱 Navigation")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("Select Feature:", ["Yield Prediction", "Crop Recommendation"])


if app_mode == "Yield Prediction":
    st.markdown("<h1 style='text-align: center; color: #92FE9D;'>🚜 Crop Yield Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #A0AEC0; font-size:1.1em;'>Predict the agricultural yield based on diverse environmental and farming factors.</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌾 Crop & Location")
        crop = st.selectbox("Crop Type", metadata['crops'])
        state = st.selectbox("State", metadata['states'])
        season = st.selectbox("Season", metadata['seasons'])
        
    with col2:
        st.subheader("💧 Environment & Inputs")
        year = st.number_input("Crop Year", min_value=1990, max_value=2030, value=2020)
        area = st.number_input("Area (Hectares)", min_value=1.0, value=1000.0, step=100.0)
        rainfall = st.number_input("Annual Rainfall (mm)", min_value=0.0, value=1000.0, step=50.0)
        
    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        fertilizer = st.number_input("Fertilizer Amount (kg)", min_value=0.0, value=5000.0, step=100.0)
    with col4:
        pesticide = st.number_input("Pesticide Amount (kg)", min_value=0.0, value=50.0, step=5.0)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Store result in session state to show explainer button
    b_col1, b_col2, b_col3 = st.columns([1,2,1])
    with b_col2:
        if st.button("🔮 Predict Yield", use_container_width=True):
            input_df = pd.DataFrame([{
                'Crop': crop, 'State': state, 'Season': season,
                'Crop_Year': year, 'Area': area, 'Annual_Rainfall': rainfall,
                'Fertilizer': fertilizer, 'Pesticide': pesticide
            }])
            try:
                prediction = yield_model.predict(input_df)[0]
                st.session_state['yield_pred'] = prediction
                st.session_state['yield_inputs'] = input_df.to_dict('records')[0]
                
                st.markdown(f"""
                <div class="result-box">
                    <h3 style="margin:0; color:#92FE9D;">Predicted Yield: <strong>{prediction:.2f} tons/hectare</strong></h3>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # Explain Button
    if 'yield_pred' in st.session_state:
        if st.button("🧠 Explain with AI", type="secondary"):
            with st.spinner("Analyzing prediction..."):
                inputs = st.session_state['yield_inputs']
                prompt = (f"Given a farm growing {inputs['Crop']} in {inputs['State']} during {inputs['Season']} "
                          f"with an area of {inputs['Area']} hectares, rainfall of {inputs['Annual_Rainfall']} mm, "
                          f"fertilizer: {inputs['Fertilizer']} kg, and pesticide: {inputs['Pesticide']} kg. "
                          f"The predicted yield is {st.session_state['yield_pred']:.2f} tons/hectare. "
                          "Briefly explain why this result might have occurred and suggest actionable agricultural improvements.")
                explanation = get_explanation(prompt)
                
                st.markdown(f"""
                <div class="explanation-box">
                    <h4 style="margin-top:0; color:#00C9FF;">🤖 AI Insight</h4>
                    <p style="color: #E2E8F0; line-height:1.6;">{explanation}</p>
                </div>
                """, unsafe_allow_html=True)

elif app_mode == "Crop Recommendation":
    st.markdown("<h1 style='text-align: center; color: #92FE9D;'>🌱 Crop Recommendation</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #A0AEC0; font-size:1.1em;'>Discover the most suitable crop based on state, season, and rainfall.</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    col1, col2 = st.columns([1,1])
    
    with col1:
        state_r = st.selectbox("Agricultural State", metadata['states'])
        season_r = st.selectbox("Farming Season", metadata['seasons'])
    with col2:
        rainfall_r = st.number_input("Annual Rainfall (mm)", min_value=0.0, value=800.0, step=50.0)

    st.markdown("<br>", unsafe_allow_html=True)
    
    b_col1, b_col2, b_col3 = st.columns([1,2,1])
    with b_col2:
        if st.button("🔮 Recommend Crop", use_container_width=True):
            input_df = pd.DataFrame([{
                'State': state_r, 
                'Season': season_r, 
                'Annual_Rainfall': rainfall_r
            }])
            try:
                prediction = crop_model.predict(input_df)[0]
                st.session_state['crop_pred'] = prediction
                st.session_state['crop_inputs'] = input_df.to_dict('records')[0]
                
                st.markdown(f"""
                <div class="result-box">
                    <h3 style="margin:0; color:#92FE9D;">Recommended Crop: <strong>{prediction}</strong></h3>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # Explain Button
    if 'crop_pred' in st.session_state:
        if st.button("🧠 Explain with AI", type="secondary"):
            with st.spinner("Analyzing recommendation..."):
                inputs = st.session_state['crop_inputs']
                prompt = (f"Given the farm is located in {inputs['State']} during the {inputs['Season']} season "
                          f"and experiences an annual rainfall of {inputs['Annual_Rainfall']} mm. "
                          f"The recommended crop is {st.session_state['crop_pred']}. "
                          "Briefly explain why this crop is well-suited for these conditions and offer brief planting advice.")
                explanation = get_explanation(prompt)
                
                st.markdown(f"""
                <div class="explanation-box">
                    <h4 style="margin-top:0; color:#00C9FF;">🤖 AI Insight</h4>
                    <p style="color: #E2E8F0; line-height:1.6;">{explanation}</p>
                </div>
                """, unsafe_allow_html=True)
