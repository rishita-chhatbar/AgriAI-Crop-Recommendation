import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import io
from datetime import datetime
from google import genai

# 1. Page Config & Custom CSS Styling
st.set_page_config(page_title="AgriAI Pro | Smart Crop Advisor", page_icon="🌾", layout="wide")

st.markdown("""
    <style>
    /* Poore Main Page ka Background */
    .stApp {
        background: linear-gradient(180deg, #e8f5e9 0%, #f1f8e9 50%, #ffffff 100%);
    }
    [data-testid="stSidebar"] input { color: #000000 !important; }
    /* Left Sidebar ka Background */
    [data-testid="stSidebar"] {
        background-color: #1b4332;
    }
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    /* Top Metrics Cards ko White Box Look Dene ke Liye */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 12px;
        border-left: 5px solid #2d6a4f;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }
    /* Top Header Banner */
    .main-banner {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 50%, #40916c 100%);
        padding: 25px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .main-banner h1 { color: white; margin-bottom: 5px; font-size: 2.3rem; }
    .main-banner p { color: #d8f3dc; font-size: 1.05rem; margin: 0; }
    .crop-card {
        background-color: #ffffff;
        border-left: 6px solid #2d6a4f;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
        color: #1b4332;
    }
    .stButton>button {
        background-color: #40916c;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        width: 100%;
        padding: 10px;
        border: none;
    }
    .stButton>button:hover { background-color: #52b788; color: white; }
    </style>
""", unsafe_allow_html=True)

# Top Hero Banner
st.markdown("""
    <div class="main-banner">
        <h1>🌾 AgriAI: Intelligent Crop Recommendation System</h1>
        <p>Precision Agriculture Powered by Machine Learning, SQL Analytics & Generative AI</p>
    </div>
""", unsafe_allow_html=True)

# Load Model & Dataset
model = joblib.load('models/crop_model.joblib')
df_dataset = pd.read_excel('Crop Recommendation Dataset.xlsx')
df_dataset.columns = df_dataset.columns.str.strip()

# Crop Metadata Dictionary
CROP_INFO = {
    "rice": {"icon": "🌾", "season": "Kharif (Monsoon)", "water": "High (150-300 cm)", "soil": "Clayey / Loamy"},
    "maize": {"icon": "🌽", "season": "Kharif / Rabi", "water": "Moderate (50-80 cm)", "soil": "Well-drained Loamy"},
    "chickpea": {"icon": "🫘", "season": "Rabi (Winter)", "water": "Low (40-50 cm)", "soil": "Sandy Loam"},
    "kidneybeans": {"icon": "🫘", "season": "Kharif", "water": "Moderate (60-100 cm)", "soil": "Loamy"},
    "pigeonpeas": {"icon": "🌱", "season": "Kharif", "water": "Low-Moderate (60-65 cm)", "soil": "Black / Red Soil"},
    "mothbeans": {"icon": "🌿", "season": "Kharif", "water": "Very Low (25-40 cm)", "soil": "Arid / Sandy"},
    "mungbean": {"icon": "🌱", "season": "Kharif / Summer", "water": "Low-Moderate (40-60 cm)", "soil": "Well-drained Loam"},
    "blackgram": {"icon": "🌿", "season": "Kharif / Rabi", "water": "Moderate (50-70 cm)", "soil": "Black Cotton Soil"},
    "lentil": {"icon": "🍲", "season": "Rabi", "water": "Low (35-45 cm)", "soil": "Alluvial / Loam"},
    "pomegranate": {"icon": "🍎", "season": "Perennial", "water": "Low-Moderate", "soil": "Deep Loamy"},
    "banana": {"icon": "🍌", "season": "Year-round", "water": "High (120-200 cm)", "soil": "Rich Alluvial"},
    "mango": {"icon": "🥭", "season": "Summer", "water": "Moderate", "soil": "Alluvial / Laterite"},
    "grapes": {"icon": "🍇", "season": "Spring / Summer", "water": "Moderate", "soil": "Sandy Loam"},
    "watermelon": {"icon": "🍉", "season": "Zaid (Summer)", "water": "Moderate", "soil": "Sandy Loam"},
    "muskmelon": {"icon": "🍈", "season": "Zaid (Summer)", "water": "Moderate", "soil": "Sandy Loam"},
    "apple": {"icon": "🍏", "season": "Temperate / Autumn", "water": "Moderate (100-125 cm)", "soil": "Loamy"},
    "orange": {"icon": "🍊", "season": "Winter", "water": "Moderate", "soil": "Alluvial / Loam"},
    "papaya": {"icon": "🍈", "season": "Year-round", "water": "Moderate", "soil": "Well-drained Loam"},
    "coconut": {"icon": "🥥", "season": "Perennial", "water": "High (150-250 cm)", "soil": "Coastal Sandy / Alluvial"},
    "cotton": {"icon": "☁️", "season": "Kharif", "water": "Moderate (50-100 cm)", "soil": "Black Regur Soil"},
    "jute": {"icon": "🌾", "season": "Kharif", "water": "High (150-200 cm)", "soil": "Alluvial"},
    "coffee": {"icon": "☕", "season": "Monsoon / Winter", "water": "High (150-250 cm)", "soil": "Forest Loam"},
    "button mushrooms": {"icon": "🍄", "season": "Winter / Controlled", "water": "High Humidity (80-90%)", "soil": "Compost Substrate"}
}

# Database Functions
def init_db():
    conn = sqlite3.connect('agri_history.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS recommendations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  date TEXT, temperature REAL, humidity REAL, 
                  ph REAL, rainfall REAL, predicted_crop TEXT)''')
    conn.commit()
    conn.close()

def save_to_db(data, crop):
    conn = sqlite3.connect('agri_history.db')
    c = conn.cursor()
    c.execute("INSERT INTO recommendations (date, temperature, humidity, ph, rainfall, predicted_crop) VALUES (?, ?, ?, ?, ?, ?)",
              (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *data, crop))
    conn.commit()
    conn.close()

init_db()

# LLM Explanation Function
def get_llm_explanation(api_key, crop, inputs):
    fallback_msg = (
        f"**Agronomic Suitability:** Based on your environmental readings—Temperature (**{inputs[0]}°C**), "
        f"Humidity (**{inputs[1]}%**), Soil pH (**{inputs[2]}**), and Rainfall (**{inputs[3]}mm**)—**{crop.title()}** "
        f"offers the highest yield probability.\n\n"
        f"**Recommended Actions:**\n"
        f"1. **Irrigation Management:** Align watering schedules with the {inputs[3]}mm rainfall baseline to prevent root stress.\n"
        f"2. **Soil Health:** Maintain soil pH near {inputs[2]} using organic compost and balanced NPK fertilization."
    )
    if not api_key or len(api_key.strip()) < 20:
        return fallback_msg
    try:
        client = genai.Client(api_key=api_key.strip())
        prompt = f"""
        Act as a senior agricultural scientist. Our ML model recommended growing '{crop}' 
        under these conditions: Temp: {inputs[0]}°C, Humidity: {inputs[1]}%, pH: {inputs[2]}, Rainfall: {inputs[3]}mm.
        Give a clear, structured 4-bullet agronomic report covering: Why it fits, Ideal Fertilizer tip, Irrigation tip, and Disease prevention.
        """
        response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        return response.text
    except Exception:
        return fallback_msg

# PDF Generator
def create_pdf(crop, inputs, info, explanation):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFillColorRGB(0.18, 0.42, 0.31)
    c.rect(0, 730, 612, 70, fill=1)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(40, 755, "AgriAI - Precision Crop Consultation Report")
    
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 10)
    c.drawString(40, 710, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, 680, f"Recommended Crop: {crop.upper()}")
    
    c.setFont("Helvetica", 11)
    c.drawString(40, 660, f"Ideal Season: {info['season']}  |  Water Need: {info['water']}  |  Soil Type: {info['soil']}")
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, 630, "Measured Environmental Parameters:")
    c.setFont("Helvetica", 11)
    params = [
        f"• Temperature: {inputs[0]} °C", 
        f"• Relative Humidity: {inputs[1]} %", 
        f"• Soil pH Level: {inputs[2]}", 
        f"• Annual Rainfall: {inputs[3]} mm"
    ]
    y = 610
    for p in params:
        c.drawString(55, y, p)
        y -= 18

    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, y - 15, "AI Agronomist Recommendations:")
    c.setFont("Helvetica", 10)
    text_obj = c.beginText(40, y - 35)
    clean_exp = explanation.replace("**", "")
    for line in clean_exp.split('\n'):
        while len(line) > 88:
            text_obj.textLine(line[:88])
            line = line[88:]
        text_obj.textLine(line)
    c.drawText(text_obj)
    
    c.save()
    buffer.seek(0)
    return buffer

# Sidebar Inputs
st.sidebar.header("🔑 API Settings")
api_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="Uses gemini-3.5-flash-lite")

st.sidebar.markdown("---")
st.sidebar.header("🌦️ Soil & Weather Parameters")
temp = st.sidebar.slider("Temperature (°C)", 5.0, 50.0, 20.8, 0.1)
humidity = st.sidebar.slider("Humidity (%)", 10.0, 100.0, 82.0, 0.5)
ph = st.sidebar.slider("Soil pH", 3.0, 10.0, 6.5, 0.1)
rainfall = st.sidebar.slider("Rainfall (mm)", 10.0, 350.0, 202.9, 1.0)
predict_btn = st.sidebar.button("🌱 Analyze & Recommend Crop")

# Top KPI Summary Metrics
m1, m2, m3, m4 = st.columns(4)
m1.metric("🌡️ Temperature", f"{temp} °C")
m2.metric("💧 Humidity", f"{humidity} %")
m3.metric("🧪 Soil pH", f"{ph}")
m4.metric("🌧️ Rainfall", f"{rainfall} mm")
st.markdown("---")

# Multi-Tab Navigation
tab1, tab2, tab3 = st.tabs(["🌾 Crop Recommendation & AI Report", "📊 Visual Analytics", "🗄️ SQL History & Dataset"])

with tab1:
    if predict_btn:
        inputs = [temp, humidity, ph, rainfall]
        input_df = pd.DataFrame([inputs], columns=['Temperature', 'Humidity', 'pH', 'Rainfall'])
        prediction = model.predict(input_df)[0]
        probs = model.predict_proba(input_df)
        confidence = round(np.max(probs) * 100, 2)
        
        save_to_db(inputs, prediction)
        
        crop_key = prediction.strip().lower()
        info = CROP_INFO.get(crop_key, {"icon": "🌱", "season": "Seasonal", "water": "Moderate", "soil": "Well-drained Soil"})
        
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown(f"""
                <div class="crop-card">
                    <div style="font-size: 4rem; text-align: center;">{info['icon']}</div>
{prediction.upper()}


🎯 Model Confidence: {confidence}%
🗓️ Best Season: {info['season']}
💦 Water Requirement: {info['water']}
🪨 Ideal Soil Type: {info['soil']}
""", unsafe_allow_html=True)
            
        with c2:
            st.subheader("🤖 AI Agronomist Advisory")
            explanation = get_llm_explanation(api_key, prediction, inputs)
            st.success(explanation)
            st.markdown("### 📄 Export Consultation Report")
            pdf_file = create_pdf(prediction, inputs, info, explanation)
            st.download_button(
            label="⬇️ Download Detailed PDF Report",
            data=pdf_file,
            file_name=f"AgriAI_{prediction}_Report.pdf",
            mime="application/pdf"
            )
    else:
            st.info("👈 Left sidebar mein sliders set karein aur 'Analyze & Recommend Crop' button par click karein.")
with tab2:
    st.subheader("📈 Environmental Comparison: Your Input vs. Dataset Average")
    col_g1, col_g2 = st.columns(2)
    
with col_g1:
    fig1, ax1 = plt.subplots(figsize=(5.5, 4))
    features = ['Temp (°C)', 'Humidity (%)', 'Soil pH', 'Rainfall (mm)']
    user_vals = [temp, humidity, ph, rainfall]
    avg_vals = [
    df_dataset['Temperature'].mean(),
    df_dataset['Humidity'].mean(),
    df_dataset['pH'].mean(),
    df_dataset['Rainfall'].mean()
    ]
    x = np.arange(len(features))
    width = 0.35
    ax1.bar(x - width/2, user_vals, width, label='Your Input', color='#2d6a4f')
    ax1.bar(x + width/2, avg_vals, width, label='Dataset Avg', color='#95d5b2')
    ax1.set_xticks(x)
    ax1.set_xticklabels(features)
    ax1.set_title("Input Parameters vs Global Dataset Average")
    ax1.legend()
    st.pyplot(fig1)
with col_g2:
    fig2, ax2 = plt.subplots(figsize=(5.5, 4))
    crop_counts = df_dataset['Label'].value_counts().head(8)
    ax2.barh(crop_counts.index, crop_counts.values, color='#40916c')
    ax2.invert_yaxis()
    ax2.set_xlabel("Samples in Dataset")
    ax2.set_title("Top Crops Distribution in Training Data")
    st.pyplot(fig2)
with tab3:
    st.subheader("🗄️ Live SQLite Prediction Logs")
    conn = sqlite3.connect('agri_history.db')
    history_df = pd.read_sql_query("SELECT * FROM recommendations ORDER BY id DESC LIMIT 15", conn)
    conn.close()
    st.dataframe(history_df, use_container_width=True)
    st.subheader("📚 Training Dataset Preview")
    st.dataframe(df_dataset.head(10), use_container_width=True)
