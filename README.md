# 🌾 AgriAI: Intelligent Crop Recommendation System

An AI-powered precision agriculture web application built with **Streamlit**, **scikit-learn**, **SQLite**, and **Google Gemini LLM API**.

## 🚀 Key Features
* **ML Crop Prediction:** Random Forest Classifier trained on climate and soil parameters (`Temperature`, `Humidity`, `pH`, `Rainfall`) and serialized using **Joblib**.
* **GenAI Agronomist Insights:** Integrated **Gemini LLM API** (`gemini-3.5-flash-lite`) to explain crop suitability and provide actionable farming advice.
* **Visual Analytics:** Interactive comparative charts built with **Matplotlib**.
* **SQL Prediction Logging:** Automatically stores user queries and model predictions in a **SQLite** database.
* **PDF Consultation Reports:** Generates downloadable PDF reports using **ReportLab**.

## ⚙️ How to Run Locally
1. `pip install -r requirements.txt`
2. `python train_model.py`
3. `streamlit run app.py`
