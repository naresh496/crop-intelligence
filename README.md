<<<<<<< HEAD
# crop-intelligence-system
A ML based project where we get crop yield prediction and crop suggestions with AI explainability.
=======
# Crop Intelligence System Using Machine Learning with AI Explainability

This project is a complete machine learning web application that predicts crop yields and recommends optimal crops based on agricultural datasets, built using **Python, Scikit-learn, and Streamlit**. It features a modern, user-friendly interface and includes a free, AI-generated explainability feature using the Hugging Face Inference API.

---

## 🌟 Features
1. **Crop Yield Prediction (Regression)**
   - Utilizes `RandomForestRegressor` to predict Yield (tons/hectare).
   - Inputs: Crop, State, Season, Crop Year, Area, Annual Rainfall, Fertilizer, Pesticide.

2. **Crop Recommendation (Classification)**
   - Utilizes `RandomForestClassifier` to predict the best crop to plant.
   - Inputs: State, Season, Annual Rainfall.

3. **AI Explainability via Hugging Face**
   - Natural language explanations for ML predictions using `google/flan-t5-small` model via the Inference API.

---

## 📂 Project Structure
```
crop-intelligence-system/
│
├── app.py                  # Main Streamlit web application
├── train_models.py         # Pipeline script to train and save models
├── requirements.txt        # Required python packages
│
├── models/
│   ├── yield_model.pkl     # Trained RandomForestRegressor
│   └── crop_model.pkl      # Trained RandomForestClassifier
│
├── utils/
│   ├── preprocess.py       # Data loading & cleaning utilities
│   └── llm_explainer.py    # Hugging Face API integration
│
└── data/
    └── crop_yield.csv      # Agricultural dataset used for training
```

---

## ⚙️ Setup and Installation

**1. Clone the repository and install dependencies:**
Navigate to the project directory and install the necessary Python packages:

```bash
pip install -r requirements.txt
```

**2. Configure the Hugging Face AI API:**
The system uses the free Hugging Face API to fetch natural language explanations. Generate a free token at [huggingface.co](https://huggingface.co/) and set it as an environment variable in your terminal:

```bash
export HF_API_KEY="your-huggingface-api-key"
```

**3. Train the ML Models:**
Run the training script to generate the required `.pkl` model files:

```bash
python train_models.py
```

**4. Start the Application:**
Launch the Streamlit web application:

```bash
streamlit run app.py
```

**5. View in Browser:**  
Open your browser and navigate to the displayed Local URL (typically `http://localhost:8501`).
>>>>>>> f57056a (Initial commit)
