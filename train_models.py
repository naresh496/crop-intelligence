import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import joblib
import os

from utils.preprocess import load_and_clean_data

def train_and_save_models():
    print("Loading and cleaning data...")
    df = load_and_clean_data('data/crop_yield.csv')
    
    os.makedirs('models', exist_ok=True)

    print("--- Training Yield Prediction Model ---")
    # Inputs: Crop, State, Season, Crop_Year, Area, Annual_Rainfall, Fertilizer, Pesticide
    # Output: Yield
    X_yield = df[['Crop', 'State', 'Season', 'Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']]
    y_yield = df['Yield']

    X_train_y, X_test_y, y_train_y, y_test_y = train_test_split(X_yield, y_yield, test_size=0.2, random_state=42)

    numeric_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
    categorical_features = ['Crop', 'State', 'Season']

    preprocessor_y = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    yield_model = Pipeline(steps=[
        ('preprocessor', preprocessor_y),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    yield_model.fit(X_train_y, y_train_y)
    y_pred_y = yield_model.predict(X_test_y)
    
    print(f"Yield Model R2 Score: {r2_score(y_test_y, y_pred_y):.4f}")
    print(f"Yield Model RMSE: {np.sqrt(mean_squared_error(y_test_y, y_pred_y)):.4f}")
    
    joblib.dump(yield_model, 'models/yield_model.pkl')
    print("Yield model saved to models/yield_model.pkl\n")

    print("--- Training Crop Recommendation Model ---")
    # Inputs: State, Season, Annual_Rainfall
    # Output: Crop
    X_crop = df[['State', 'Season', 'Annual_Rainfall']]
    y_crop = df['Crop']

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_crop, y_crop, test_size=0.2, random_state=42)

    cat_features_c = ['State', 'Season']
    num_features_c = ['Annual_Rainfall']

    preprocessor_c = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features_c),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features_c)
        ])

    crop_model = Pipeline(steps=[
        ('preprocessor', preprocessor_c),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    crop_model.fit(X_train_c, y_train_c)
    y_pred_c = crop_model.predict(X_test_c)
    
    print(f"Crop Recommendation Model Accuracy: {accuracy_score(y_test_c, y_pred_c):.4f}")
    
    joblib.dump(crop_model, 'models/crop_model.pkl')
    print("Crop model saved to models/crop_model.pkl")

if __name__ == "__main__":
    train_and_save_models()
