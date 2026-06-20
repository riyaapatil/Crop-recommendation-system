# app/routes.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

app = Flask(__name__)

# Global variables
model = None
scaler = None
le = None
crop_details = None
feature_columns = ['N', 'P', 'K', 'pH', 'rainfall', 'temperature']

def load_model():
    """Load trained model and preprocessors"""
    global model, scaler, le, crop_details
    
    try:
        model = joblib.load('models/crop_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        le = joblib.load('models/label_encoder.pkl')
        crop_details = joblib.load('models/crop_details.pkl')
        print("✅ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"⚠️ No model found. Please run data/generate_dataset.py first")
        return False

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data
        input_data = {
            'N': float(request.form.get('N', 0)),
            'P': float(request.form.get('P', 0)),
            'K': float(request.form.get('K', 0)),
            'pH': float(request.form.get('pH', 0)),
            'rainfall': float(request.form.get('rainfall', 0)),
            'temperature': float(request.form.get('temperature', 0))
        }
        
        # Prepare features
        features = np.array([[input_data['N'], input_data['P'], input_data['K'], 
                             input_data['pH'], input_data['rainfall'], input_data['temperature']]])
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)
        
        # Get crop name
        crop_name = le.inverse_transform(prediction)[0]
        confidence = np.max(probabilities) * 100
        
        # Get top 3 recommendations
        top_indices = np.argsort(probabilities[0])[-3:][::-1]
        top_crops = le.inverse_transform(top_indices)
        top_confidences = probabilities[0][top_indices] * 100
        
        # Get crop details
        crop_info = crop_details.get(crop_name, {})
        
        top_recommendations = [
            {'crop': crop, 'confidence': conf} 
            for crop, conf in zip(top_crops, top_confidences)
        ]
        
        return render_template('result.html',
                             recommended_crop=crop_name,
                             confidence=confidence,
                             top_recommendations=top_recommendations,
                             crop_details=crop_info,
                             input_data=input_data)
    
    except Exception as e:
        return render_template('result.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        features = np.array([[data['N'], data['P'], data['K'], 
                            data['pH'], data['rainfall'], data['temperature']]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)
        probabilities = model.predict_proba(features_scaled)
        crop_name = le.inverse_transform(prediction)[0]
        confidence = np.max(probabilities) * 100
        
        return jsonify({
            'crop': crop_name,
            'confidence': confidence
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

# Load model when the app starts
load_model()