# src/prediction.py
import numpy as np
import pandas as pd
from src.data_preprocessing import DataPreprocessor
import joblib

class CropPredictor:
    def __init__(self, model_path='models/crop_model.pkl', preprocessor_path='models/preprocessor.pkl'):
        self.model = joblib.load(model_path)
        self.preprocessor = DataPreprocessor()
        self.preprocessor.load_preprocessor(preprocessor_path)
        
    def predict(self, input_data):
        """
        Predict crop based on input features
        Input: dict with keys 'N', 'P', 'K', 'pH', 'rainfall', 'temperature'
        """
        # Preprocess input
        features = self.preprocessor.preprocess_input(input_data)
        
        # Make prediction
        prediction = self.model.predict(features)
        prediction_proba = self.model.predict_proba(features)
        
        # Get crop name
        crop_name = self.preprocessor.label_encoder.inverse_transform(prediction)[0]
        confidence = np.max(prediction_proba, axis=1)[0] * 100
        
        # Get top 3 recommendations
        top_indices = np.argsort(prediction_proba[0])[-3:][::-1]
        top_crops = self.preprocessor.label_encoder.inverse_transform(top_indices)
        top_confidences = prediction_proba[0][top_indices] * 100
        
        return {
            'recommended_crop': crop_name,
            'confidence': confidence,
            'top_recommendations': list(zip(top_crops, top_confidences)),
            'all_probabilities': {
                crop: prob * 100 
                for crop, prob in zip(
                    self.preprocessor.label_encoder.classes_,
                    prediction_proba[0]
                )
            }
        }
    
    def get_crop_details(self, crop_name):
        """Get detailed information about a crop"""
        crop_info = {
            'Rice': {
                'description': 'Rice is a staple food for more than half of the world\'s population.',
                'soil_type': 'Clay or loamy soil',
                'water_requirement': 'High (150-250 mm)',
                'growing_season': 'Kharif (June-October)',
                'temperature_range': '20-35°C',
                'pH_range': '5.5-6.5'
            },
            'Wheat': {
                'description': 'Wheat is a major cereal grain and a staple food worldwide.',
                'soil_type': 'Well-drained loamy soil',
                'water_requirement': 'Moderate (75-150 mm)',
                'growing_season': 'Rabi (October-March)',
                'temperature_range': '10-25°C',
                'pH_range': '6.0-7.5'
            },
            'Maize': {
                'description': 'Maize is an important cereal crop used for food and fodder.',
                'soil_type': 'Well-drained loamy soil',
                'water_requirement': 'Moderate (100-200 mm)',
                'growing_season': 'Kharif (June-October)',
                'temperature_range': '18-32°C',
                'pH_range': '5.5-7.5'
            },
            'Sugarcane': {
                'description': 'Sugarcane is a tall perennial grass used for sugar production.',
                'soil_type': 'Deep loamy soil',
                'water_requirement': 'High (150-300 mm)',
                'growing_season': 'Year-round (12-18 months)',
                'temperature_range': '20-35°C',
                'pH_range': '6.0-7.5'
            },
            'Cotton': {
                'description': 'Cotton is a soft, fluffy staple fiber grown in a boll.',
                'soil_type': 'Black or alluvial soil',
                'water_requirement': 'Moderate (50-100 mm)',
                'growing_season': 'Kharif (June-October)',
                'temperature_range': '20-35°C',
                'pH_range': '5.5-7.0'
            },
            'Groundnut': {
                'description': 'Groundnut is an oilseed crop also known as peanut.',
                'soil_type': 'Sandy loam soil',
                'water_requirement': 'Low to Moderate (60-100 mm)',
                'growing_season': 'Kharif (June-October)',
                'temperature_range': '20-30°C',
                'pH_range': '5.5-7.0'
            },
            'Jowar': {
                'description': 'Jowar is a drought-tolerant cereal grain crop.',
                'soil_type': 'Well-drained loamy soil',
                'water_requirement': 'Moderate (75-150 mm)',
                'growing_season': 'Kharif (June-September)',
                'temperature_range': '25-35°C',
                'pH_range': '6.0-7.5'
            },
            'Bajra': {
                'description': 'Bajra is a highly drought-tolerant grain crop.',
                'soil_type': 'Sandy loam soil',
                'water_requirement': 'Low (60-100 mm)',
                'growing_season': 'Kharif (June-September)',
                'temperature_range': '25-35°C',
                'pH_range': '6.0-7.5'
            },
            'Turmeric': {
                'description': 'Turmeric is a medicinal spice crop.',
                'soil_type': 'Well-drained loamy soil',
                'water_requirement': 'Moderate (100-200 mm)',
                'growing_season': 'Kharif (June-December)',
                'temperature_range': '20-35°C',
                'pH_range': '5.5-6.5'
            },
            'Pepper': {
                'description': 'Black pepper is the most important spice crop.',
                'soil_type': 'Well-drained loamy soil',
                'water_requirement': 'Moderate (120-200 mm)',
                'growing_season': 'Year-round',
                'temperature_range': '20-35°C',
                'pH_range': '5.5-6.5'
            }
        }
        return crop_info.get(crop_name, {})