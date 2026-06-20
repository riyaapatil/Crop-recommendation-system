# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_columns = ['N', 'P', 'K', 'pH', 'rainfall', 'temperature']
        
    def load_data(self, filepath):
        """Load dataset from CSV file"""
        return pd.read_csv(filepath)
    
    def preprocess_features(self, X):
        """Preprocess features: impute missing values and scale"""
        # Impute missing values
        X_imputed = self.imputer.fit_transform(X)
        # Scale features
        X_scaled = self.scaler.fit_transform(X_imputed)
        return X_scaled
    
    def prepare_data(self, df, target_column='label'):
        """Prepare data for training"""
        X = df[self.feature_columns]
        y = df[target_column]
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_input(self, input_data):
        """Preprocess single input for prediction"""
        # Convert to DataFrame if needed
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        else:
            input_df = pd.DataFrame([input_data], columns=self.feature_columns)
        
        # Ensure all features are present
        for col in self.feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        # Reorder columns
        input_df = input_df[self.feature_columns]
        
        # Impute and scale
        input_imputed = self.imputer.transform(input_df)
        input_scaled = self.scaler.transform(input_imputed)
        
        return input_scaled
    
    def save_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Save preprocessor objects"""
        joblib.dump({
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'imputer': self.imputer,
            'feature_columns': self.feature_columns
        }, filepath)
        
    def load_preprocessor(self, filepath='models/preprocessor.pkl'):
        """Load preprocessor objects"""
        preprocessor = joblib.load(filepath)
        self.scaler = preprocessor['scaler']
        self.label_encoder = preprocessor['label_encoder']
        self.imputer = preprocessor['imputer']
        self.feature_columns = preprocessor['feature_columns']