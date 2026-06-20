# src/model_training.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import warnings
warnings.filterwarnings('ignore')

class CropModelTrainer:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42),
            'SVM': SVC(random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'KNN': KNeighborsClassifier()
        }
        self.best_model = None
        self.best_score = 0
        
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models and select the best one"""
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Cross-validation score
            cv_score = cross_val_score(model, X_train, y_train, cv=5).mean()
            
            # Test score
            y_pred = model.predict(X_test)
            test_score = accuracy_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'cv_score': cv_score,
                'test_score': test_score,
                'predictions': y_pred
            }
            
            print(f"{name} - CV Score: {cv_score:.4f}, Test Score: {test_score:.4f}")
            
            # Update best model
            if test_score > self.best_score:
                self.best_score = test_score
                self.best_model = model
                self.best_model_name = name
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Perform hyperparameter tuning for the best model"""
        print("\nPerforming hyperparameter tuning...")
        
        param_grid = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
        }
        
        if self.best_model_name in param_grid:
            grid_search = GridSearchCV(
                self.best_model,
                param_grid[self.best_model_name],
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            self.best_model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Best score: {grid_search.best_score_:.4f}")
    
    def evaluate_model(self, X_test, y_test, class_names):
        """Detailed evaluation of the model"""
        y_pred = self.best_model.predict(X_test)
        
        print("\n" + "="*50)
        print("Model Evaluation Report")
        print("="*50)
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        return y_pred
    
    def save_model(self, filepath='models/crop_model.pkl'):
        """Save the trained model"""
        joblib.dump(self.best_model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='models/crop_model.pkl'):
        """Load a trained model"""
        self.best_model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")