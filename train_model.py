"""
Model Training Script for Flight Delay Prediction
Trains a Random Forest model to predict flight delays
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import os
from data_preprocessing import FlightDataPreprocessor

class FlightDelayModel:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        self.accuracy = None
        
    def encode_categorical_features(self, X, fit=True):
        """Encode categorical features using LabelEncoder"""
        X_encoded = X.copy()
        
        categorical_cols = ['OP_CARRIER', 'ORIGIN', 'DEST', 'ROUTE']
        
        for col in categorical_cols:
            if col in X_encoded.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    X_encoded[col] = self.label_encoders[col].fit_transform(X_encoded[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        known_classes = set(self.label_encoders[col].classes_)
                        X_encoded[col] = X_encoded[col].astype(str).apply(
                            lambda x: x if x in known_classes else 'UNKNOWN'
                        )
                        # Add UNKNOWN if not in classes
                        if 'UNKNOWN' not in self.label_encoders[col].classes_:
                            self.label_encoders[col].classes_ = np.append(
                                self.label_encoders[col].classes_, 'UNKNOWN'
                            )
                        X_encoded[col] = self.label_encoders[col].transform(X_encoded[col])
        
        return X_encoded
    
    def train(self, X, y, optimize_hyperparameters=True):
        """
        Train the Random Forest model
        
        Args:
            X: Feature dataframe
            y: Target variable
            optimize_hyperparameters: Whether to perform grid search
        """
        print("Training Random Forest model...")
        
        # Store feature columns
        self.feature_columns = list(X.columns)
        
        # Encode categorical features
        X_encoded = self.encode_categorical_features(X, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        # Initialize model
        if optimize_hyperparameters:
            print("Optimizing hyperparameters...")
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            rf = RandomForestClassifier(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            print(f"Best parameters: {grid_search.best_params_}")
        else:
            # Use default parameters that typically achieve good results
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        self.accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"Accuracy: {self.accuracy:.4f} ({self.accuracy*100:.2f}%)")
        print(f"AUC-ROC Score: {auc_score:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['On-Time', 'Delayed']))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        # Cross-validation score
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=5, scoring='accuracy')
        print(f"\nCross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return self.model
    
    def predict(self, X):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("Model has not been trained yet!")
        
        X_encoded = self.encode_categorical_features(X, fit=False)
        
        # Ensure all features are present
        for col in self.feature_columns:
            if col not in X_encoded.columns:
                X_encoded[col] = 0
        
        X_encoded = X_encoded[self.feature_columns]
        
        predictions = self.model.predict(X_encoded)
        probabilities = self.model.predict_proba(X_encoded)[:, 1]
        
        return predictions, probabilities
    
    def save_model(self, model_path='models/flight_delay_model.joblib'):
        """Save the trained model and encoders"""
        os.makedirs('models', exist_ok=True)
        
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns,
            'accuracy': self.accuracy
        }
        
        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='models/flight_delay_model.joblib'):
        """Load a trained model and encoders"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.label_encoders = model_data['label_encoders']
        self.feature_columns = model_data['feature_columns']
        self.accuracy = model_data.get('accuracy', None)
        
        print(f"Model loaded from {model_path}")
        if self.accuracy:
            print(f"Model accuracy: {self.accuracy:.4f} ({self.accuracy*100:.2f}%)")


if __name__ == "__main__":
    # Load and preprocess data
    print("="*50)
    print("FLIGHT DELAY PREDICTION - MODEL TRAINING")
    print("="*50)
    
    preprocessor = FlightDataPreprocessor()
    processed = preprocessor.process()
    
    X = processed['X']
    y = processed['y']
    
    # Train model
    model = FlightDelayModel()
    model.train(X, y, optimize_hyperparameters=False)  # Set to True for full optimization
    
    # Save model
    model.save_model()
    
    print("\n" + "="*50)
    print("Training complete!")
    print("="*50)

