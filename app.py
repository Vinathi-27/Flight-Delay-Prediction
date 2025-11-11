"""
Flask Web Application for Flight Delay Prediction
Interactive web interface for users to input flight details and receive predictions
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime
import os
from train_model import FlightDelayModel

app = Flask(__name__)

# Load the trained model
model = FlightDelayModel()
model_path = 'models/flight_delay_model.joblib'

if os.path.exists(model_path):
    model.load_model(model_path)
    print("Model loaded successfully!")
else:
    print("Warning: Model not found. Please train the model first by running train_model.py")
    model = None

# Available options for dropdowns
CARRIERS = ['AA', 'UA', 'DL', 'WN', 'B6', 'AS', 'NK', 'F9']
AIRPORTS = ['JFK', 'LAX', 'ORD', 'DFW', 'ATL', 'DEN', 'SFO', 'SEA', 'MIA', 'LAS', 'PHX', 'CLT']

@app.route('/')
def index():
    """Render the main prediction page"""
    return render_template('index.html', 
                         carriers=CARRIERS, 
                         airports=AIRPORTS)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    try:
        # Get form data
        data = request.get_json()
        
        carrier = data.get('carrier')
        origin = data.get('origin')
        dest = data.get('dest')
        month = int(data.get('month', 1))
        day_of_week = int(data.get('day_of_week', 0))
        hour = int(data.get('hour', 12))
        dep_hour = int(data.get('dep_hour', 12))
        distance = float(data.get('distance', 1000))
        
        # Weather data (optional)
        origin_temp = float(data.get('origin_temp', 15))
        origin_wind = float(data.get('origin_wind', 8))
        origin_visibility = float(data.get('origin_visibility', 10))
        origin_precipitation = float(data.get('origin_precipitation', 0))
        
        # Create feature dataframe
        features = pd.DataFrame({
            'OP_CARRIER': [carrier],
            'ORIGIN': [origin],
            'DEST': [dest],
            'ROUTE': [f"{origin}-{dest}"],
            'MONTH': [month],
            'DAY_OF_WEEK': [day_of_week],
            'HOUR': [hour],
            'DEP_HOUR': [dep_hour],
            'DISTANCE': [distance],
        })
        
        # Add weather features if available in model
        if 'ORIGIN_TEMP' in model.feature_columns:
            features['ORIGIN_TEMP'] = [origin_temp]
        if 'ORIGIN_WIND' in model.feature_columns:
            features['ORIGIN_WIND'] = [origin_wind]
        if 'ORIGIN_VISIBILITY' in model.feature_columns:
            features['ORIGIN_VISIBILITY'] = [origin_visibility]
        if 'ORIGIN_PRECIPITATION' in model.feature_columns:
            features['ORIGIN_PRECIPITATION'] = [origin_precipitation]
        
        # Make prediction
        prediction, probability = model.predict(features)
        
        is_delayed = bool(prediction[0])
        delay_probability = float(probability[0])
        
        # Get feature importance for explanation
        feature_importance = None
        if model.model:
            importance_df = pd.DataFrame({
                'feature': model.feature_columns,
                'importance': model.model.feature_importances_
            }).sort_values('importance', ascending=False)
            feature_importance = importance_df.head(5).to_dict('records')
        
        return jsonify({
            'prediction': 'Delayed' if is_delayed else 'On-Time',
            'probability': delay_probability,
            'confidence': f"{delay_probability*100:.1f}%",
            'feature_importance': feature_importance
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Return model statistics"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'accuracy': model.accuracy,
        'accuracy_percent': f"{model.accuracy*100:.2f}%" if model.accuracy else None,
        'feature_count': len(model.feature_columns) if model.feature_columns else 0
    })

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print("Starting Flask application...")
    print("Open your browser and navigate to http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

