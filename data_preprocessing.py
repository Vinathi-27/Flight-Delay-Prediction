"""
Data Preprocessing Script for Flight Delay Prediction
Handles loading, cleaning, and feature engineering from flight and weather datasets
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

class FlightDataPreprocessor:
    def __init__(self, flight_data_path=None, weather_data_path=None):
        """
        Initialize the preprocessor with data paths
        
        Args:
            flight_data_path: Path to flight dataset CSV
            weather_data_path: Path to weather dataset CSV
        """
        self.flight_data_path = flight_data_path
        self.weather_data_path = weather_data_path
        self.processed_data = None
        
    def load_data(self):
        """Load flight and weather datasets"""
        print("Loading datasets...")
        
        # If no paths provided, create sample data structure
        if self.flight_data_path and os.path.exists(self.flight_data_path):
            self.flight_df = pd.read_csv(self.flight_data_path)
        else:
            print("No flight data file found. Creating sample structure...")
            self.flight_df = self._create_sample_flight_data()
            
        if self.weather_data_path and os.path.exists(self.weather_data_path):
            self.weather_df = pd.read_csv(self.weather_data_path)
        else:
            print("No weather data file found. Creating sample structure...")
            self.weather_df = self._create_sample_weather_data()
            
        print(f"Flight data shape: {self.flight_df.shape}")
        print(f"Weather data shape: {self.weather_df.shape}")
        
    def _create_sample_flight_data(self):
        """Create sample flight data structure for demonstration"""
        np.random.seed(42)
        n_samples = 10000
        
        # Generate sample flight data
        carriers = ['AA', 'UA', 'DL', 'WN', 'B6', 'AS', 'NK', 'F9']
        origins = ['JFK', 'LAX', 'ORD', 'DFW', 'ATL', 'DEN', 'SFO', 'SEA']
        destinations = ['JFK', 'LAX', 'ORD', 'DFW', 'ATL', 'DEN', 'SFO', 'SEA']
        
        data = {
            'FL_DATE': pd.date_range('2023-01-01', periods=n_samples, freq='H')[:n_samples],
            'OP_CARRIER': np.random.choice(carriers, n_samples),
            'ORIGIN': np.random.choice(origins, n_samples),
            'DEST': np.random.choice(destinations, n_samples),
            'CRS_DEP_TIME': np.random.randint(0, 2400, n_samples),
            'CRS_ARR_TIME': np.random.randint(0, 2400, n_samples),
            'DEP_DELAY': np.random.normal(0, 30, n_samples),
            'ARR_DELAY': np.random.normal(0, 30, n_samples),
            'DISTANCE': np.random.randint(200, 3000, n_samples),
            'WEATHER_DELAY': np.random.exponential(5, n_samples),
        }
        
        df = pd.DataFrame(data)
        # Create delay target (1 if delay > 15 minutes, 0 otherwise)
        df['DELAYED'] = (df['ARR_DELAY'] > 15).astype(int)
        
        return df
    
    def _create_sample_weather_data(self):
        """Create sample weather data structure for demonstration"""
        np.random.seed(42)
        n_samples = 5000
        
        airports = ['JFK', 'LAX', 'ORD', 'DFW', 'ATL', 'DEN', 'SFO', 'SEA']
        
        data = {
            'DATE': pd.date_range('2023-01-01', periods=n_samples, freq='H')[:n_samples],
            'AIRPORT': np.random.choice(airports, n_samples),
            'TEMPERATURE': np.random.normal(15, 10, n_samples),
            'WIND_SPEED': np.random.exponential(8, n_samples),
            'VISIBILITY': np.random.normal(10, 2, n_samples),
            'PRECIPITATION': np.random.exponential(0.5, n_samples),
            'HUMIDITY': np.random.uniform(30, 90, n_samples),
        }
        
        return pd.DataFrame(data)
    
    def clean_data(self):
        """Clean and handle missing values"""
        print("Cleaning data...")
        
        # Clean flight data
        # Remove rows with missing critical information
        self.flight_df = self.flight_df.dropna(subset=['ORIGIN', 'DEST', 'OP_CARRIER'])
        
        # Fill missing delays with 0 (on-time)
        self.flight_df['DEP_DELAY'] = self.flight_df['DEP_DELAY'].fillna(0)
        self.flight_df['ARR_DELAY'] = self.flight_df['ARR_DELAY'].fillna(0)
        self.flight_df['WEATHER_DELAY'] = self.flight_df['WEATHER_DELAY'].fillna(0)
        
        # Clean weather data
        if 'TEMPERATURE' in self.weather_df.columns:
            self.weather_df['TEMPERATURE'] = self.weather_df['TEMPERATURE'].fillna(
                self.weather_df['TEMPERATURE'].median()
            )
        if 'WIND_SPEED' in self.weather_df.columns:
            self.weather_df['WIND_SPEED'] = self.weather_df['WIND_SPEED'].fillna(
                self.weather_df['WIND_SPEED'].median()
            )
        if 'VISIBILITY' in self.weather_df.columns:
            self.weather_df['VISIBILITY'] = self.weather_df['VISIBILITY'].fillna(
                self.weather_df['VISIBILITY'].median()
            )
        
        print("Data cleaning completed.")
    
    def engineer_features(self):
        """Create new features from existing data"""
        print("Engineering features...")
        
        # Extract time features from date
        if 'FL_DATE' in self.flight_df.columns:
            self.flight_df['FL_DATE'] = pd.to_datetime(self.flight_df['FL_DATE'])
            self.flight_df['MONTH'] = self.flight_df['FL_DATE'].dt.month
            self.flight_df['DAY_OF_WEEK'] = self.flight_df['FL_DATE'].dt.dayofweek
            self.flight_df['HOUR'] = self.flight_df['FL_DATE'].dt.hour
        
        # Extract hour from departure time
        if 'CRS_DEP_TIME' in self.flight_df.columns:
            self.flight_df['DEP_HOUR'] = (self.flight_df['CRS_DEP_TIME'] // 100).astype(int)
            self.flight_df['DEP_MINUTE'] = (self.flight_df['CRS_DEP_TIME'] % 100).astype(int)
        
        # Create route feature
        self.flight_df['ROUTE'] = self.flight_df['ORIGIN'] + '-' + self.flight_df['DEST']
        
        # Merge weather data
        self._merge_weather_data()
        
        # Create delay categories
        if 'ARR_DELAY' in self.flight_df.columns:
            self.flight_df['DELAY_CATEGORY'] = pd.cut(
                self.flight_df['ARR_DELAY'],
                bins=[-np.inf, 0, 15, 60, np.inf],
                labels=['Early/OnTime', 'Minor', 'Moderate', 'Severe']
            )
        
        print("Feature engineering completed.")
    
    def _merge_weather_data(self):
        """Merge weather data with flight data"""
        if self.weather_df is None or self.weather_df.empty:
            # Create synthetic weather features if no weather data
            np.random.seed(42)
            self.flight_df['ORIGIN_TEMP'] = np.random.normal(15, 10, len(self.flight_df))
            self.flight_df['ORIGIN_WIND'] = np.random.exponential(8, len(self.flight_df))
            self.flight_df['ORIGIN_VISIBILITY'] = np.random.normal(10, 2, len(self.flight_df))
            self.flight_df['ORIGIN_PRECIPITATION'] = np.random.exponential(0.5, len(self.flight_df))
            return
        
        # Merge origin weather
        if 'DATE' in self.weather_df.columns and 'AIRPORT' in self.weather_df.columns:
            weather_origin = self.weather_df.rename(columns={
                'AIRPORT': 'ORIGIN',
                'DATE': 'FL_DATE'
            })
            # Simple merge - in production, use proper date/airport matching
            self.flight_df = self.flight_df.merge(
                weather_origin[['ORIGIN', 'TEMPERATURE', 'WIND_SPEED', 'VISIBILITY', 'PRECIPITATION']],
                on='ORIGIN',
                how='left',
                suffixes=('', '_ORIGIN')
            )
            
            # Rename columns
            if 'TEMPERATURE' in self.flight_df.columns:
                self.flight_df['ORIGIN_TEMP'] = self.flight_df['TEMPERATURE']
            if 'WIND_SPEED' in self.flight_df.columns:
                self.flight_df['ORIGIN_WIND'] = self.flight_df['WIND_SPEED']
            if 'VISIBILITY' in self.flight_df.columns:
                self.flight_df['ORIGIN_VISIBILITY'] = self.flight_df['VISIBILITY']
            if 'PRECIPITATION' in self.flight_df.columns:
                self.flight_df['ORIGIN_PRECIPITATION'] = self.flight_df['PRECIPITATION']
    
    def prepare_features(self):
        """Prepare final feature set for modeling"""
        print("Preparing features for modeling...")
        
        # Select features for modeling
        feature_columns = [
            'OP_CARRIER', 'ORIGIN', 'DEST', 'ROUTE',
            'MONTH', 'DAY_OF_WEEK', 'HOUR', 'DEP_HOUR',
            'DISTANCE',
        ]
        
        # Add weather features if available
        weather_features = ['ORIGIN_TEMP', 'ORIGIN_WIND', 'ORIGIN_VISIBILITY', 'ORIGIN_PRECIPITATION']
        for feat in weather_features:
            if feat in self.flight_df.columns:
                feature_columns.append(feat)
        
        # Filter to available columns
        available_features = [col for col in feature_columns if col in self.flight_df.columns]
        
        # Create feature dataframe
        X = self.flight_df[available_features].copy()
        
        # Encode categorical variables
        categorical_cols = ['OP_CARRIER', 'ORIGIN', 'DEST', 'ROUTE']
        for col in categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype('category')
        
        # Create target variable
        if 'DELAYED' not in self.flight_df.columns:
            self.flight_df['DELAYED'] = (self.flight_df['ARR_DELAY'] > 15).astype(int)
        
        y = self.flight_df['DELAYED']
        
        self.processed_data = {
            'X': X,
            'y': y,
            'feature_columns': available_features,
            'full_data': self.flight_df
        }
        
        print(f"Prepared {len(available_features)} features for {len(X)} samples")
        print(f"Delay rate: {y.mean():.2%}")
        
        return self.processed_data
    
    def process(self):
        """Run complete preprocessing pipeline"""
        self.load_data()
        self.clean_data()
        self.engineer_features()
        return self.prepare_features()


if __name__ == "__main__":
    # Example usage
    preprocessor = FlightDataPreprocessor()
    processed = preprocessor.process()
    
    # Save processed data
    import os
    os.makedirs('data', exist_ok=True)
    processed['X'].to_csv('data/processed_features.csv', index=False)
    processed['y'].to_csv('data/processed_target.csv', index=False)
    processed['full_data'].to_csv('data/processed_flight_data.csv', index=False)
    
    print("\nPreprocessing complete! Processed data saved to 'data/' directory.")

