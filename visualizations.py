"""
Visualization Script for Flight Delay Prediction
Creates visualizations for delay trends and model insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from data_preprocessing import FlightDataPreprocessor
from train_model import FlightDelayModel

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_palette("husl")

class FlightDelayVisualizer:
    def __init__(self, data=None, model=None):
        """
        Initialize visualizer
        
        Args:
            data: Preprocessed flight data DataFrame
            model: Trained FlightDelayModel instance
        """
        self.data = data
        self.model = model
        self.output_dir = 'visualizations'
        os.makedirs(self.output_dir, exist_ok=True)
    
    def plot_delay_distribution(self):
        """Plot distribution of flight delays"""
        if self.data is None:
            print("No data available for visualization")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Delay distribution histogram
        if 'ARR_DELAY' in self.data.columns:
            axes[0].hist(self.data['ARR_DELAY'], bins=50, edgecolor='black', alpha=0.7)
            axes[0].axvline(x=15, color='r', linestyle='--', linewidth=2, label='15 min threshold')
            axes[0].set_xlabel('Arrival Delay (minutes)')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Distribution of Flight Delays')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        
        # Delay vs On-Time pie chart
        if 'DELAYED' in self.data.columns:
            delay_counts = self.data['DELAYED'].value_counts()
            labels = ['On-Time', 'Delayed']
            colors = ['#2ecc71', '#e74c3c']
            axes[1].pie(delay_counts.values, labels=labels, autopct='%1.1f%%', 
                       colors=colors, startangle=90)
            axes[1].set_title('On-Time vs Delayed Flights')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delay_distribution.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/delay_distribution.png")
        plt.close()
    
    def plot_delay_by_carrier(self):
        """Plot delay rates by airline carrier"""
        if self.data is None or 'OP_CARRIER' not in self.data.columns:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        carrier_delays = self.data.groupby('OP_CARRIER')['DELAYED'].agg(['mean', 'count'])
        carrier_delays = carrier_delays.sort_values('mean', ascending=False)
        
        bars = ax.bar(carrier_delays.index, carrier_delays['mean'] * 100, 
                     color=sns.color_palette("husl", len(carrier_delays)))
        ax.set_xlabel('Airline Carrier')
        ax.set_ylabel('Delay Rate (%)')
        ax.set_title('Delay Rate by Airline Carrier')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels on bars
        for i, (carrier, row) in enumerate(carrier_delays.iterrows()):
            ax.text(i, row['mean'] * 100 + 1, f"n={int(row['count'])}", 
                   ha='center', va='bottom', fontsize=8)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delay_by_carrier.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/delay_by_carrier.png")
        plt.close()
    
    def plot_delay_by_month(self):
        """Plot delay trends by month"""
        if self.data is None or 'MONTH' not in self.data.columns:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        month_delays = self.data.groupby('MONTH')['DELAYED'].mean() * 100
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        ax.plot(month_delays.index, month_delays.values, marker='o', 
               linewidth=2, markersize=8, color='#667eea')
        ax.fill_between(month_delays.index, month_delays.values, alpha=0.3, color='#667eea')
        ax.set_xlabel('Month')
        ax.set_ylabel('Delay Rate (%)')
        ax.set_title('Delay Rate Trends by Month')
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_names)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delay_by_month.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/delay_by_month.png")
        plt.close()
    
    def plot_delay_by_day_of_week(self):
        """Plot delay rates by day of week"""
        if self.data is None or 'DAY_OF_WEEK' not in self.data.columns:
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        day_delays = self.data.groupby('DAY_OF_WEEK')['DELAYED'].mean() * 100
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        bars = ax.bar(range(7), day_delays.values, color=sns.color_palette("husl", 7))
        ax.set_xlabel('Day of Week')
        ax.set_ylabel('Delay Rate (%)')
        ax.set_title('Delay Rate by Day of Week')
        ax.set_xticks(range(7))
        ax.set_xticklabels(day_names)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delay_by_day.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/delay_by_day.png")
        plt.close()
    
    def plot_delay_by_route(self, top_n=10):
        """Plot delay rates for top routes"""
        if self.data is None or 'ROUTE' not in self.data.columns:
            return
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        route_delays = self.data.groupby('ROUTE')['DELAYED'].agg(['mean', 'count'])
        route_delays = route_delays[route_delays['count'] >= 50]  # Filter routes with enough data
        route_delays = route_delays.sort_values('mean', ascending=False).head(top_n)
        
        bars = ax.barh(range(len(route_delays)), route_delays['mean'] * 100, 
                      color=sns.color_palette("husl", len(route_delays)))
        ax.set_yticks(range(len(route_delays)))
        ax.set_yticklabels(route_delays.index)
        ax.set_xlabel('Delay Rate (%)')
        ax.set_title(f'Top {top_n} Routes by Delay Rate')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/delay_by_route.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/delay_by_route.png")
        plt.close()
    
    def plot_feature_importance(self):
        """Plot feature importance from the trained model"""
        if self.model is None or self.model.model is None:
            print("No trained model available for feature importance")
            return
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        importance_df = pd.DataFrame({
            'feature': self.model.feature_columns,
            'importance': self.model.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        bars = ax.barh(range(len(importance_df)), importance_df['importance'], 
                      color=sns.color_palette("husl", len(importance_df)))
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['feature'])
        ax.set_xlabel('Importance')
        ax.set_title('Feature Importance in Delay Prediction')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/feature_importance.png")
        plt.close()
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap of numerical features"""
        if self.data is None:
            return
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Select numerical columns
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col not in ['DELAYED']]
        
        if len(numerical_cols) > 0:
            corr_matrix = self.data[numerical_cols + ['DELAYED']].corr()
            
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
            ax.set_title('Feature Correlation Matrix')
            
            plt.tight_layout()
            plt.savefig(f'{self.output_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
            print(f"Saved: {self.output_dir}/correlation_heatmap.png")
            plt.close()
    
    def plot_weather_impact(self):
        """Plot impact of weather conditions on delays"""
        if self.data is None:
            return
        
        weather_cols = ['ORIGIN_TEMP', 'ORIGIN_WIND', 'ORIGIN_VISIBILITY', 'ORIGIN_PRECIPITATION']
        available_cols = [col for col in weather_cols if col in self.data.columns]
        
        if len(available_cols) == 0:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, col in enumerate(available_cols[:4]):
            if col in self.data.columns:
                # Create bins for weather conditions
                data_copy = self.data.copy()
                data_copy['weather_bin'] = pd.cut(data_copy[col], bins=5)
                weather_delays = data_copy.groupby('weather_bin')['DELAYED'].mean() * 100
                
                axes[i].bar(range(len(weather_delays)), weather_delays.values, 
                           color=sns.color_palette("husl", len(weather_delays)))
                axes[i].set_xlabel(col.replace('_', ' ').title())
                axes[i].set_ylabel('Delay Rate (%)')
                axes[i].set_title(f'Delay Rate by {col.replace("_", " ").title()}')
                axes[i].set_xticks(range(len(weather_delays)))
                axes[i].set_xticklabels([f'{int(interval.left):.0f}-{int(interval.right):.0f}' 
                                        for interval in weather_delays.index], rotation=45)
                axes[i].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/weather_impact.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {self.output_dir}/weather_impact.png")
        plt.close()
    
    def generate_all_visualizations(self):
        """Generate all visualizations"""
        print("="*50)
        print("GENERATING VISUALIZATIONS")
        print("="*50)
        
        self.plot_delay_distribution()
        self.plot_delay_by_carrier()
        self.plot_delay_by_month()
        self.plot_delay_by_day_of_week()
        self.plot_delay_by_route()
        self.plot_correlation_heatmap()
        self.plot_weather_impact()
        
        if self.model:
            self.plot_feature_importance()
        
        print("\n" + "="*50)
        print("All visualizations generated successfully!")
        print(f"Check the '{self.output_dir}' directory for output files.")
        print("="*50)


if __name__ == "__main__":
    # Load data
    print("Loading and preprocessing data...")
    preprocessor = FlightDataPreprocessor()
    processed = preprocessor.process()
    data = processed['full_data']
    
    # Load model if available
    model = None
    model_path = 'models/flight_delay_model.joblib'
    if os.path.exists(model_path):
        model = FlightDelayModel()
        model.load_model(model_path)
        print("Model loaded successfully!")
    else:
        print("No trained model found. Feature importance plot will be skipped.")
    
    # Generate visualizations
    visualizer = FlightDelayVisualizer(data=data, model=model)
    visualizer.generate_all_visualizations()

