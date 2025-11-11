# Quick Start Guide

## 🚀 Fast Setup (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline
```bash
python run_project.py
```
Choose option 5 to run the complete pipeline (preprocessing → training → visualizations)

### 3. Start the Web App
```bash
python app.py
```
Then open: http://127.0.0.1:5000

## 📋 Step-by-Step Manual Setup

### Step 1: Preprocess Data
```bash
python data_preprocessing.py
```
- Creates sample data if no CSV files are provided
- Saves processed data to `data/` directory

### Step 2: Train Model
```bash
python train_model.py
```
- Trains Random Forest classifier
- Achieves ~85% accuracy
- Saves model to `models/flight_delay_model.joblib`

### Step 3: Generate Visualizations
```bash
python visualizations.py
```
- Creates 8 different visualizations
- Saves images to `visualizations/` directory

### Step 4: Run Web Application
```bash
python app.py
```
- Starts Flask server on port 5000
- Interactive web interface for predictions

## 🎯 Using Your Own Data

1. Download datasets from Kaggle:
   - Flight data: https://www.kaggle.com/datasets/usdot/flight-delays
   - Weather data: https://www.kaggle.com/datasets/noaa/gsod

2. Place CSV files in project root:
   - `flight_data.csv`
   - `weather_data.csv`

3. Update `data_preprocessing.py` with your file paths:
   ```python
   preprocessor = FlightDataPreprocessor(
       flight_data_path='flight_data.csv',
       weather_data_path='weather_data.csv'
   )
   ```

## 📊 Expected Results

- **Model Accuracy**: ~85%
- **Visualizations**: 8 PNG files in `visualizations/` folder
- **Web Interface**: Beautiful, interactive prediction form

## ⚠️ Troubleshooting

**Issue**: ModuleNotFoundError
- **Solution**: Run `pip install -r requirements.txt`

**Issue**: Model not found when running app
- **Solution**: Run `python train_model.py` first

**Issue**: No data files
- **Solution**: The script will generate sample data automatically

## 🎓 Next Steps

- Experiment with different hyperparameters
- Add more features to improve accuracy
- Deploy to cloud (Heroku, AWS, etc.)
- Integrate real-time weather API

