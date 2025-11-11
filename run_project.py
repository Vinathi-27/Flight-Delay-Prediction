"""
Quick start script to run the complete Flight Delay Prediction project
This script guides you through the entire pipeline
"""

import os
import sys

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def check_dependencies():
    """Check if required packages are installed"""
    print_header("Checking Dependencies")
    
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'matplotlib', 
        'seaborn', 'flask', 'joblib'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠ Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies are installed!")
    return True

def main():
    """Main function to run the project pipeline"""
    print_header("Flight Delay Prediction - Quick Start")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    print("\nThis script will guide you through the project setup.")
    print("Choose an option:\n")
    print("1. Preprocess data")
    print("2. Train model")
    print("3. Generate visualizations")
    print("4. Run web application")
    print("5. Run complete pipeline (1-3)")
    print("6. Exit")
    
    choice = input("\nEnter your choice (1-6): ").strip()
    
    if choice == '1':
        print_header("Step 1: Data Preprocessing")
        os.system('python data_preprocessing.py')
    
    elif choice == '2':
        print_header("Step 2: Model Training")
        if not os.path.exists('data/processed_features.csv'):
            print("⚠ Processed data not found. Running preprocessing first...")
            os.system('python data_preprocessing.py')
        os.system('python train_model.py')
    
    elif choice == '3':
        print_header("Step 3: Generate Visualizations")
        if not os.path.exists('data/processed_features.csv'):
            print("⚠ Processed data not found. Running preprocessing first...")
            os.system('python data_preprocessing.py')
        os.system('python visualizations.py')
    
    elif choice == '4':
        print_header("Step 4: Starting Web Application")
        if not os.path.exists('models/flight_delay_model.joblib'):
            print("⚠ Model not found. Training model first...")
            if not os.path.exists('data/processed_features.csv'):
                print("Running preprocessing...")
                os.system('python data_preprocessing.py')
            os.system('python train_model.py')
        print("\nStarting Flask server...")
        print("Open your browser and navigate to: http://127.0.0.1:5000")
        os.system('python app.py')
    
    elif choice == '5':
        print_header("Running Complete Pipeline")
        print("Step 1: Preprocessing data...")
        os.system('python data_preprocessing.py')
        print("\nStep 2: Training model...")
        os.system('python train_model.py')
        print("\nStep 3: Generating visualizations...")
        os.system('python visualizations.py')
        print_header("Pipeline Complete!")
        print("Next step: Run 'python app.py' to start the web application")
    
    elif choice == '6':
        print("Exiting...")
        sys.exit(0)
    
    else:
        print("Invalid choice. Please run the script again.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nOperation cancelled by user.")
        sys.exit(0)

