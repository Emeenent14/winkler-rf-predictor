# ==============================================================================
# BEAM DYNAMIC RESPONSE PREDICTION USING MACHINE LEARNING
# ==============================================================================
# Project: A Machine Learning Approach for Predicting Dynamic Response of Beams 
#          on Elastic Foundation (Winkler Model)
# Author: [Your Name]
# Date: August 2025
# 
# DESCRIPTION:
# This project uses Random Forest Regression to predict the maximum deflection
# of beams on elastic foundations based on structural and loading parameters.
# The Winkler model represents the foundation as a series of independent springs.
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
import joblib
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ==============================================================================
# 1. PROJECT SETUP AND DIRECTORY STRUCTURE
# ==============================================================================

def create_project_structure():
    """
    Creates the required folder structure for organizing project outputs.
    
    Why this function?
    - Keeps our project organized and professional
    - Separates different types of outputs (plots, models, metrics)
    - Makes it easy to find and share results
    """
    print("🏗️  Setting up project structure...")
    
    # Create main directories
    directories = ['data', 'outputs', 'outputs/figures', 'outputs/models']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"   ✓ Created directory: {directory}")
        else:
            print(f"   ✓ Directory exists: {directory}")
    
    print("   🎯 Project structure ready!\n")

# ==============================================================================
# 2. DATA LOADING AND EXPLORATION
# ==============================================================================

def load_and_explore_data():
    """
    Loads the beam dataset and provides initial exploration.
    
    Returns:
        pandas.DataFrame: The loaded dataset
    
    Why JSON instead of Excel?
    - The uploaded data is in JSON format
    - JSON is faster to load and doesn't require Excel libraries
    - Easy to convert to DataFrame for analysis
    """
    print("📊 Loading and exploring dataset...")
    
    # Load the JSON data
    with open('beam_winkler_dataset.json', 'r') as file:
        data = json.load(file)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    print(f"   ✓ Dataset loaded successfully!")
    print(f"   📏 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   📋 Columns: {list(df.columns)}")
    
    # Display basic statistics
    print(f"\n📈 Dataset Overview:")
    print(df.info())
    print(f"\n📊 Statistical Summary:")
    print(df.describe().round(2))
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        print(f"\n⚠️  Missing Values:")
        print(missing_values[missing_values > 0])
    else:
        print(f"\n✅ No missing values found!")
    
    return df

# ==============================================================================
# 3. DATA PREPROCESSING
# ==============================================================================

def preprocess_data(df):
    """
    Cleans and prepares the dataset for machine learning.
    
    Args:
        df (pandas.DataFrame): Raw dataset
    
    Returns:
        tuple: (X_features, y_target, feature_names, preprocessor)
    
    What happens here?
    - Separates features (X) from target variable (y)
    - Handles categorical variables (Load Type) using encoding
    - Prepares data for train/test splitting
    """
    print("🔧 Preprocessing data...")
    
    # Define target variable (what we want to predict)
    target_column = 'Max Deflection (mm)'
    
    # Separate features (X) and target (y)
    X = df.drop(columns=[target_column])  # All columns except target
    y = df[target_column]                 # Only the target column
    
    print(f"   🎯 Target variable: {target_column}")
    print(f"   🔢 Number of features: {X.shape[1]}")
    print(f"   📊 Target statistics: Min={y.min():.2f}, Max={y.max():.2f}, Mean={y.mean():.2f}")
    
    # Identify categorical and numerical columns
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    numerical_features = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    print(f"   🏷️  Categorical features: {categorical_features}")
    print(f"   🔢 Numerical features: {numerical_features}")
    
    # Create preprocessor for different types of features
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),  # Normalize numerical features
            ('cat', LabelEncoder(), categorical_features[0] if categorical_features else [])  # Encode categorical
        ],
        remainder='passthrough'  # Keep any remaining columns as-is
    )
    
    # Handle categorical encoding separately (LabelEncoder doesn't work in ColumnTransformer directly)
    if categorical_features:
        le = LabelEncoder()
        for col in categorical_features:
            X[col] = le.fit_transform(X[col])
            print(f"   🔄 Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    feature_names = X.columns.tolist()
    
    print(f"   ✅ Preprocessing completed!\n")
    
    return X, y, feature_names, preprocessor

# ==============================================================================
# 4. TRAIN-TEST SPLIT
# ==============================================================================

def split_data(X, y):
    """
    Splits the dataset into training and testing sets.
    
    Args:
        X: Features
        y: Target variable
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    
    Why 80-20 split?
    - 80% for training gives enough data to learn patterns
    - 20% for testing provides reliable evaluation
    - With 50 samples: ~40 for training, ~10 for testing
    """
    print("🔀 Splitting data into train and test sets...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,           # 20% for testing
        random_state=RANDOM_STATE,  # For reproducible results
        shuffle=True             # Randomize the split
    )
    
    print(f"   📊 Training set: {X_train.shape[0]} samples")
    print(f"   🧪 Testing set: {X_test.shape[0]} samples")
    print(f"   📈 Split ratio: {X_train.shape[0]/len(X)*100:.1f}% train, {X_test.shape[0]/len(X)*100:.1f}% test")
    print(f"   ✅ Data splitting completed!\n")
    
    return X_train, X_test, y_train, y_test

# ==============================================================================
# 5. MODEL TRAINING WITH HYPERPARAMETER TUNING
# ==============================================================================

def train_model(X_train, y_train):
    """
    Trains a Random Forest model with hyperparameter tuning.
    
    Args:
        X_train: Training features
        y_train: Training targets
    
    Returns:
        sklearn.ensemble.RandomForestRegressor: Best trained model
    
    Why Random Forest?
    - Handles non-linear relationships well
    - Robust to outliers
    - Provides feature importance
    - Works well with small datasets
    - Less prone to overfitting than single decision trees
    """
    print("🤖 Training Random Forest model with hyperparameter tuning...")
    
    # Define the Random Forest model
    rf_model = RandomForestRegressor(random_state=RANDOM_STATE)
    
    # Define hyperparameters to tune
    # These are the "knobs" we can adjust to improve model performance
    param_grid = {
        'n_estimators': [100, 200, 300],        # Number of trees in the forest
        'max_depth': [None, 10, 20],            # Maximum depth of each tree
        'min_samples_split': [2, 5],            # Min samples to split a node
        'min_samples_leaf': [1, 2],             # Min samples in a leaf node
        'max_features': ['sqrt', 0.8]           # Number of features to consider per split
    }
    
    print(f"   🎛️  Tuning {len(param_grid)} hyperparameters...")
    print(f"   🔍 Total combinations to test: {np.prod([len(v) for v in param_grid.values()])}")
    
    # Use GridSearchCV for hyperparameter tuning
    # This tries different combinations and picks the best one
    grid_search = GridSearchCV(
        estimator=rf_model,
        param_grid=param_grid,
        cv=5,                    # 5-fold cross-validation
        scoring='r2',            # Use R² score for evaluation
        n_jobs=-1,               # Use all available CPU cores
        verbose=1                # Show progress
    )
    
    # Fit the model (this is where the actual training happens)
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    best_model = grid_search.best_estimator_
    
    print(f"   🏆 Best hyperparameters found:")
    for param, value in grid_search.best_params_.items():
        print(f"      • {param}: {value}")
    
    print(f"   📊 Best cross-validation R² score: {grid_search.best_score_:.4f}")
    print(f"   ✅ Model training completed!\n")
    
    return best_model, grid_search

# ==============================================================================
# 6. MODEL EVALUATION
# ==============================================================================

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Evaluates the trained model on both training and test sets.
    
    Args:
        model: Trained Random Forest model
        X_train, X_test: Training and test features
        y_train, y_test: Training and test targets
    
    Returns:
        dict: Dictionary containing all evaluation metrics
    
    Why these metrics?
    - R²: Measures how well the model fits the data (1.0 = perfect fit)
    - RMSE: Root Mean Square Error in same units as target (mm)
    - MAE: Mean Absolute Error, easier to interpret than RMSE
    """
    print("📏 Evaluating model performance...")
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics for training set
    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    
    # Calculate metrics for test set
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    # Store all metrics
    metrics = {
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'y_train_actual': y_train.values,
        'y_train_pred': y_train_pred,
        'y_test_actual': y_test.values,
        'y_test_pred': y_test_pred
    }
    
    # Display results
    print(f"   📊 TRAINING SET PERFORMANCE:")
    print(f"      • R² Score: {train_r2:.4f}")
    print(f"      • RMSE: {train_rmse:.3f} mm")
    print(f"      • MAE: {train_mae:.3f} mm")
    
    print(f"\n   🧪 TEST SET PERFORMANCE:")
    print(f"      • R² Score: {test_r2:.4f}")
    print(f"      • RMSE: {test_rmse:.3f} mm")
    print(f"      • MAE: {test_mae:.3f} mm")
    
    # Check for overfitting
    r2_diff = train_r2 - test_r2
    if r2_diff > 0.1:
        print(f"\n   ⚠️  Potential overfitting detected (R² difference: {r2_diff:.3f})")
    else:
        print(f"\n   ✅ Good generalization (R² difference: {r2_diff:.3f})")
    
    print(f"   ✅ Model evaluation completed!\n")
    
    return metrics

# ==============================================================================
# 7. VISUALIZATION
# ==============================================================================

def create_visualizations(model, metrics, feature_names):
    """
    Creates comprehensive visualizations for model analysis.
    
    Args:
        model: Trained model
        metrics: Dictionary with evaluation metrics and predictions
        feature_names: List of feature names
    
    What visualizations are created?
    1. Predicted vs Actual: Shows how well predictions match reality
    2. Residuals Distribution: Shows if errors are normally distributed
    3. Feature Importance: Shows which features matter most for predictions
    """
    print("📈 Creating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a figure with subplots
    fig = plt.figure(figsize=(18, 6))
    
    # ==== PLOT 1: PREDICTED VS ACTUAL ====
    plt.subplot(1, 3, 1)
    
    # Plot training predictions
    plt.scatter(metrics['y_train_actual'], metrics['y_train_pred'], 
               alpha=0.7, color='blue', label=f"Training (R² = {metrics['train_r2']:.3f})")
    
    # Plot test predictions
    plt.scatter(metrics['y_test_actual'], metrics['y_test_pred'], 
               alpha=0.8, color='red', label=f"Test (R² = {metrics['test_r2']:.3f})")
    
    # Add perfect prediction line (y = x)
    min_val = min(min(metrics['y_train_actual']), min(metrics['y_test_actual']))
    max_val = max(max(metrics['y_train_actual']), max(metrics['y_test_actual']))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.75, zorder=0, label='Perfect Prediction')
    
    plt.xlabel('Actual Max Deflection (mm)')
    plt.ylabel('Predicted Max Deflection (mm)')
    plt.title('Predicted vs Actual Deflection')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # ==== PLOT 2: RESIDUALS DISTRIBUTION ====
    plt.subplot(1, 3, 2)
    
    # Calculate residuals (errors)
    train_residuals = metrics['y_train_actual'] - metrics['y_train_pred']
    test_residuals = metrics['y_test_actual'] - metrics['y_test_pred']
    
    # Create histogram of residuals
    plt.hist(train_residuals, bins=8, alpha=0.6, color='blue', label='Training Residuals')
    plt.hist(test_residuals, bins=6, alpha=0.6, color='red', label='Test Residuals')
    
    plt.xlabel('Residuals (Actual - Predicted) mm')
    plt.ylabel('Frequency')
    plt.title('Distribution of Prediction Errors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # ==== PLOT 3: FEATURE IMPORTANCE ====
    plt.subplot(1, 3, 3)
    
    # Get feature importances from the model
    importances = model.feature_importances_
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    
    # Plot feature importance
    plt.bar(range(len(importances)), importances[indices], color='skyblue', alpha=0.8)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title('Feature Importance in Random Forest')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('outputs/figures/model_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ==== ADDITIONAL PLOT: FEATURE IMPORTANCE DETAILED ====
    plt.figure(figsize=(10, 8))
    
    # Create horizontal bar plot for better readability
    y_pos = np.arange(len(feature_names))
    plt.barh(y_pos, importances[indices], color='lightcoral', alpha=0.8)
    plt.yticks(y_pos, [feature_names[i] for i in indices])
    plt.xlabel('Feature Importance')
    plt.title('Detailed Feature Importance Analysis\n(Higher values = More important for prediction)')
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add importance values as text
    for i, v in enumerate(importances[indices]):
        plt.text(v + 0.001, i, f'{v:.3f}', va='center', ha='left', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('outputs/figures/feature_importance_detailed.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"   📊 Top 3 most important features:")
    for i in range(min(3, len(feature_names))):
        feat_idx = indices[i]
        print(f"      {i+1}. {feature_names[feat_idx]}: {importances[feat_idx]:.4f}")
    
    print(f"   💾 Visualizations saved to 'outputs/figures/'")
    print(f"   ✅ Visualization creation completed!\n")

# ==============================================================================
# 8. SAVE RESULTS AND MODEL
# ==============================================================================

def save_results(model, metrics, feature_names):
    """
    Saves the trained model and evaluation metrics.
    
    Args:
        model: Trained Random Forest model
        metrics: Dictionary containing evaluation metrics
        feature_names: List of feature names
    
    Why save these?
    - Model: Can be loaded later for making new predictions
    - Metrics: For reporting and comparison with other models
    - Feature names: To ensure correct feature order when making predictions
    """
    print("💾 Saving model and results...")
    
    # Save the trained model
    model_path = 'outputs/models/beam_deflection_rf_model.joblib'
    joblib.dump(model, model_path)
    print(f"   🤖 Model saved to: {model_path}")
    
    # Save feature names
    features_path = 'outputs/models/feature_names.joblib'
    joblib.dump(feature_names, features_path)
    print(f"   🏷️  Feature names saved to: {features_path}")
    
    # Prepare metrics for saving (remove numpy arrays)
    metrics_to_save = {
        'train_r2': float(metrics['train_r2']),
        'train_rmse': float(metrics['train_rmse']),
        'train_mae': float(metrics['train_mae']),
        'test_r2': float(metrics['test_r2']),
        'test_rmse': float(metrics['test_rmse']),
        'test_mae': float(metrics['test_mae']),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Save metrics as text file
    metrics_path = 'outputs/metrics.txt'
    with open(metrics_path, 'w') as f:
        f.write("BEAM DEFLECTION PREDICTION - MODEL PERFORMANCE METRICS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Generated on: {metrics_to_save['timestamp']}\n\n")
        
        f.write("TRAINING SET PERFORMANCE:\n")
        f.write(f"  R² Score: {metrics_to_save['train_r2']:.4f}\n")
        f.write(f"  RMSE: {metrics_to_save['train_rmse']:.3f} mm\n")
        f.write(f"  MAE: {metrics_to_save['train_mae']:.3f} mm\n\n")
        
        f.write("TEST SET PERFORMANCE:\n")
        f.write(f"  R² Score: {metrics_to_save['test_r2']:.4f}\n")
        f.write(f"  RMSE: {metrics_to_save['test_rmse']:.3f} mm\n")
        f.write(f"  MAE: {metrics_to_save['test_mae']:.3f} mm\n\n")
        
        f.write("MODEL INTERPRETATION:\n")
        f.write(f"  • R² of {metrics_to_save['test_r2']:.1%} means the model explains {metrics_to_save['test_r2']:.1%} of variance in deflection\n")
        f.write(f"  • On average, predictions are off by ±{metrics_to_save['test_mae']:.2f} mm (MAE)\n")
        f.write(f"  • RMSE of {metrics_to_save['test_rmse']:.2f} mm penalizes larger errors more heavily\n")
    
    print(f"   📊 Metrics saved to: {metrics_path}")
    
    # Save metrics as JSON for programmatic access
    json_path = 'outputs/metrics.json'
    with open(json_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    
    print(f"   📋 Metrics JSON saved to: {json_path}")
    print(f"   ✅ All results saved successfully!\n")

# ==============================================================================
# 9. PREDICTION FUNCTION FOR NEW DATA
# ==============================================================================

def predict_new_sample():
    """
    Demonstrates how to use the saved model for new predictions.
    
    This function shows how someone would use your trained model
    to predict deflection for a new beam design.
    """
    print("🔮 Demonstrating prediction on new data...")
    
    # Load the saved model and feature names
    model = joblib.load('outputs/models/beam_deflection_rf_model.joblib')
    feature_names = joblib.load('outputs/models/feature_names.joblib')
    
    # Example new beam data (replace with actual new values)
    new_beam = {
        'Beam Length L (m)': 6.0,
        'Beam Height h (m)': 0.35,
        'Elastic Modulus E (GPa)': 200,
        'Foundation Stiffness ks (MN/m²)': 15,
        'Load Type': 1,  # Encoded: 0=Harmonic, 1=Impact
        'Load Magnitude (kN)': 50,
        'Natural Frequency (Hz)': 17.0,
        'Max Stress (MPa)': 180
    }
    
    # Convert to DataFrame with correct feature order
    new_sample_df = pd.DataFrame([new_beam])
    new_sample_df = new_sample_df[feature_names]  # Ensure correct order
    
    # Make prediction
    predicted_deflection = model.predict(new_sample_df)[0]
    
    print(f"   📝 New beam specifications:")
    for feature, value in new_beam.items():
        if feature != 'Load Type':
            print(f"      • {feature}: {value}")
        else:
            load_type_name = "Impact" if value == 1 else "Harmonic"
            print(f"      • {feature}: {load_type_name}")
    
    print(f"\n   🎯 Predicted Max Deflection: {predicted_deflection:.2f} mm")
    print(f"   ✅ Prediction completed!\n")
    
    return predicted_deflection

# ==============================================================================
# 10. MAIN EXECUTION FUNCTION
# ==============================================================================

def main():
    """
    Main function that orchestrates the entire ML pipeline.
    
    This function calls all other functions in the correct order
    to create a complete machine learning solution.
    """
    print("🚀 BEAM DEFLECTION PREDICTION PROJECT STARTED")
    print("=" * 60)
    print("Predicting maximum deflection of beams on elastic foundation")
    print("Using Random Forest Machine Learning Algorithm")
    print("=" * 60 + "\n")
    
    # Step 1: Create project structure
    create_project_structure()
    
    # Step 2: Load and explore data
    df = load_and_explore_data()
    
    # Step 3: Preprocess data
    X, y, feature_names, preprocessor = preprocess_data(df)
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Step 5: Train model
    best_model, grid_search = train_model(X_train, y_train)
    
    # Step 6: Evaluate model
    metrics = evaluate_model(best_model, X_train, X_test, y_train, y_test)
    
    # Step 7: Create visualizations
    create_visualizations(best_model, metrics, feature_names)
    
    # Step 8: Save results
    save_results(best_model, metrics, feature_names)
    
    # Step 9: Demonstrate prediction
    predict_new_sample()
    
    print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("📁 Check the 'outputs/' folder for:")
    print("   • metrics.txt - Model performance summary")
    print("   • metrics.json - Machine-readable metrics")
    print("   • models/ - Trained model files")
    print("   • figures/ - Generated plots and visualizations")
    print("=" * 60)

# ==============================================================================
# RUN THE PROJECT
# ==============================================================================

if __name__ == "__main__":
    main()