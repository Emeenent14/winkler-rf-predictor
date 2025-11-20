# ==============================================================================
# ENHANCED BEAM DYNAMIC RESPONSE PREDICTION - IMPROVED ACCURACY VERSION
# ==============================================================================
# NEW FEATURES:
# - Feature Engineering for better accuracy
# - Expanded hyperparameter search space
# - Gradient Boosting ensemble
# - Statistical analysis for insights
# - Cross-validation improvements
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ==============================================================================
# 1. ENHANCED FEATURE ENGINEERING
# ==============================================================================

def engineer_features(df):
    """
    Creates derived features to improve model accuracy.
    
    New Features:
    - L/h ratio: Slenderness of beam
    - EI: Flexural rigidity
    - Load intensity: Load per unit length
    - Normalized frequency: Frequency relative to beam properties
    """
    print("🔬 Engineering advanced features...")
    
    df_enhanced = df.copy()
    
    # 1. Slenderness ratio (beam length to height)
    df_enhanced['L_h_ratio'] = df_enhanced['Beam Length L (m)'] / df_enhanced['Beam Height h (m)']
    
    # 2. Moment of inertia (approximate for rectangular beam: I = b*h³/12, assume b=0.3m)
    b = 0.3  # Assumed width in meters
    df_enhanced['Moment_of_Inertia'] = (b * df_enhanced['Beam Height h (m)']**3) / 12
    
    # 3. Flexural rigidity (EI)
    df_enhanced['Flexural_Rigidity'] = df_enhanced['Elastic Modulus E (GPa)'] * 1e9 * df_enhanced['Moment_of_Inertia']
    
    # 4. Load intensity (load per unit length)
    df_enhanced['Load_Intensity'] = df_enhanced['Load Magnitude (kN)'] / df_enhanced['Beam Length L (m)']
    
    # 5. Relative foundation stiffness (characteristic length)
    # λ = (ks * b / 4EI)^(1/4) - important for beam on elastic foundation
    df_enhanced['Relative_Stiffness'] = (
        (df_enhanced['Foundation Stiffness ks (MN/m²)'] * 1e6 * b) / 
        (4 * df_enhanced['Flexural_Rigidity'])
    )**(1/4)
    
    # 6. Stress-to-modulus ratio
    df_enhanced['Stress_Ratio'] = df_enhanced['Max Stress (MPa)'] / df_enhanced['Elastic Modulus E (GPa)']
    
    # 7. Frequency parameter (normalized)
    df_enhanced['Frequency_Parameter'] = df_enhanced['Natural Frequency (Hz)'] * df_enhanced['Beam Length L (m)']
    
    # 8. Interaction terms
    df_enhanced['Load_x_Length'] = df_enhanced['Load Magnitude (kN)'] * df_enhanced['Beam Length L (m)']
    df_enhanced['Stiffness_x_Height'] = df_enhanced['Foundation Stiffness ks (MN/m²)'] * df_enhanced['Beam Height h (m)']
    
    print(f"   ✅ Created {len(df_enhanced.columns) - len(df.columns)} new features")
    print(f"   📊 Total features: {len(df_enhanced.columns)}")
    
    # Show correlation with target (only for numeric columns)
    target_col = 'Max Deflection (mm)'
    if target_col in df_enhanced.columns:
        # Select only numeric columns for correlation
        numeric_df = df_enhanced.select_dtypes(include=[np.number])
        if target_col in numeric_df.columns:
            correlations = numeric_df.corr()[target_col].abs().sort_values(ascending=False)
            print(f"\n   🎯 Top 5 features correlated with deflection:")
            count = 0
            for feat, corr in correlations.items():
                if feat != target_col and count < 5:
                    print(f"      {count+1}. {feat}: {corr:.3f}")
                    count += 1
    
    print()
    return df_enhanced

# ==============================================================================
# 2. DATA STATISTICS FOR DYNAMIC RANGES
# ==============================================================================

def calculate_data_statistics(df):
    """
    Calculate statistics for dynamic UI ranges.
    Only calculate for original input features (not engineered ones).
    """
    print("📊 Calculating data statistics for dynamic ranges...")
    
    stats = {}
    # Only include original features that users will input
    original_features = [
        'Beam Length L (m)', 'Beam Height h (m)', 'Elastic Modulus E (GPa)',
        'Foundation Stiffness ks (MN/m²)', 'Load Magnitude (kN)',
        'Natural Frequency (Hz)', 'Max Stress (MPa)'
    ]
    
    for col in original_features:
        if col in df.columns:
            stats[col] = {
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'median': float(df[col].median()),
                'q25': float(df[col].quantile(0.25)),
                'q75': float(df[col].quantile(0.75))
            }
    
    # Save to JSON for use in Streamlit
    with open('outputs/data_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"   ✅ Statistics calculated for {len(stats)} original input features")
    print(f"   💾 Saved to outputs/data_statistics.json\n")
    
    return stats

# ==============================================================================
# 3. PROJECT SETUP
# ==============================================================================

def create_project_structure():
    print("🗂️  Setting up project structure...")
    directories = ['data', 'outputs', 'outputs/figures', 'outputs/models']
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"   ✓ Created directory: {directory}")
        else:
            print(f"   ✓ Directory exists: {directory}")
    print("   🎯 Project structure ready!\n")

# ==============================================================================
# 4. DATA LOADING
# ==============================================================================

def load_and_explore_data():
    print("📊 Loading and exploring dataset...")
    with open('beam_winkler_dataset.json', 'r') as file:
        data = json.load(file)
    df = pd.DataFrame(data)
    
    print(f"   ✓ Dataset loaded successfully!")
    print(f"   📏 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"\n📈 Dataset Overview:")
    print(df.info())
    print(f"\n📊 Statistical Summary:")
    print(df.describe().round(2))
    
    missing_values = df.isnull().sum()
    if missing_values.any():
        print(f"\n⚠️  Missing Values:")
        print(missing_values[missing_values > 0])
    else:
        print(f"\n✅ No missing values found!")
    
    return df

# ==============================================================================
# 5. PREPROCESSING
# ==============================================================================

def preprocess_data(df):
    print("🔧 Preprocessing data...")
    target_column = 'Max Deflection (mm)'
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    print(f"   🎯 Target variable: {target_column}")
    print(f"   🔢 Number of features: {X.shape[1]}")
    print(f"   📊 Target statistics: Min={y.min():.2f}, Max={y.max():.2f}, Mean={y.mean():.2f}")
    
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    if categorical_features:
        le = LabelEncoder()
        for col in categorical_features:
            X[col] = le.fit_transform(X[col])
            print(f"   🔄 Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    feature_names = X.columns.tolist()
    print(f"   ✅ Preprocessing completed!\n")
    
    return X, y, feature_names

# ==============================================================================
# 6. TRAIN-TEST SPLIT
# ==============================================================================

def split_data(X, y):
    print("🔀 Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True
    )
    print(f"   📊 Training set: {X_train.shape[0]} samples")
    print(f"   🧪 Testing set: {X_test.shape[0]} samples")
    print(f"   ✅ Data splitting completed!\n")
    return X_train, X_test, y_train, y_test

# ==============================================================================
# 7. ENHANCED MODEL TRAINING
# ==============================================================================

def train_enhanced_model(X_train, y_train):
    """
    Train with expanded hyperparameter space and ensemble methods.
    """
    print("🤖 Training ENHANCED model with expanded hyperparameter tuning...")
    
    # EXPANDED hyperparameter grid for better accuracy
    param_distributions = {
        'n_estimators': [200, 300, 400, 500],
        'max_depth': [None, 15, 20, 25, 30],
        'min_samples_split': [2, 3, 5, 7],
        'min_samples_leaf': [1, 2, 3],
        'max_features': ['sqrt', 'log2', 0.6, 0.8, 1.0],
        'bootstrap': [True, False],
        'max_samples': [0.7, 0.8, 0.9, None]
    }
    
    rf_model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    
    # Use RandomizedSearchCV for efficiency with large parameter space
    random_search = RandomizedSearchCV(
        estimator=rf_model,
        param_distributions=param_distributions,
        n_iter=50,  # Try 50 random combinations
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=1,
        random_state=RANDOM_STATE
    )
    
    random_search.fit(X_train, y_train)
    best_rf = random_search.best_estimator_
    
    print(f"   🏆 Best Random Forest hyperparameters:")
    for param, value in random_search.best_params_.items():
        print(f"      • {param}: {value}")
    print(f"   📊 Best CV R² score: {random_search.best_score_:.4f}")
    
    # Also train Gradient Boosting for ensemble
    print(f"\n   🌳 Training Gradient Boosting model...")
    gb_model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=3,
        min_samples_leaf=2,
        subsample=0.8,
        random_state=RANDOM_STATE
    )
    gb_model.fit(X_train, y_train)
    
    # Create voting ensemble
    print(f"\n   🤝 Creating ensemble model...")
    ensemble_model = VotingRegressor([
        ('rf', best_rf),
        ('gb', gb_model)
    ])
    ensemble_model.fit(X_train, y_train)
    
    print(f"   ✅ Enhanced model training completed!\n")
    
    return ensemble_model, best_rf, gb_model, random_search

# ==============================================================================
# 8. MODEL EVALUATION
# ==============================================================================

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name="Model"):
    print(f"🔍 Evaluating {model_name} performance...")
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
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
    
    print(f"   📊 TRAINING SET:")
    print(f"      • R² Score: {train_r2:.4f}")
    print(f"      • RMSE: {train_rmse:.3f} mm")
    print(f"      • MAE: {train_mae:.3f} mm")
    
    print(f"\n   🧪 TEST SET:")
    print(f"      • R² Score: {test_r2:.4f}")
    print(f"      • RMSE: {test_rmse:.3f} mm")
    print(f"      • MAE: {test_mae:.3f} mm")
    
    r2_diff = train_r2 - test_r2
    if r2_diff > 0.1:
        print(f"\n   ⚠️  Potential overfitting (R² diff: {r2_diff:.3f})")
    else:
        print(f"\n   ✅ Good generalization (R² diff: {r2_diff:.3f})")
    
    print()
    return metrics

# ==============================================================================
# 9. VISUALIZATION
# ==============================================================================

def create_visualizations(model, metrics, feature_names):
    print("📈 Creating enhanced visualizations...")
    plt.style.use('default')
    sns.set_palette("husl")
    
    fig = plt.figure(figsize=(18, 6))
    
    # Plot 1: Predicted vs Actual
    plt.subplot(1, 3, 1)
    plt.scatter(metrics['y_train_actual'], metrics['y_train_pred'], 
               alpha=0.7, color='blue', label=f"Training (R² = {metrics['train_r2']:.3f})")
    plt.scatter(metrics['y_test_actual'], metrics['y_test_pred'], 
               alpha=0.8, color='red', label=f"Test (R² = {metrics['test_r2']:.3f})")
    
    min_val = min(min(metrics['y_train_actual']), min(metrics['y_test_actual']))
    max_val = max(max(metrics['y_train_actual']), max(metrics['y_test_actual']))
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.75, label='Perfect')
    
    plt.xlabel('Actual Max Deflection (mm)')
    plt.ylabel('Predicted Max Deflection (mm)')
    plt.title('Predicted vs Actual - Enhanced Model')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Residuals
    plt.subplot(1, 3, 2)
    train_residuals = metrics['y_train_actual'] - metrics['y_train_pred']
    test_residuals = metrics['y_test_actual'] - metrics['y_test_pred']
    
    plt.hist(train_residuals, bins=8, alpha=0.6, color='blue', label='Training')
    plt.hist(test_residuals, bins=6, alpha=0.6, color='red', label='Test')
    plt.axvline(x=0, color='green', linestyle='--', linewidth=2)
    plt.xlabel('Residuals (mm)')
    plt.ylabel('Frequency')
    plt.title('Residuals Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Feature Importance (for RF component)
    plt.subplot(1, 3, 3)
    if hasattr(model, 'estimators_'):
        # For VotingRegressor, get RF component
        rf_component = model.estimators_[0] if hasattr(model.estimators_[0], 'feature_importances_') else model.estimators_[1]
        importances = rf_component.feature_importances_
    elif hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        importances = np.zeros(len(feature_names))
    
    indices = np.argsort(importances)[::-1][:10]  # Top 10
    plt.barh(range(len(indices)), importances[indices], color='skyblue', alpha=0.8)
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance')
    plt.title('Top 10 Feature Importance')
    plt.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('outputs/figures/model_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"   💾 Visualizations saved to 'outputs/figures/'")
    print(f"   ✅ Visualization completed!\n")

# ==============================================================================
# 10. SAVE RESULTS
# ==============================================================================

def save_results(model, metrics, feature_names):
    print("💾 Saving enhanced model and results...")
    
    joblib.dump(model, 'outputs/models/beam_deflection_rf_model.joblib')
    joblib.dump(feature_names, 'outputs/models/feature_names.joblib')
    
    metrics_to_save = {
        'train_r2': float(metrics['train_r2']),
        'train_rmse': float(metrics['train_rmse']),
        'train_mae': float(metrics['train_mae']),
        'test_r2': float(metrics['test_r2']),
        'test_rmse': float(metrics['test_rmse']),
        'test_mae': float(metrics['test_mae']),
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_type': 'Enhanced Ensemble (RF + GB)'
    }
    
    with open('outputs/metrics.json', 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    
    with open('outputs/metrics.txt', 'w') as f:
        f.write("ENHANCED BEAM DEFLECTION PREDICTION - MODEL PERFORMANCE\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model Type: {metrics_to_save['model_type']}\n")
        f.write(f"Generated: {metrics_to_save['timestamp']}\n\n")
        f.write("TEST SET PERFORMANCE:\n")
        f.write(f"  R² Score: {metrics_to_save['test_r2']:.4f}\n")
        f.write(f"  RMSE: {metrics_to_save['test_rmse']:.3f} mm\n")
        f.write(f"  MAE: {metrics_to_save['test_mae']:.3f} mm\n")
    
    print(f"   ✅ All results saved!\n")

# ==============================================================================
# 11. MAIN EXECUTION
# ==============================================================================

def main():
    print("🚀 ENHANCED BEAM DEFLECTION PREDICTION - IMPROVED ACCURACY")
    print("=" * 60)
    print("New Features: Feature Engineering + Ensemble Methods")
    print("=" * 60 + "\n")
    
    create_project_structure()
    df = load_and_explore_data()
    
    # NEW: Feature engineering
    df_enhanced = engineer_features(df)
    
    # NEW: Calculate statistics for dynamic UI
    stats = calculate_data_statistics(df)
    
    X, y, feature_names = preprocess_data(df_enhanced)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Train enhanced ensemble model
    ensemble_model, rf_model, gb_model, search = train_enhanced_model(X_train, y_train)
    
    # Compare all models
    print("📊 COMPARING MODEL PERFORMANCE:\n")
    rf_metrics = evaluate_model(rf_model, X_train, X_test, y_train, y_test, "Random Forest")
    gb_metrics = evaluate_model(gb_model, X_train, X_test, y_train, y_test, "Gradient Boosting")
    ensemble_metrics = evaluate_model(ensemble_model, X_train, X_test, y_train, y_test, "Ensemble")
    
    # Use best model
    best_metrics = ensemble_metrics if ensemble_metrics['test_r2'] >= rf_metrics['test_r2'] else rf_metrics
    best_model = ensemble_model if ensemble_metrics['test_r2'] >= rf_metrics['test_r2'] else rf_model
    
    create_visualizations(best_model, best_metrics, feature_names)
    save_results(best_model, best_metrics, feature_names)
    
    print("🎉 ENHANCED MODEL TRAINING COMPLETED!")
    print(f"🏆 Best Test R² Score: {best_metrics['test_r2']:.4f}")
    print(f"📊 Improvement Target: ≥0.90 R² (vs original ~0.85)")
    print("=" * 60)

if __name__ == "__main__":
    main()