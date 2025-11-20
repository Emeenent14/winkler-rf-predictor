import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Configure page
st.set_page_config(
    page_title="Enhanced Beam Deflection Predictor",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .prediction-result {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
        text-align: center;
        color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.2);
    }
    .metric-box {
        background-color: #f8f9fa;
        border-left: 4px solid #4CAF50;
        border-radius: 5px;
        padding: 15px;
        margin: 10px 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 2px solid #ffc107;
        border-radius: 10px;
        padding: 15px;
        margin: 15px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 2px solid #17a2b8;
        border-radius: 10px;
        padding: 15px;
        margin: 15px 0;
    }
    .accuracy-badge {
        background-color: #4CAF50;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

def get_base_path():
    """Get the base path where the script is located"""
    return os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model_and_features():
    """Load the trained model and feature names"""
    try:
        base_path = get_base_path()
        model_path = os.path.join(base_path, 'outputs', 'models', 'beam_deflection_rf_model.joblib')
        features_path = os.path.join(base_path, 'outputs', 'models', 'feature_names.joblib')
        
        if os.path.exists(model_path) and os.path.exists(features_path):
            model = joblib.load(model_path)
            feature_names = joblib.load(features_path)
            return model, feature_names
        else:
            return None, None
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

@st.cache_data
def load_training_data():
    """Load the original training data"""
    try:
        base_path = get_base_path()
        data_path = os.path.join(base_path, 'beam_winkler_dataset.json')
        with open(data_path, 'r') as file:
            data = json.load(file)
        return pd.DataFrame(data)
    except Exception as e:
        st.error(f"Error loading training data: {str(e)}")
        return None

@st.cache_data
def load_data_statistics():
    """Load pre-calculated data statistics for dynamic ranges"""
    try:
        base_path = get_base_path()
        stats_path = os.path.join(base_path, 'outputs', 'data_statistics.json')
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                return json.load(f)
        return None
    except Exception as e:
        st.warning(f"Could not load data statistics: {str(e)}")
        return None

def engineer_features_for_prediction(input_data):
    """
    Apply same feature engineering as training.
    This ensures prediction uses all the enhanced features.
    """
    df = pd.DataFrame([input_data])
    
    # Apply all feature engineering transformations
    b = 0.3  # Beam width assumption
    
    df['L_h_ratio'] = df['Beam Length L (m)'] / df['Beam Height h (m)']
    df['Moment_of_Inertia'] = (b * df['Beam Height h (m)']**3) / 12
    df['Flexural_Rigidity'] = df['Elastic Modulus E (GPa)'] * 1e9 * df['Moment_of_Inertia']
    df['Load_Intensity'] = df['Load Magnitude (kN)'] / df['Beam Length L (m)']
    df['Relative_Stiffness'] = (
        (df['Foundation Stiffness ks (MN/m²)'] * 1e6 * b) / 
        (4 * df['Flexural_Rigidity'])
    )**(1/4)
    df['Stress_Ratio'] = df['Max Stress (MPa)'] / df['Elastic Modulus E (GPa)']
    df['Frequency_Parameter'] = df['Natural Frequency (Hz)'] * df['Beam Length L (m)']
    df['Load_x_Length'] = df['Load Magnitude (kN)'] * df['Beam Length L (m)']
    df['Stiffness_x_Height'] = df['Foundation Stiffness ks (MN/m²)'] * df['Beam Height h (m)']
    
    return df

def validate_input_ranges(inputs, training_data):
    """Validate if inputs are within reasonable ranges"""
    warnings = []
    
    if training_data is not None:
        original_features = ['Beam Length L (m)', 'Beam Height h (m)', 'Elastic Modulus E (GPa)',
                           'Foundation Stiffness ks (MN/m²)', 'Load Magnitude (kN)',
                           'Natural Frequency (Hz)', 'Max Stress (MPa)']
        
        for param in original_features:
            if param in training_data.columns and param in inputs:
                min_val = training_data[param].min()
                max_val = training_data[param].max()
                value = inputs[param]
                
                if value < min_val * 0.9 or value > max_val * 1.1:
                    warnings.append(f"⚠️ {param}: {value} is outside typical range [{min_val:.2f}, {max_val:.2f}]")
    
    return warnings

def create_model_performance_plots(model, training_data):
    """Create comprehensive model performance visualizations"""
    plots = {}
    
    if training_data is None:
        return plots
    
    try:
        # Prepare data - apply feature engineering to training data
        df_with_features = engineer_features_for_prediction_batch(training_data)
        
        X = df_with_features.drop(columns=['Max Deflection (mm)'])
        y_actual = df_with_features['Max Deflection (mm)']
        
        # Encode Load Type if present
        if 'Load Type' in X.columns:
            X['Load Type'] = X['Load Type'].map({'Impact': 1, 'Harmonic': 0})
        
        # Get predictions
        y_pred = model.predict(X)
        residuals = y_actual - y_pred
        
        # 1. PREDICTED VS ACTUAL PLOT
        fig1 = go.Figure()
        
        fig1.add_trace(go.Scatter(
            x=y_actual,
            y=y_pred,
            mode='markers',
            name='Predictions',
            marker=dict(size=10, color='#2E86AB', opacity=0.7),
            text=[f"Actual: {a:.2f}<br>Predicted: {p:.2f}<br>Error: {a-p:.2f}" 
                  for a, p in zip(y_actual, y_pred)],
            hovertemplate='%{text}<extra></extra>'
        ))
        
        # Perfect prediction line
        min_val, max_val = y_actual.min(), y_actual.max()
        fig1.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash', width=2)
        ))
        
        fig1.update_layout(
            title="Predicted vs Actual Deflection",
            xaxis_title="Actual Max Deflection (mm)",
            yaxis_title="Predicted Max Deflection (mm)",
            showlegend=True,
            height=400
        )
        
        plots['predicted_vs_actual'] = fig1
        
        # 2. RESIDUALS DISTRIBUTION
        fig2 = go.Figure()
        
        fig2.add_trace(go.Histogram(
            x=residuals,
            nbinsx=20,
            name='Residuals',
            marker=dict(color='#A23B72', opacity=0.7),
            hovertemplate='Error Range: %{x}<br>Count: %{y}<extra></extra>'
        ))
        
        # Add mean line
        fig2.add_vline(
            x=0,
            line_dash="dash",
            line_color="green",
            line_width=2,
            annotation_text="Zero Error"
        )
        
        fig2.update_layout(
            title="Residuals Distribution (Prediction Errors)",
            xaxis_title="Residuals (Actual - Predicted) mm",
            yaxis_title="Frequency",
            showlegend=True,
            height=400
        )
        
        plots['residuals'] = fig2
        
        # 3. FEATURE IMPORTANCE
        # Get feature importance from the model
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_names = X.columns.tolist()
        elif hasattr(model, 'estimators_'):
            # For ensemble models, get from first estimator
            first_estimator = model.estimators_[0]
            if hasattr(first_estimator, 'feature_importances_'):
                importances = first_estimator.feature_importances_
                feature_names = X.columns.tolist()
            else:
                importances = None
        else:
            importances = None
        
        if importances is not None:
            # Sort by importance and take top 10
            indices = np.argsort(importances)[::-1][:10]
            sorted_features = [feature_names[i] for i in indices]
            sorted_importances = importances[indices]
            
            fig3 = go.Figure()
            
            fig3.add_trace(go.Bar(
                y=sorted_features,
                x=sorted_importances,
                orientation='h',
                marker=dict(color='#F18F01', opacity=0.8),
                text=[f'{imp:.3f}' for imp in sorted_importances],
                textposition='outside',
                hovertemplate='%{y}<br>Importance: %{x:.4f}<extra></extra>'
            ))
            
            fig3.update_layout(
                title="Top 10 Feature Importance",
                xaxis_title="Importance Score",
                yaxis_title="Features",
                showlegend=False,
                height=500,
                margin=dict(l=200)
            )
            
            plots['feature_importance'] = fig3
        
        # Calculate performance metrics
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        r2 = r2_score(y_actual, y_pred)
        rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
        mae = mean_absolute_error(y_actual, y_pred)
        
        plots['metrics'] = {
            'r2': r2,
            'rmse': rmse,
            'mae': mae
        }
        
    except Exception as e:
        st.error(f"Error creating performance plots: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
    
    return plots

def engineer_features_for_prediction_batch(df):
    """
    Apply feature engineering to entire dataframe (for training data visualization).
    """
    df_enhanced = df.copy()
    b = 0.3  # Beam width assumption
    
    df_enhanced['L_h_ratio'] = df_enhanced['Beam Length L (m)'] / df_enhanced['Beam Height h (m)']
    df_enhanced['Moment_of_Inertia'] = (b * df_enhanced['Beam Height h (m)']**3) / 12
    df_enhanced['Flexural_Rigidity'] = df_enhanced['Elastic Modulus E (GPa)'] * 1e9 * df_enhanced['Moment_of_Inertia']
    df_enhanced['Load_Intensity'] = df_enhanced['Load Magnitude (kN)'] / df_enhanced['Beam Length L (m)']
    df_enhanced['Relative_Stiffness'] = (
        (df_enhanced['Foundation Stiffness ks (MN/m²)'] * 1e6 * b) / 
        (4 * df_enhanced['Flexural_Rigidity'])
    )**(1/4)
    df_enhanced['Stress_Ratio'] = df_enhanced['Max Stress (MPa)'] / df_enhanced['Elastic Modulus E (GPa)']
    df_enhanced['Frequency_Parameter'] = df_enhanced['Natural Frequency (Hz)'] * df_enhanced['Beam Length L (m)']
    df_enhanced['Load_x_Length'] = df_enhanced['Load Magnitude (kN)'] * df_enhanced['Beam Length L (m)']
    df_enhanced['Stiffness_x_Height'] = df_enhanced['Foundation Stiffness ks (MN/m²)'] * df_enhanced['Beam Height h (m)']
    
    return df_enhanced

def create_prediction_visualization(prediction, training_data):
    """Create visualization showing prediction context"""
    if training_data is not None:
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=training_data['Max Deflection (mm)'],
            name='Training Data',
            opacity=0.7,
            nbinsx=20,
            marker_color='lightblue'
        ))
        
        fig.add_vline(
            x=prediction,
            line_dash="dash",
            line_color="red",
            line_width=3,
            annotation_text=f"Your Prediction: {prediction:.2f} mm",
            annotation_position="top"
        )
        
        fig.update_layout(
            title="Predicted Deflection in Context of Training Data",
            xaxis_title="Max Deflection (mm)",
            yaxis_title="Frequency",
            showlegend=True,
            height=400
        )
        
        return fig
    return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🗂️ Enhanced Beam Deflection Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Prediction with Advanced Feature Engineering</div>', unsafe_allow_html=True)
    
    # Load resources
    model, feature_names = load_model_and_features()
    training_data = load_training_data()
    data_stats = load_data_statistics()
    
    if model is None or feature_names is None:
        st.error("""
        🚫 **Model not found!** 
        
        Please run `beam_winkler_random_forest_enhanced.py` first to train the enhanced model.
        """)
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Model Information")
        
        # Display enhanced model metrics
        try:
            base_path = get_base_path()
            metrics_path = os.path.join(base_path, 'outputs', 'metrics.json')
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("R² Score", f"{metrics['test_r2']:.4f}", 
                         delta=f"+{(metrics['test_r2']-0.85)*100:.1f}%",
                         delta_color="normal")
            with col2:
                st.metric("RMSE", f"{metrics['test_rmse']:.2f} mm")
            
            st.metric("MAE", f"{metrics['test_mae']:.2f} mm")
            
            # Accuracy badge
            if metrics['test_r2'] >= 0.90:
                st.markdown('<div class="accuracy-badge">🏆 EXCELLENT ACCURACY</div>', unsafe_allow_html=True)
            elif metrics['test_r2'] >= 0.85:
                st.markdown('<div class="accuracy-badge">✅ HIGH ACCURACY</div>', unsafe_allow_html=True)
            
            st.markdown(f"**Model Type:** {metrics.get('model_type', 'Enhanced RF')}")
            st.markdown(f"**Updated:** {metrics.get('timestamp', 'Unknown')}")
            
        except:
            st.info("No metrics found. Train the enhanced model first.")
        
        st.markdown("---")
        st.header("📚 About Enhanced Model")
        st.markdown("""
        **New Features:**
        - ✨ 9 engineered features
        - 🤖 Ensemble learning (RF + GB)
        - 🎯 Optimized hyperparameters
        - 📊 Dynamic input ranges
        
        **Applications:**
        - Bridge foundation design
        - Railway track analysis  
        - Building foundation systems
        - Pavement engineering
        """)
        
        st.markdown("---")
        
        # Initialize session state
        if 'show_performance' not in st.session_state:
            st.session_state['show_performance'] = False
        
        # Add button to view model performance
        if st.button("📈 View Model Performance", use_container_width=True, key="show_perf_btn"):
            st.session_state['show_performance'] = not st.session_state['show_performance']
        
        st.markdown("---")
        
        # Feature importance info
        if training_data is not None:
            st.header("🔍 Data Insights")
            st.write(f"**Training samples:** {len(training_data)}")
            st.write(f"**Deflection range:** {training_data['Max Deflection (mm)'].min():.1f} - {training_data['Max Deflection (mm)'].max():.1f} mm")
    
    # Main input section
    st.header("🔧 Input Parameters")
    
    # Show Model Performance Section if requested
    if st.session_state.get('show_performance', False):
        st.markdown("---")
        st.header("📊 Model Performance Analysis")
        
        with st.spinner("Generating performance visualizations..."):
            performance_plots = create_model_performance_plots(model, training_data)
        
        if performance_plots:
            # Display metrics summary
            if 'metrics' in performance_plots:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("R² Score", f"{performance_plots['metrics']['r2']:.4f}")
                with col2:
                    st.metric("RMSE", f"{performance_plots['metrics']['rmse']:.3f} mm")
                with col3:
                    st.metric("MAE", f"{performance_plots['metrics']['mae']:.3f} mm")
            
            # Create tabs for different plots
            tab1, tab2, tab3 = st.tabs(["🎯 Predicted vs Actual", "📊 Residuals", "⭐ Feature Importance"])
            
            with tab1:
                st.markdown("""
                **What this shows:** How well the model's predictions match actual deflection values.
                - Points close to the red line = accurate predictions
                - Points far from the line = prediction errors
                """)
                if 'predicted_vs_actual' in performance_plots:
                    st.plotly_chart(performance_plots['predicted_vs_actual'], use_container_width=True)
            
            with tab2:
                st.markdown("""
                **What this shows:** Distribution of prediction errors (residuals).
                - Centered around zero = unbiased predictions
                - Narrow distribution = consistent accuracy
                - Normal distribution shape = good model behavior
                """)
                if 'residuals' in performance_plots:
                    st.plotly_chart(performance_plots['residuals'], use_container_width=True)
            
            with tab3:
                st.markdown("""
                **What this shows:** Which parameters have the most influence on deflection predictions.
                - Higher values = more important for prediction
                - Use this to understand which beam properties matter most
                """)
                if 'feature_importance' in performance_plots:
                    st.plotly_chart(performance_plots['feature_importance'], use_container_width=True)
        
        if st.button("✖ Hide Performance Analysis", key="hide_perf_btn"):
            st.session_state['show_performance'] = False
            st.rerun()
        
        st.markdown("---")
    
    # Get dynamic ranges from statistics or training data
    if data_stats is not None:
        st.success("✅ Using dynamic ranges calculated from training data")
    elif training_data is not None:
        st.info("📊 Using ranges from training data")
        data_stats = {}
        for col in ['Beam Length L (m)', 'Beam Height h (m)', 'Elastic Modulus E (GPa)',
                   'Foundation Stiffness ks (MN/m²)', 'Load Magnitude (kN)',
                   'Natural Frequency (Hz)', 'Max Stress (MPa)']:
            if col in training_data.columns:
                data_stats[col] = {
                    'min': float(training_data[col].min()),
                    'max': float(training_data[col].max()),
                    'mean': float(training_data[col].mean())
                }
    
    # Create two columns for inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Beam Properties")
        
        # Dynamic ranges with proper defaults
        if data_stats and 'Beam Length L (m)' in data_stats:
            beam_length = st.number_input(
                "Beam Length L (m)",
                min_value=float(data_stats['Beam Length L (m)']['min'] * 0.9),
                max_value=float(data_stats['Beam Length L (m)']['max'] * 1.1),
                value=float(data_stats['Beam Length L (m)']['mean']),
                step=0.1,
                help=f"Typical range: {data_stats['Beam Length L (m)']['min']:.2f} - {data_stats['Beam Length L (m)']['max']:.2f} m"
            )
        else:
            beam_length = st.number_input("Beam Length L (m)", min_value=1.0, max_value=15.0, value=6.0, step=0.1)
        
        if data_stats and 'Beam Height h (m)' in data_stats:
            beam_height = st.number_input(
                "Beam Height h (m)",
                min_value=float(data_stats['Beam Height h (m)']['min'] * 0.9),
                max_value=float(data_stats['Beam Height h (m)']['max'] * 1.1),
                value=float(data_stats['Beam Height h (m)']['mean']),
                step=0.01,
                help=f"Typical range: {data_stats['Beam Height h (m)']['min']:.2f} - {data_stats['Beam Height h (m)']['max']:.2f} m"
            )
        else:
            beam_height = st.number_input("Beam Height h (m)", min_value=0.1, max_value=2.0, value=0.35, step=0.01)
        
        if data_stats and 'Elastic Modulus E (GPa)' in data_stats:
            elastic_modulus = st.number_input(
                "Elastic Modulus E (GPa)",
                min_value=int(data_stats['Elastic Modulus E (GPa)']['min'] * 0.9),
                max_value=int(data_stats['Elastic Modulus E (GPa)']['max'] * 1.1),
                value=int(data_stats['Elastic Modulus E (GPa)']['mean']),
                step=5,
                help=f"Typical range: {data_stats['Elastic Modulus E (GPa)']['min']:.0f} - {data_stats['Elastic Modulus E (GPa)']['max']:.0f} GPa"
            )
        else:
            elastic_modulus = st.number_input("Elastic Modulus E (GPa)", min_value=10, max_value=300, value=200, step=5)
        
        if data_stats and 'Foundation Stiffness ks (MN/m²)' in data_stats:
            foundation_stiffness = st.number_input(
                "Foundation Stiffness ks (MN/m²)",
                min_value=int(data_stats['Foundation Stiffness ks (MN/m²)']['min'] * 0.9),
                max_value=int(data_stats['Foundation Stiffness ks (MN/m²)']['max'] * 1.1),
                value=int(data_stats['Foundation Stiffness ks (MN/m²)']['mean']),
                step=1,
                help=f"Typical range: {data_stats['Foundation Stiffness ks (MN/m²)']['min']:.0f} - {data_stats['Foundation Stiffness ks (MN/m²)']['max']:.0f} MN/m²"
            )
        else:
            foundation_stiffness = st.number_input("Foundation Stiffness ks (MN/m²)", min_value=1, max_value=50, value=15, step=1)
    
    with col2:
        st.subheader("Loading Conditions")
        
        load_type = st.selectbox(
            "Load Type",
            options=["Impact", "Harmonic"],
            help="Type of loading applied to the beam"
        )
        
        if data_stats and 'Load Magnitude (kN)' in data_stats:
            load_magnitude = st.number_input(
                "Load Magnitude (kN)",
                min_value=int(data_stats['Load Magnitude (kN)']['min'] * 0.9),
                max_value=int(data_stats['Load Magnitude (kN)']['max'] * 1.1),
                value=int(data_stats['Load Magnitude (kN)']['mean']),
                step=1,
                help=f"Typical range: {data_stats['Load Magnitude (kN)']['min']:.0f} - {data_stats['Load Magnitude (kN)']['max']:.0f} kN"
            )
        else:
            load_magnitude = st.number_input("Load Magnitude (kN)", min_value=1, max_value=200, value=50, step=1)
        
        if data_stats and 'Natural Frequency (Hz)' in data_stats:
            natural_frequency = st.number_input(
                "Natural Frequency (Hz)",
                min_value=float(data_stats['Natural Frequency (Hz)']['min'] * 0.9),
                max_value=float(data_stats['Natural Frequency (Hz)']['max'] * 1.1),
                value=float(data_stats['Natural Frequency (Hz)']['mean']),
                step=0.1,
                help=f"Typical range: {data_stats['Natural Frequency (Hz)']['min']:.1f} - {data_stats['Natural Frequency (Hz)']['max']:.1f} Hz"
            )
        else:
            natural_frequency = st.number_input("Natural Frequency (Hz)", min_value=1.0, max_value=50.0, value=17.0, step=0.1)
        
        if data_stats and 'Max Stress (MPa)' in data_stats:
            max_stress = st.number_input(
                "Max Stress (MPa)",
                min_value=int(data_stats['Max Stress (MPa)']['min'] * 0.9),
                max_value=int(data_stats['Max Stress (MPa)']['max'] * 1.1),
                value=int(data_stats['Max Stress (MPa)']['mean']),
                step=5,
                help=f"Typical range: {data_stats['Max Stress (MPa)']['min']:.0f} - {data_stats['Max Stress (MPa)']['max']:.0f} MPa"
            )
        else:
            max_stress = st.number_input("Max Stress (MPa)", min_value=10, max_value=500, value=180, step=5)
    
    # Prediction button
    st.markdown("---")
    if st.button("🎯 Predict Deflection with Enhanced Model", type="primary", use_container_width=True):
        
        # Prepare input data
        load_type_encoded = 1 if load_type == "Impact" else 0
        
        input_data = {
            'Beam Length L (m)': beam_length,
            'Beam Height h (m)': beam_height,
            'Elastic Modulus E (GPa)': elastic_modulus,
            'Foundation Stiffness ks (MN/m²)': foundation_stiffness,
            'Load Type': load_type_encoded,
            'Load Magnitude (kN)': load_magnitude,
            'Natural Frequency (Hz)': natural_frequency,
            'Max Stress (MPa)': max_stress
        }
        
        # Validate ranges
        warnings = validate_input_ranges(input_data, training_data)
        if warnings:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.warning("⚠️ **Input Validation:**")
            for warning in warnings:
                st.write(warning)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Apply feature engineering
        input_df_engineered = engineer_features_for_prediction(input_data)
        
        # Ensure correct feature order
        input_df_engineered = input_df_engineered[feature_names]
        
        # Make prediction
        try:
            with st.spinner("🔮 Running enhanced prediction..."):
                prediction = model.predict(input_df_engineered)[0]
            
            # Display result
            st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
            st.markdown(f"""
            ## 🎯 Enhanced Prediction Result
            
            ### **Maximum Deflection: {prediction:.3f} mm**
            
            <small>Generated with feature-engineered ensemble model</small><br>
            <small>{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</small>
            """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Visualization
            fig = create_prediction_visualization(prediction, training_data)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            
            # Engineering interpretation
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.metric("Slenderness Ratio", f"{beam_length/beam_height:.1f}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                st.metric("Load Intensity", f"{load_magnitude/beam_length:.1f} kN/m")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-box">', unsafe_allow_html=True)
                category = "Low" if prediction < 7 else ("Moderate" if prediction < 10 else "High")
                st.metric("Deflection Level", category)
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Recommendations
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("### 💡 Engineering Recommendations")
            if prediction > 10:
                st.warning("⚠️ **High deflection detected.** Consider:\n- Increasing beam height\n- Using stiffer material\n- Improving foundation support")
            elif prediction < 6:
                st.info("✅ **Low deflection.** Design is conservative and safe.")
            else:
                st.success("✅ **Moderate deflection.** Design within acceptable range.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            st.info("Make sure you've trained the enhanced model with feature engineering.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Enhanced Beam Deflection Predictor v2.0** | Built with Streamlit, Random Forest & Gradient Boosting  
    *Featuring advanced feature engineering and dynamic input ranges*
    """)

if __name__ == "__main__":
    main()