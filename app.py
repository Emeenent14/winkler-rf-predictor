import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# Optional matplotlib import with error handling
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    st.warning("Matplotlib not available. Using Plotly for all visualizations.")

# Configure page
st.set_page_config(
    page_title="Beam Deflection Predictor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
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
        background-color: #e8f5e8;
        border: 2px solid #4CAF50;
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
        text-align: center;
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
</style>
""", unsafe_allow_html=True)

def get_base_path():
    """Get the base path where the script is located"""
    return os.path.dirname(os.path.abspath(__file__))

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

def load_training_data():
    """Load the original training data for reference ranges"""
    try:
        base_path = get_base_path()
        data_path = os.path.join(base_path, 'beam_winkler_dataset.json')
        
        with open(data_path, 'r') as file:
            data = json.load(file)
        return pd.DataFrame(data)
    except Exception as e:
        st.error(f"Error loading training data: {str(e)}")
        return None

def validate_input_ranges(inputs, training_data):
    """Validate if inputs are within reasonable ranges based on training data"""
    warnings = []
    
    if training_data is not None:
        ranges = {
            'Beam Length L (m)': (training_data['Beam Length L (m)'].min(), training_data['Beam Length L (m)'].max()),
            'Beam Height h (m)': (training_data['Beam Height h (m)'].min(), training_data['Beam Height h (m)'].max()),
            'Elastic Modulus E (GPa)': (training_data['Elastic Modulus E (GPa)'].min(), training_data['Elastic Modulus E (GPa)'].max()),
            'Foundation Stiffness ks (MN/m²)': (training_data['Foundation Stiffness ks (MN/m²)'].min(), training_data['Foundation Stiffness ks (MN/m²)'].max()),
            'Load Magnitude (kN)': (training_data['Load Magnitude (kN)'].min(), training_data['Load Magnitude (kN)'].max()),
            'Natural Frequency (Hz)': (training_data['Natural Frequency (Hz)'].min(), training_data['Natural Frequency (Hz)'].max()),
            'Max Stress (MPa)': (training_data['Max Stress (MPa)'].min(), training_data['Max Stress (MPa)'].max())
        }
        
        for param, value in inputs.items():
            if param in ranges:
                min_val, max_val = ranges[param]
                if value < min_val or value > max_val:
                    warnings.append(f"⚠️ {param}: {value} is outside training range [{min_val:.2f}, {max_val:.2f}]")
    
    return warnings

def create_prediction_visualization(prediction, training_data):
    """Create visualization showing where the prediction falls relative to training data"""
    if training_data is not None:
        fig = go.Figure()
        
        # Add histogram of training data deflections
        fig.add_trace(go.Histogram(
            x=training_data['Max Deflection (mm)'],
            name='Training Data Distribution',
            opacity=0.7,
            nbinsx=15
        ))
        
        # Add vertical line for prediction
        fig.add_vline(
            x=prediction,
            line_dash="dash",
            line_color="red",
            line_width=3,
            annotation_text=f"Prediction: {prediction:.2f} mm"
        )
        
        fig.update_layout(
            title="Predicted Deflection vs Training Data Distribution",
            xaxis_title="Max Deflection (mm)",
            yaxis_title="Frequency",
            showlegend=True
        )
        
        return fig
    return None

def create_model_performance_plots(model, training_data):
    """Create comprehensive model performance visualizations"""
    plots = {}
    
    if training_data is None:
        return plots
    
    try:
        # Prepare data for predictions
        X = training_data.drop(columns=['Max Deflection (mm)'])
        y_actual = training_data['Max Deflection (mm)']
        
        # Encode Load Type
        X_encoded = X.copy()
        if 'Load Type' in X_encoded.columns:
            X_encoded['Load Type'] = X_encoded['Load Type'].map({'Impact': 1, 'Harmonic': 0})
        
        # Get predictions
        y_pred = model.predict(X_encoded)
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
            nbinsx=15,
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
        feature_names = X_encoded.columns.tolist()
        importances = model.feature_importances_
        
        # Sort by importance
        indices = np.argsort(importances)[::-1]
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
            title="Feature Importance (Most Influential Parameters)",
            xaxis_title="Importance Score",
            yaxis_title="Features",
            showlegend=False,
            height=500,
            margin=dict(l=250)  # More space for feature names
        )
        
        plots['feature_importance'] = fig3
        
        # Calculate performance metrics for display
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
    
    return plots

def main():
    # Header
    st.markdown('<h1 class="main-header">🏗️ Beam Deflection Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Machine Learning Prediction for Beams on Elastic Foundation (Winkler Model)</div>', unsafe_allow_html=True)
    
    # Load model and data
    model, feature_names = load_model_and_features()
    training_data = load_training_data()
    
    if model is None or feature_names is None:
        st.error("""
        🚫 **Model not found!** 
        
        Please ensure you have:
        1. Run `beam_winkler_random_forest.py` first to train the model
        2. The `outputs/models/` directory contains the trained model files
        """)
        return
    
    # Sidebar for model information
    with st.sidebar:
        st.header("📊 Model Information")
        
        # Load and display metrics if available
        try:
            base_path = get_base_path()
            metrics_path = os.path.join(base_path, 'outputs', 'metrics.json')
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            st.metric("R² Score", f"{metrics['test_r2']:.4f}")
            st.metric("RMSE", f"{metrics['test_rmse']:.3f} mm")
            st.metric("MAE", f"{metrics['test_mae']:.3f} mm")
            
            st.markdown(f"**Model trained:** {metrics.get('timestamp', 'Unknown')}")
            
        except:
            st.info("No metrics file found. Run the training script first.")
        
        st.markdown("---")
        st.header("📚 About")
        st.markdown("""
        This tool predicts the maximum deflection of beams resting on elastic foundations using the Winkler model.
        
        **Applications:**
        - Bridge foundation design
        - Railway track analysis  
        - Building foundation systems
        - Pavement engineering
        """)
        
        st.markdown("---")
        
        # Add button to view model performance
        if st.button("📈 View Model Performance", use_container_width=True):
            st.session_state['show_performance'] = True
    
    # Main input section
    st.header("🔧 Input Parameters")
    
    # Show Model Performance Section if requested
    if 'show_performance' not in st.session_state:
        st.session_state['show_performance'] = False
    
    if st.session_state['show_performance']:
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
        
        if st.button("✖ Hide Performance Analysis"):
            st.session_state['show_performance'] = False
            st.rerun()
        
        st.markdown("---")
    
    # Create two columns for inputs
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Beam Properties")
        
        beam_length = st.number_input(
            "Beam Length L (m)",
            min_value=1.0,
            max_value=15.0,
            value=6.0,
            step=0.1,
            help="Overall span of the beam"
        )
        
        beam_height = st.number_input(
            "Beam Height h (m)",
            min_value=0.1,
            max_value=2.0,
            value=0.35,
            step=0.01,
            help="Cross-sectional height of the beam"
        )
        
        elastic_modulus = st.number_input(
            "Elastic Modulus E (GPa)",
            min_value=10,
            max_value=300,
            value=200,
            step=5,
            help="Material stiffness (Concrete ~30 GPa, Steel ~200 GPa)"
        )
        
        foundation_stiffness = st.number_input(
            "Foundation Stiffness ks (MN/m²)",
            min_value=1,
            max_value=50,
            value=15,
            step=1,
            help="Winkler foundation spring constant"
        )
    
    with col2:
        st.subheader("Loading Conditions")
        
        load_type = st.selectbox(
            "Load Type",
            options=["Impact", "Harmonic"],
            help="Type of loading applied to the beam"
        )
        
        load_magnitude = st.number_input(
            "Load Magnitude (kN)",
            min_value=1,
            max_value=200,
            value=50,
            step=1,
            help="Magnitude of applied force"
        )
        
        natural_frequency = st.number_input(
            "Natural Frequency (Hz)",
            min_value=1.0,
            max_value=50.0,
            value=17.0,
            step=0.1,
            help="Fundamental vibration frequency of the beam"
        )
        
        max_stress = st.number_input(
            "Max Stress (MPa)",
            min_value=10,
            max_value=500,
            value=180,
            step=5,
            help="Maximum stress in the beam"
        )
    
    # Prediction button
    st.markdown("---")
    if st.button("🎯 Predict Deflection", type="primary", use_container_width=True):
        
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
        
        # Validate input ranges
        warnings = validate_input_ranges(input_data, training_data)
        
        if warnings:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.warning("⚠️ **Input Validation Warnings:**")
            for warning in warnings:
                st.write(warning)
            st.write("Predictions may be less accurate for values outside the training range.")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Create DataFrame with correct feature order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[feature_names]  # Ensure correct column order
        
        # Make prediction
        try:
            prediction = model.predict(input_df)[0]
            
            # Display prediction result
            st.markdown('<div class="prediction-result">', unsafe_allow_html=True)
            st.markdown(f"""
            ## 🎯 Prediction Result
            
            ### **Maximum Deflection: {prediction:.2f} mm**
            
            *Generated at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
            """)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Create visualization
            fig = create_prediction_visualization(prediction, training_data)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            
            # Engineering interpretation
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("### 📐 Engineering Interpretation")
            
            # Deflection categories
            if prediction < 5:
                category = "Very Low"
                color = "green"
            elif prediction < 8:
                category = "Moderate"
                color = "orange"
            elif prediction < 12:
                category = "High"
                color = "red"
            else:
                category = "Very High"
                color = "darkred"
            
            st.markdown(f"""
            - **Deflection Category:** <span style="color:{color}; font-weight:bold">{category}</span>
            - **Beam Length to Deflection Ratio:** L/δ = {beam_length*1000/prediction:.0f}
            - **Relative Stiffness:** EI/ks ratio affects overall response
            """, unsafe_allow_html=True)
            
            # Recommendations
            if prediction > 10:
                st.warning("💡 **Recommendation:** High deflection detected. Consider increasing beam stiffness or foundation support.")
            elif prediction < 3:
                st.info("✓ **Note:** Very low deflection suggests conservative design.")
            else:
                st.success("✓ **Result:** Deflection within typical engineering range.")
                
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Input summary
            with st.expander("📋 View Input Summary"):
                summary_df = pd.DataFrame({
                    'Parameter': list(input_data.keys()) + ['Load Type (Original)'],
                    'Value': list(input_data.values())[:-1] + [input_data['Load Type']] + [load_type],
                    'Unit': ['m', 'm', 'GPa', 'MN/m²', 'Encoded', 'kN', 'Hz', 'MPa', 'Text']
                })
                st.dataframe(summary_df, use_container_width=True)
        
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Beam Deflection Predictor** | Built with Streamlit & Random Forest ML  
    *For educational and engineering analysis purposes*
    """)

if __name__ == "__main__":
    main()