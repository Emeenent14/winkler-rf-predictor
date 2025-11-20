# 🏗️ Beam Deflection Prediction with Machine Learning

**A Random Forest approach to predict maximum deflection of beams on elastic foundations (Winkler model)**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![ML](https://img.shields.io/badge/ML-Random%20Forest-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

## 🚀 Quick Start (3 Steps)

### Step 1: Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### Step 2: Download Files
- Save `beam_winkler_random_forest.py` to your project folder
- Save `beam_winkler_dataset.json` to the same folder

### Step 3: Run the Project
```bash
python beam_winkler_random_forest.py
```

**That's it!** The script will:
- ✅ Load and process the data
- ✅ Train the Random Forest model  
- ✅ Generate performance metrics
- ✅ Create visualizations
- ✅ Save trained model for future use

## 📊 What You Get

### Generated Files:
```
outputs/
├── metrics.txt              # Model performance summary
├── metrics.json            # Machine-readable metrics  
├── figures/
│   ├── model_analysis.png      # Combined analysis plots
│   └── feature_importance_detailed.png
└── models/
    ├── beam_deflection_rf_model.joblib    # Trained model
    └── feature_names.joblib               # Feature list
```

### Sample Output:
```
🧪 TEST SET PERFORMANCE:
   • R² Score: 0.8472
   • RMSE: 1.083 mm  
   • MAE: 0.834 mm
   
🎯 Predicted Max Deflection: 8.45 mm
```

## 🎯 Project Purpose

**Engineering Problem:** Predicting beam deflection on elastic foundations is complex and time-consuming using traditional analytical methods.

**ML Solution:** Random Forest algorithm learns from 50 beam test samples to instantly predict deflection for new beam designs.

**Applications:** Bridge foundations, railway tracks, building foundations, pavement design.

## 📖 Understanding the Results

### Performance Metrics:
- **R² = 0.85** → Model explains 85% of deflection variation
- **MAE = 0.8 mm** → Average prediction error is ±0.8 mm  
- **RMSE = 1.1 mm** → Root mean square error (penalizes large errors)

### Feature Importance:
The model automatically determines which parameters most influence deflection:
1. **Beam Length** (usually most important)
2. **Foundation Stiffness** 
3. **Load Magnitude**
4. **Beam Height**
5. (And others...)

## 🔧 Using the Trained Model

Once trained, use the model for new predictions:

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('outputs/models/beam_deflection_rf_model.joblib')

# New beam data
new_beam = {
    'Beam Length L (m)': 6.5,
    'Beam Height h (m)': 0.40, 
    'Elastic Modulus E (GPa)': 210,
    'Foundation Stiffness ks (MN/m²)': 18,
    'Load Type': 1,  # 0=Harmonic, 1=Impact
    'Load Magnitude (kN)': 55,
    'Natural Frequency (Hz)': 16.5,
    'Max Stress (MPa)': 185
}

# Predict deflection
deflection = model.predict(pd.DataFrame([new_beam]))[0]
print(f"Predicted deflection: {deflection:.2f} mm")
```

## 📚 Dataset Details

**Features (Input):**
- Beam Length L (m)
- Beam Height h (m)  
- Elastic Modulus E (GPa)
- Foundation Stiffness ks (MN/m²)
- Load Type (Impact/Harmonic)
- Load Magnitude (kN)
- Natural Frequency (Hz)
- Max Stress (MPa)

**Target (Output):**
- Max Deflection (mm)

**Dataset Size:** 50 samples, no missing values

## 🎓 Final Year Project Features

✅ **Complete ML Pipeline:** Data → Model → Evaluation → Deployment  
✅ **Professional Code:** Well-commented, modular functions  
✅ **Comprehensive Analysis:** 3 main visualizations + detailed metrics  
✅ **Engineering Context:** Real-world structural engineering problem  
✅ **Reproducible:** Fixed random seeds, saved models  
✅ **Documentation:** Full project manifest and technical details  

## ⚠️ Important Notes

**Data Range Validity:** Model predictions are reliable for:
- Beam lengths: 5-8 meters
- Deflections: 5-12 mm  
- Standard concrete/steel materials

**For values outside this range, predictions may be less accurate.**

## 🐛 Troubleshooting

**Problem:** Import errors  
**Solution:** `pip install --upgrade scikit-learn pandas matplotlib`

**Problem:** File not found  
**Solution:** Ensure `beam_winkler_dataset.json` is in the same folder

**Problem:** Plots not showing  
**Solution:** Plots are automatically saved to `outputs/figures/`

## 📈 Expected Performance

**Target Metrics:**
- R² Score: ≥ 0.80  
- RMSE: ≤ 1.5 mm
- MAE: ≤ 1.0 mm

**Typical Results:**
- R² Score: ~0.84-0.88
- RMSE: ~1.0-1.2 mm  
- MAE: ~0.8-1.0 mm

## 🚀 Next Steps

1. **Run the basic project** to understand the workflow
2. **Analyze the generated plots** to interpret results  
3. **Try predicting new beam deflections** using your own data
4. **Extend the model** with additional features or algorithms
5. **Present results** using the comprehensive documentation

## 📁 Complete File List

**Required Files:**
- `beam_winkler_random_forest.py` (main script)
- `beam_winkler_dataset.json` (dataset)

**Optional Documentation:**
- `README.md` (this file)
- `PROJECT_MANIFEST.md` (comprehensive documentation)

**Auto-Generated:**
- `outputs/` folder with all results

---

**Ready to predict beam deflections with machine learning!** 🎉

*For detailed technical documentation, see PROJECT_MANIFEST.md*