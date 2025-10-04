# 🪐 Exoplanet-AI: NASA Space Apps Challenge

**A World Away – Hunting for Exoplanets with AI**

This project trains machine learning models on the Kepler KOI (Kepler Objects of Interest) dataset to classify exoplanet candidates as **Confirmed** or **False Positive**. The system integrates scientific analysis, model explainability, and generative visualization into an interactive Streamlit application.

---

## 🎯 Project Overview

The goal is to build an end-to-end AI pipeline that:
- Downloads and preprocesses NASA Kepler mission data
- Engineers relevant features from light curve and stellar parameters
- Trains calibrated classifiers with high precision/recall
- Provides model explainability via SHAP or LIME
- Generates interactive visualizations of exoplanet characteristics
- Deploys a user-friendly web interface for exploration and inference

---

## 📊 Dataset Sources

### 🛸 **NEW: Multi-Dataset Support!**
The app now supports **three NASA mission datasets** with dynamic switching:

### 1. **Kepler KOI** (Default)
- **Kepler Objects of Interest** catalog - primary training set
- Source: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative)
- Contains: ~9,500 candidates with disposition labels (2009-2013)

### 2. **TESS TOI** (NEW!)
- **TESS Objects of Interest** - latest discoveries
- Source: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI)
- Contains: Thousands of candidates and growing (2018-present)

### 3. **K2 Planets and Candidates** (NEW!)
- **K2 Mission** extended observations - different sky fields
- Source: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc)
- Contains: ~800 candidates (2014-2018)

All datasets are accessed via the NASA Exoplanet Archive TAP service with automatic caching.

---

## 🚀 Pipeline Phases

### 1. Data Acquisition
- Fetch KOI, K2, and TESS datasets from NASA APIs
- Handle missing values and outliers
- Split into train/validation/test sets

### 2. Feature Extraction
- Light curve statistics (depth, duration, SNR)
- Stellar parameters (temperature, radius, metallicity)
- Orbital characteristics (period, semi-major axis)
- Derived features (transit probability, stellar density)

### 3. Model Training & Evaluation
- Baseline models: Logistic Regression, Random Forest, XGBoost
- Handle class imbalance with SMOTE or class weights
- Hyperparameter tuning via GridSearchCV
- Evaluation metrics: Precision, Recall, F1, ROC-AUC

### 4. Calibration & Explainability
- Probability calibration (Platt scaling, isotonic regression)
- Feature importance analysis
- SHAP values for model interpretability
- Confusion matrix and classification reports

### 5. Visualization
- Interactive plots with Plotly (orbital diagrams, feature distributions)
- Procedural rendering of exoplanet systems
- Generative art based on planetary parameters
- Light curve visualization

---

## 📁 Project Structure

```
exoplanet-ai/
├── data/                     # Raw and cleaned datasets
│   ├── README.md             # Dataset documentation
│   └── .gitkeep
├── notebooks/                # Jupyter notebooks for EDA
│   └── exploratory_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data/                 # Data download and preprocessing
│   │   ├── __init__.py
│   │   ├── download.py
│   │   └── preprocess.py
│   ├── features/             # Feature engineering
│   │   ├── __init__.py
│   │   └── engineering.py
│   ├── models/               # Model training and evaluation
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── explainability.py
│   ├── visualization/        # Plotting and rendering
│   │   ├── __init__.py
│   │   └── plots.py
│   └── app/                  # Web application
│       ├── __init__.py
│       └── streamlit_app.py
├── models/                   # Saved model artifacts
│   └── .gitkeep
├── tests/                    # Unit tests
│   ├── __init__.py
│   └── test_features.py
├── scripts/                  # Executable scripts
│   └── train_koi.py
├── requirements.txt          # Python dependencies
├── .gitignore
└── LICENSE
```

---

## 🛠️ Quick Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the App
```bash
streamlit run app.py
```

**That's it!** The app will:
- ✅ Download data automatically (choose from 3 datasets!)
- ✅ Show preprocessing pipeline
- ✅ Train XGBoost model (92% accuracy)
- ✅ Make predictions interactively

**New:** Select dataset from sidebar (Kepler/TESS/K2)!

See [QUICKSTART.md](QUICKSTART.md) and [MULTI_DATASET_GUIDE.md](MULTI_DATASET_GUIDE.md) for detailed guides.

---

## 📈 Usage Examples

### Training a Model
```python
from src.data.download import fetch_koi_data
from src.features.engineering import engineer_features
from src.models.train import train_classifier

# Fetch and preprocess data
df = fetch_koi_data()
X, y = engineer_features(df)

# Train model
model = train_classifier(X, y, model_type='xgboost')
```

### Making Predictions
```python
from src.models.train import load_model

model = load_model('models/xgb_koi_classifier.joblib')
predictions = model.predict_proba(X_new)
```

### Launching the App
```bash
streamlit run src/app/streamlit_app.py
```

---

## 🧪 Testing

Run unit tests with pytest:
```bash
pytest tests/
```

With coverage:
```bash
pytest --cov=src tests/
```

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **NASA Exoplanet Archive**: For providing open access to mission data
- **NASA Space Apps Challenge**: For inspiring this project
- **Kepler/K2/TESS Teams**: For their groundbreaking work in exoplanet discovery

---

## 🔗 Resources

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [Kepler Mission](https://www.nasa.gov/mission_pages/kepler/main/index.html)
- [TESS Mission](https://tess.mit.edu/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Built with ❤️ for the NASA Space Apps Challenge 2025**
