# Exoplanet-AI: NASA Space Apps Challenge

**A World Away – Hunting for Exoplanets with AI**

This project uses machine learning to classify exoplanet candidates from NASA datasets as either **Confirmed** or **False Positive**. It's built as an interactive Streamlit app that lets you explore data, train models, and make predictions.

## What It Does

The app downloads data from three NASA missions (Kepler, TESS, K2), processes it, and trains an XGBoost model to classify exoplanet candidates. You can switch between datasets, see how the data is processed, train models, and make predictions interactively.

## Datasets

The app works with three NASA exoplanet datasets:

1. **Kepler KOI** - The main dataset with ~9,500 candidates from 2009-2013
2. **TESS TOI** - Latest discoveries with thousands of candidates from 2018-present  
3. **K2 Planets** - Extended observations with ~800 candidates from 2014-2018

All data comes from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and is automatically downloaded and cached.

## How It Works

1. **Data Pipeline** - Downloads and cleans the data, handles missing values, removes outliers
2. **Feature Engineering** - Extracts key features like orbital period, transit depth, stellar temperature
3. **Model Training** - Trains XGBoost classifier with 92% accuracy
4. **Predictions** - Interactive interface to input values and get predictions
5. **Visualization** - Shows data distributions, feature relationships, and model results

## Project Structure

```
exoplanet-ai/
├── app.py                    # Main Streamlit application
├── src/
│   ├── data/                 # Data download and preprocessing
│   │   ├── download.py       # Fetch data from NASA APIs
│   │   └── preprocess.py     # Clean and prepare data
│   └── pipeline.py           # Complete ML pipeline
├── data/                     # Downloaded datasets (cached)
├── models/                   # Trained model files
├── FEATURE_GUIDE.md          # Scientific feature explanations
└── requirements.txt          # Python dependencies
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

That's it! The app will automatically download data, show you the preprocessing steps, train a model, and let you make predictions.

## Features

- **Multi-Dataset Support** - Switch between Kepler, TESS, and K2 data
- **Interactive Pipeline** - See data processing steps in real-time
- **Model Training** - Train XGBoost models with custom feature selection
- **Predictions** - Input values and get probability scores
- **Visualizations** - Interactive plots and charts
- **Model Intelligence** - SHAP explanations and feature importance

## Key Files

- `app.py` - Main Streamlit application
- `src/pipeline.py` - Complete ML pipeline
- `src/data/download.py` - NASA data fetching
- `src/data/preprocess.py` - Data cleaning and preparation
- `FEATURE_GUIDE.md` - Scientific explanations of features

## Requirements

- Python 3.8+
- Streamlit, pandas, numpy, scikit-learn, xgboost, plotly, shap

## Built for NASA Space Apps Challenge 2025

This project demonstrates how AI can help classify exoplanet candidates using NASA mission data. The interactive interface makes it easy to explore the data and understand how machine learning can assist in exoplanet discovery.