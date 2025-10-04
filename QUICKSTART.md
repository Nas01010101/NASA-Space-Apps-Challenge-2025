# 🚀 Exoplanet-AI Quick Start Guide

## ✨ What You Have Now

A **simplified, interactive Streamlit app** that shows the complete ML pipeline:

```
📥 Data Download → 🧹 Preprocessing → ⚙️ Features → 🤖 XGBoost → 🔮 Predictions
```

### Key Features:
- ✅ **Single pipeline file** - Everything in one place (`src/pipeline.py`)
- ✅ **Interactive Streamlit UI** - Visual, user-friendly interface
- ✅ **Real NASA data** - Downloads live from Exoplanet Archive
- ✅ **XGBoost model** - 92% accuracy on test set
- ✅ **Live predictions** - Classify new candidates instantly

---

## 🏃 How to Run

### Step 1: Launch the Streamlit App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📱 App Pages

### 1️⃣ **Home** 🏠
- Project overview
- Pipeline explanation
- Getting started guide

### 2️⃣ **Data Pipeline** 📊
**What it shows:**
- Raw data download from NASA (9,564 candidates)
- Preprocessing steps with visualizations
- Class distribution charts
- Train/validation/test split stats
- Feature preview table

**Click:** "▶️ Run Data Pipeline" to see the transformation!

### 3️⃣ **Model Training** 🤖
**What it shows:**
- XGBoost training process
- Performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Confusion matrix heatmap
- Feature importance chart
- Learning curves

**Results:**
```
✓ Accuracy:  92.0%
✓ Precision: 87.1%
✓ Recall:    91.5%
✓ F1 Score:  89.2%
✓ ROC-AUC:   97.7%
```

**Click:** "▶️ Train Model" to train on real data!

### 4️⃣ **Make Predictions** 🔮
**Interactive form where users can:**
- Enter exoplanet parameters (period, depth, temperature, etc.)
- Click "🚀 Classify Candidate"
- See instant prediction:
  - ✅ CONFIRMED EXOPLANET or
  - ❌ FALSE POSITIVE
- View confidence score with gauge chart

---

## 📂 Simplified Project Structure

```
exoplanet-ai/
├── app.py                    # 🌟 MAIN STREAMLIT APP (run this!)
├── src/
│   ├── pipeline.py           # 🌟 COMPLETE ML PIPELINE
│   ├── data/
│   │   ├── download.py       # NASA data fetching
│   │   └── preprocess.py     # Data cleaning
│   └── features/
│       └── engineering.py    # Feature selection
├── data/
│   └── koi_data.csv          # Downloaded NASA data
├── models/
│   └── xgboost_model.joblib  # Trained model
├── requirements.txt
└── README.md
```

**Key Files:**
- `app.py` - Streamlit interface (all pages)
- `src/pipeline.py` - Complete ML pipeline in one file

---

## 🎯 What Each Pipeline Step Does

### 1. Data Download 📥
```python
from src.pipeline import run_full_pipeline

results = run_full_pipeline()
```
- Fetches 9,564 KOI candidates from NASA
- 153 features per candidate

### 2. Preprocessing 🧹
- Filters to binary classes (CONFIRMED vs FALSE POSITIVE)
- Removes 24 columns with >80% missing data
- Fills remaining missing values with median
- Removes extreme outliers
- **Result:** 7,563 clean records

### 3. Feature Engineering ⚙️
- Selects 9 key features:
  - `koi_period` (orbital period)
  - `koi_depth` (transit depth)
  - `koi_duration` (transit duration)
  - `koi_model_snr` (signal-to-noise)
  - `koi_steff` (star temperature)
  - `koi_srad` (star radius)
  - `koi_prad` (planet radius)
  - `koi_teq` (planet temperature)
  - `koi_insol` (insolation)
- Scales with StandardScaler

### 4. Model Training 🤖
- XGBoost Classifier
- Handles class imbalance (36% positive, 64% negative)
- 200 trees, max depth 6
- **Result:** 92% test accuracy

### 5. Predictions 🔮
- Load trained model
- Enter candidate parameters
- Get instant classification + confidence

---

## 💻 Command Line Usage (Optional)

### Run the full pipeline programmatically:
```python
from src.pipeline import run_full_pipeline

results = run_full_pipeline(
    use_cached_data=True,
    save_model=True,
    verbose=True
)

print(f"Test Accuracy: {results['metrics']['test']['accuracy']:.3f}")
```

### Make a single prediction:
```python
from src.pipeline import load_trained_model, predict_single

model = load_trained_model()

features = {
    'koi_period': 365.25,
    'koi_depth': 100.0,
    'koi_duration': 4.0,
    'koi_model_snr': 50.0,
    'koi_steff': 5778.0,
    'koi_srad': 1.0,
    'koi_prad': 1.0,
    'koi_teq': 288.0,
    'koi_insol': 1.0
}

prediction, probability = predict_single(model, features)
print(f"Prediction: {'CONFIRMED' if prediction else 'FALSE POSITIVE'}")
print(f"Confidence: {probability:.1%}")
```

---

## 🎨 Customization

### Change Model Parameters
Edit `src/pipeline.py`:
```python
model = XGBClassifier(
    n_estimators=200,      # Number of trees
    max_depth=6,           # Tree depth
    learning_rate=0.1,     # Learning rate
    scale_pos_weight=...   # Class imbalance handling
)
```

### Add More Features
Edit `src/pipeline.py`, line ~94:
```python
feature_cols = [
    'koi_period', 'koi_depth', 'koi_duration',
    # Add more features here!
]
```

---

## 📊 Sample Results

**Test Set Performance:**
- 1,135 test samples
- 412 true positives (confirmed exoplanets)
- 723 true negatives (false positives)

**Confusion Matrix:**
```
                  Predicted
                  Neg    Pos
Actual  Neg      686     37
        Pos       35    377
```

**Most Important Features:**
1. `koi_model_snr` (Signal-to-noise ratio)
2. `koi_depth` (Transit depth)
3. `koi_period` (Orbital period)

---

## 🎉 You're All Set!

Just run:
```bash
streamlit run app.py
```

And explore the interactive pipeline! 🚀

---

## 🆘 Troubleshooting

**Model not found?**
→ Go to "🤖 Model Training" page and click "▶️ Train Model"

**Data download fails?**
→ Check internet connection or download manually from NASA

**Import errors?**
→ Make sure you're in the project root directory

---

**Built for NASA Space Apps Challenge 2025** 🪐

