# 🛸 Multi-Dataset Integration Guide

## Overview

Exoplanet-AI now supports **three NASA exoplanet datasets** instead of just one! Users can dynamically switch between datasets to train models on different missions.

---

## 🌟 Supported Datasets

### 1. **Kepler KOI** (Kepler Objects of Interest)
- **Mission Period:** 2009-2013
- **Records:** ~9,500 candidates
- **Description:** Original Kepler mission data from continuous monitoring of a single field
- **Disposition Column:** `koi_disposition`
- **Classes:** `CONFIRMED`, `FALSE POSITIVE`, `CANDIDATE`
- **NASA URL:** [KOI Cumulative List](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative)

### 2. **TESS TOI** (TESS Objects of Interest)
- **Mission Period:** 2018-Present (ongoing)
- **Records:** Thousands and growing!
- **Description:** Current TESS mission discovering new exoplanets across the entire sky
- **Disposition Column:** `tfopwg_disp`
- **Classes:** `CP` (Confirmed Planet), `FP` (False Positive)
- **NASA URL:** [TESS TOI](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI)

### 3. **K2 Planets and Candidates**
- **Mission Period:** 2014-2018
- **Records:** Hundreds of candidates
- **Description:** Kepler's extended mission observing different fields across the sky
- **Disposition Column:** `k2c_disp`
- **Classes:** `Confirmed`, `False Positive`, `Candidate`
- **NASA URL:** [K2 Planets and Candidates](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc)

---

## 💡 How It Works

### Implementation Details

#### 1. **Unified Data Fetching**
```python
from src.data.download import fetch_dataset, get_dataset_info

# Fetch any dataset by name
df_kepler = fetch_dataset('kepler')
df_tess = fetch_dataset('tess')
df_k2 = fetch_dataset('k2')

# Get dataset metadata
info = get_dataset_info('tess')
print(info['disposition_col'])  # 'tfopwg_disp'
print(info['positive_class'])    # 'CP'
```

#### 2. **Dynamic Column Mapping**
Each dataset has different column names for the same concepts:

| Concept | Kepler | TESS | K2 |
|---------|--------|------|-----|
| Disposition | `koi_disposition` | `tfopwg_disp` | `k2c_disp` |
| Confirmed | `CONFIRMED` | `CP` | `Confirmed` |
| False Positive | `FALSE POSITIVE` | `FP` | `False Positive` |

The app automatically adapts to use the correct columns!

#### 3. **TAP Service Queries**
All data is fetched via NASA's [TAP (Table Access Protocol)](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html) service using SQL-like queries:

**Kepler:**
```sql
SELECT * FROM cumulative WHERE koi_disposition IS NOT NULL
```

**TESS:**
```sql
SELECT * FROM toi WHERE tfopwg_disp IS NOT NULL
```

**K2:**
```sql
SELECT * FROM k2pandc WHERE k2c_disp IS NOT NULL
```

---

## 🎯 Using the App with Multiple Datasets

### Step 1: Select Dataset
1. Open the app: `streamlit run app.py`
2. Use the sidebar dropdown to choose:
   - **Kepler KOI** (default, most data)
   - **TESS TOI** (latest discoveries)
   - **K2 Planets** (alternative fields)

### Step 2: Data Pipeline
- The pipeline automatically adapts to the selected dataset
- Column names are mapped dynamically
- Class labels are adjusted per dataset

### Step 3: Train Model
- Model training works identically across all datasets
- Features are automatically selected based on availability
- Performance metrics are dataset-specific

### Step 4: Make Predictions
- Trained model uses features from the training dataset
- Same interface for all datasets

---

## 📊 Dataset Comparison

| Feature | Kepler KOI | TESS TOI | K2 Planets |
|---------|-----------|----------|------------|
| **Sample Size** | ~9,500 | Growing | ~800 |
| **Sky Coverage** | Single field | Full sky | Multiple fields |
| **Observation Style** | Continuous | Survey | Campaign-based |
| **Best For** | Large training sets | Latest data | Alternative validation |
| **Update Frequency** | Static | Ongoing | Static |

---

## 🛠️ Technical Implementation

### Files Modified

#### 1. `src/data/download.py`
- ✅ Implemented `fetch_k2_data()` - Downloads K2 planets and candidates
- ✅ Implemented `fetch_tess_data()` - Downloads TESS TOI data
- ✅ Added `fetch_dataset(dataset_name)` - Unified interface
- ✅ Added `get_dataset_info(dataset_name)` - Metadata provider

#### 2. `src/data/__init__.py`
- ✅ Exported new functions for dataset management

#### 3. `app.py`
- ✅ Added dataset selector in sidebar
- ✅ Dynamic dataset info display
- ✅ Auto-clear cache when switching datasets
- ✅ Updated data pipeline to use selected dataset
- ✅ Dynamic column mapping throughout

#### 4. Home Page
- ✅ Updated to mention all three datasets
- ✅ Added instructions for dataset selection

---

## 🚀 Example Usage

### Python Script
```python
from src.data.download import fetch_dataset, get_dataset_info
from src.data.preprocess import clean_data, encode_target

# Fetch TESS data
dataset_name = 'tess'
info = get_dataset_info(dataset_name)
df = fetch_dataset(dataset_name)

# Preprocess with dynamic columns
df_clean = clean_data(
    df, 
    target_col=info['disposition_col']
)

df_encoded = encode_target(
    df_clean,
    target_col=info['disposition_col'],
    positive_class=info['positive_class']
)

print(f"Processed {len(df_encoded)} {info['name']} candidates")
```

### Streamlit App
1. Open sidebar
2. Select "TESS TOI" from dropdown
3. Navigate to Data Pipeline
4. Click "Run Data Pipeline"
5. Watch TESS data being processed!

---

## 📖 API Reference

### `fetch_dataset(dataset_name, use_cache=True, verbose=True)`
Fetch any supported NASA exoplanet dataset.

**Parameters:**
- `dataset_name` (str): One of 'kepler', 'tess', 'k2'
- `use_cache` (bool): Use cached file if available
- `verbose` (bool): Print progress messages

**Returns:** pandas DataFrame

### `get_dataset_info(dataset_name)`
Get metadata about a specific dataset.

**Parameters:**
- `dataset_name` (str): One of 'kepler', 'tess', 'k2'

**Returns:** Dictionary with:
- `name`: Display name
- `disposition_col`: Column containing classification labels
- `positive_class`: Label for confirmed planets
- `negative_class`: Label for false positives
- `url`: NASA Archive URL
- `description`: Mission description

---

## 🎓 Educational Benefits

### For Students:
- Compare detection methods across missions
- Understand mission evolution (Kepler → K2 → TESS)
- See how different observing strategies affect data

### For Researchers:
- Cross-validate models across datasets
- Study mission-specific biases
- Benchmark performance on different data sources

### For NASA Space Apps:
- Demonstrates comprehensive use of NASA data
- Shows real-world data integration skills
- Provides flexible analysis platform

---

## 🔮 Future Enhancements

Potential additions:
- **Dataset merging**: Combine all three for mega-training set
- **Mission comparison**: Side-by-side metrics across datasets
- **Custom datasets**: Upload your own exoplanet data
- **Real-time TESS**: Auto-update with latest TOI releases
- **Feature harmonization**: Normalize feature names across missions

---

## 📚 References

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [TAP Service Documentation](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html)
- [Kepler Mission](https://www.nasa.gov/mission_pages/kepler/overview/index.html)
- [TESS Mission](https://www.nasa.gov/tess-transiting-exoplanet-survey-satellite)
- [K2 Mission](https://www.nasa.gov/mission_pages/kepler/k2/index.html)

---

**Built for NASA Space Apps Challenge 2025** 🚀🪐

