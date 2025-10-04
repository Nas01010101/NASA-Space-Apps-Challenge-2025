# Data Directory

This directory contains the datasets used for training, validation, and inference of the exoplanet classification model.

## Expected Datasets

### 1. Kepler KOI (Kepler Objects of Interest)
- **Purpose**: Primary training dataset
- **Source**: [NASA Exoplanet Archive - KOI Table](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative)
- **File**: `koi_data.csv` (auto-downloaded by scripts)
- **Size**: ~10,000+ candidate observations
- **Key Features**:
  - Transit depth, duration, period
  - Stellar parameters (temperature, radius, metallicity)
  - Disposition labels (CONFIRMED, FALSE POSITIVE, CANDIDATE)

### 2. K2 Mission Data
- **Purpose**: Validation dataset
- **Source**: [NASA Exoplanet Archive - K2 Targets](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2candidates)
- **File**: `k2_data.csv` (optional)
- **Size**: Variable based on campaign selection
- **Usage**: Test model generalization on extended Kepler observations

### 3. TESS (Transiting Exoplanet Survey Satellite)
- **Purpose**: Inference on new candidates
- **Source**: [TESS Mission Data](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI)
- **File**: `tess_data.csv` (optional)
- **Size**: Growing dataset with new observations
- **Usage**: Apply trained model to classify TESS candidates

## Data Format

All datasets should be in CSV format with at minimum:

**Required Columns**:
- `koi_disposition` or equivalent (target label)
- Transit parameters: `koi_period`, `koi_depth`, `koi_duration`
- Stellar parameters: `koi_steff` (temperature), `koi_srad` (radius)

**Optional Columns**:
- Signal-to-noise ratio features
- Orbital characteristics
- Multiple event statistics

## Download Instructions

To download the KOI dataset automatically:
```bash
python scripts/train_koi.py --download-only
```

Or manually download from NASA Exoplanet Archive and place files here.

## Directory Structure

```
data/
├── README.md              # This file
├── koi_data.csv           # Raw KOI data (gitignored)
├── k2_data.csv            # K2 validation data (optional, gitignored)
├── tess_data.csv          # TESS inference data (optional, gitignored)
├── processed/             # Cleaned and processed datasets (gitignored)
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── raw/                   # Original unmodified downloads (gitignored)
```

## Notes

- All CSV files are gitignored to avoid committing large datasets
- Processed data will be stored in `data/processed/`
- Raw unmodified downloads go in `data/raw/`

