#!/usr/bin/env python3
"""
Verification script to ensure everything is set up correctly.
Run this to verify your installation before launching the app.
"""

import sys
from pathlib import Path

def verify_setup():
    """Verify all components are ready."""
    
    print("=" * 80)
    print("EXOPLANET-AI SETUP VERIFICATION")
    print("=" * 80)
    
    all_good = True
    
    # 1. Check Python version
    print("\n[1/6] Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"   ✓ Python {version.major}.{version.minor}.{version.micro}")
    else:
        print(f"   ✗ Python {version.major}.{version.minor} (need 3.8+)")
        all_good = False
    
    # 2. Check required packages
    print("\n[2/6] Checking required packages...")
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy', 
        'scikit-learn': 'sklearn',
        'xgboost': 'xgboost',
        'streamlit': 'streamlit',
        'plotly': 'plotly',
        'requests': 'requests',
        'joblib': 'joblib'
    }
    
    missing = []
    for display_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"   ✓ {display_name}")
        except ImportError:
            print(f"   ✗ {display_name} (not installed)")
            missing.append(display_name)
            all_good = False
    
    if missing:
        print(f"\n   Install missing packages: pip install {' '.join(missing)}")
    
    # 3. Check project files
    print("\n[3/6] Checking project files...")
    required_files = [
        'app.py',
        'src/pipeline.py',
        'src/data/download.py',
        'src/data/preprocess.py',
        'src/features/engineering.py',
    ]
    
    for file in required_files:
        if Path(file).exists():
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} (missing)")
            all_good = False
    
    # 4. Check data directory
    print("\n[4/6] Checking data directory...")
    data_dir = Path('data')
    if data_dir.exists():
        print(f"   ✓ data/ directory exists")
        koi_file = data_dir / 'koi_data.csv'
        if koi_file.exists():
            print(f"   ✓ koi_data.csv cached ({koi_file.stat().st_size / 1024 / 1024:.1f} MB)")
        else:
            print(f"   ℹ koi_data.csv not cached (will download on first run)")
    else:
        print(f"   ℹ data/ directory will be created on first run")
    
    # 5. Check models directory
    print("\n[5/6] Checking models directory...")
    models_dir = Path('models')
    if models_dir.exists():
        print(f"   ✓ models/ directory exists")
        model_file = models_dir / 'xgboost_model.joblib'
        if model_file.exists():
            print(f"   ✓ xgboost_model.joblib found ({model_file.stat().st_size / 1024:.1f} KB)")
        else:
            print(f"   ℹ Model not trained yet (train in Streamlit app)")
    else:
        print(f"   ℹ models/ directory will be created on first run")
    
    # 6. Test imports
    print("\n[6/6] Testing imports...")
    try:
        from src.pipeline import run_full_pipeline
        from src.data.download import fetch_koi_data
        from src.data.preprocess import clean_data
        print("   ✓ All imports successful")
    except Exception as e:
        print(f"   ✗ Import error: {e}")
        all_good = False
    
    # Final verdict
    print("\n" + "=" * 80)
    if all_good:
        print("✅ VERIFICATION PASSED!")
        print("=" * 80)
        print("\n🚀 Your setup is complete and ready to run!")
        print("\nNext steps:")
        print("   1. Run: streamlit run app.py")
        print("   2. Open browser at http://localhost:8501")
        print("   3. Explore the 4 interactive pages")
        print("\nHave fun exploring exoplanets! 🪐")
    else:
        print("⚠️ VERIFICATION FAILED!")
        print("=" * 80)
        print("\nPlease fix the issues above and run verification again.")
        print("\nQuick fixes:")
        print("   - Install missing packages: pip install -r requirements.txt")
        print("   - Make sure you're in the project root directory")
    
    print()
    return all_good


if __name__ == "__main__":
    success = verify_setup()
    sys.exit(0 if success else 1)

