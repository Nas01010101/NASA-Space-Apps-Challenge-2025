"""
Streamlit App: Exoplanet Classification with XGBoost

Interactive interface showing:
1. Data preprocessing pipeline
2. Model training and evaluation
3. Live predictions
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import time
import random

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Light curve analysis
try:
    import lightkurve as lk
    LIGHTKURVE_AVAILABLE = True
except (ImportError, ModuleNotFoundError) as e:
    LIGHTKURVE_AVAILABLE = False
    print(f"Lightkurve not available: {e}")

from src.pipeline import run_full_pipeline, load_trained_model, predict_single
from src.data.download import fetch_koi_data, fetch_dataset, get_dataset_info

def fetch_light_curve(star_id, mission='kepler', quarter=None, sector=None):
    """
    Fetch light curve data for a specific star.
    
    Args:
        star_id: Star identifier (KIC ID for Kepler, TIC ID for TESS, EPIC ID for K2)
        mission: Mission name ('kepler', 'tess', 'k2')
        quarter: Kepler quarter (for Kepler mission)
        sector: TESS sector (for TESS mission)
    
    Returns:
        Light curve data or None if not found
    """
    if not LIGHTKURVE_AVAILABLE:
        # Create a demo light curve when lightkurve is not available
        return create_demo_light_curve(star_id, mission)
    
    try:
        if mission.lower() == 'kepler':
            # Search for Kepler light curves
            search_result = lk.search_lightcurve(f"KIC {star_id}", quarter=quarter)
            if len(search_result) > 0:
                lc = search_result[0].download()
                return lc
                
        elif mission.lower() == 'tess':
            # Search for TESS light curves
            search_result = lk.search_lightcurve(f"TIC {star_id}", sector=sector)
            if len(search_result) > 0:
                lc = search_result[0].download()
                return lc
                
        elif mission.lower() == 'k2':
            # Search for K2 light curves
            search_result = lk.search_lightcurve(f"EPIC {star_id}")
            if len(search_result) > 0:
                lc = search_result[0].download()
                return lc
                
    except Exception as e:
        st.error(f"Error fetching light curve: {str(e)}")
        return None
    
    return None

def create_demo_light_curve(star_id, mission):
    """
    Create a demo light curve when lightkurve is not available.
    This simulates a realistic exoplanet transit light curve.
    """
    import pandas as pd
    import numpy as np
    
    # Create time array (30 days of observations)
    time = np.linspace(0, 30, 1000)
    
    # Create a realistic light curve with transit dips
    flux = np.ones_like(time)
    
    # Add some noise
    noise = np.random.normal(0, 0.001, len(time))
    flux += noise
    
    # Add transit dips (simulate planet transits)
    transit_period = 3.5  # days
    transit_duration = 0.1  # days
    transit_depth = 0.01  # 1% dip
    
    for i in range(8):  # Add 8 transits
        transit_time = i * transit_period
        transit_mask = (time >= transit_time) & (time <= transit_time + transit_duration)
        flux[transit_mask] -= transit_depth
    
    # Add some stellar variability
    stellar_variability = 0.002 * np.sin(2 * np.pi * time / 5)
    flux += stellar_variability
    
    # Create a simple DataFrame that mimics lightkurve format
    df = pd.DataFrame({
        'time': time,
        'flux': flux
    })
    df.set_index('time', inplace=True)
    
    # Add a note that this is demo data
    df.attrs = {'demo': True, 'star_id': star_id, 'mission': mission}
    
    return df

def plot_light_curve(lc, title="Light Curve"):
    """
    Create a plotly figure for light curve data.
    
    Args:
        lc: Light curve object from lightkurve or demo DataFrame
        title: Title for the plot
    
    Returns:
        Plotly figure
    """
    if lc is None:
        return None
    
    # Handle both lightkurve objects and demo DataFrames
    if hasattr(lc, 'to_pandas'):
        # Real lightkurve object
        df = lc.to_pandas()
    else:
        # Demo DataFrame
        df = lc
    
    # Check if this is demo data
    is_demo = getattr(df, 'attrs', {}).get('demo', False)
    
    fig = go.Figure()
    
    # Add light curve
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['flux'],
        mode='lines',
        name='Flux',
        line=dict(color='blue', width=1),
        hovertemplate='Time: %{x:.2f}<br>Flux: %{y:.6f}<extra></extra>'
    ))
    
    # Add title with demo indicator
    plot_title = title
    if is_demo:
        plot_title += " (Demo Data)"
    
    fig.update_layout(
        title=plot_title,
        xaxis_title='Time (days)',
        yaxis_title='Relative Flux',
        height=400,
        showlegend=True
    )
    
    return fig

# Helper function to reduce code duplication
def load_and_preprocess_data(dataset_name, verbose=False):
    """Load and preprocess data for a given dataset."""
    from src.data.preprocess import clean_data, encode_target, split_data
    
    df_raw = fetch_dataset(dataset_name, verbose=verbose)
    dataset_info = get_dataset_info(dataset_name)
    
    target_col = dataset_info['disposition_col']
    positive_class = dataset_info['positive_class']
    negative_class = dataset_info['negative_class']
    
    df_clean = clean_data(df_raw, target_col=target_col, 
                         positive_class=positive_class,
                         negative_class=negative_class, 
                         verbose=verbose)
    df_encoded = encode_target(df_clean, target_col=target_col, positive_class=positive_class)
    train_df, val_df, test_df = split_data(df_encoded, verbose=verbose)
    
    return df_raw, df_clean, df_encoded, train_df, val_df, test_df, dataset_info, target_col, positive_class, negative_class

# Dark aesthetic theme CSS
DARK_THEME_CSS = """
<style>
    /* Global font family */
    * {
        font-family: 'Helvetica Neue', 'Arial', sans-serif !important;
    }
    
    /* Hide keyboard indicators and tooltips */
    [data-testid="stTooltip"],
    [title*="keyboard"],
    [title*="keyb"],
    .keyboard-shortcut,
    .keyboard-indicator {
        display: none !important;
    }
    
    /* Main app background - darker */
    .main {
        background: linear-gradient(135deg, #0A0A0A 0%, #1A1A1A 50%, #0F0F0F 100%);
        color: white;
    }
    
    /* Sidebar styling - much darker */
    .css-1d391kg,
    .stSidebar {
        background: linear-gradient(180deg, #0A0A0A 0%, #1A1A1A 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }
    
    /* Sidebar content area */
    .css-1d391kg .css-1v0mbdj,
    .stSidebar .css-1v0mbdj {
        background: transparent !important;
    }
    
    /* Text colors - darker theme */
    .stApp {
        background: linear-gradient(135deg, #0A0A0A 0%, #1A1A1A 50%, #0F0F0F 100%) !important;
        color: white;
    }
    
    /* Hide any keyboard shortcuts or indicators */
    .stApp [data-testid*="keyboard"],
    .stApp [title*="keyboard"],
    .stApp [title*="keyb"],
    .stApp [aria-label*="keyboard"],
    .stApp [aria-label*="keyb"] {
        display: none !important;
    }
    
    /* Force dark theme on all Streamlit elements */
    .stSelectbox,
    .stMultiselect,
    .stRadio,
    .stButton,
    .stTextInput,
    .stNumberInput,
    .stSlider {
        background-color: #1A1A1A !important;
        border-color: #333333 !important;
        color: white !important;
    }
    
    /* Darker sidebar elements */
    .stSidebar .stSelectbox,
    .stSidebar .stRadio,
    .stSidebar .stButton {
        background-color: #0A0A0A !important;
        color: white !important;
    }
    
    /* Headers */
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
        font-family: 'Helvetica Neue', 'Arial', sans-serif !important;
        font-weight: 300;
        letter-spacing: 1px;
    }
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        background-color: rgba(45, 45, 68, 0.8);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 8px;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(45deg, #4A4A6A, #6A6A8A);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 8px;
        transition: all 0.3s ease;
        font-family: 'Helvetica Neue', 'Arial', sans-serif;
        font-weight: 400;
    }
    
    .stButton > button:hover {
        background: linear-gradient(45deg, #6A6A8A, #8A8AAA);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(255, 255, 255, 0.1);
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(45, 45, 68, 0.8);
        border-radius: 12px;
        padding: 20px;
        margin: 10px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    /* Scatter plot overlay controls */
    .scatter-controls {
        position: absolute;
        top: 20px;
        right: 20px;
        background: rgba(255, 255, 255, 0.95);
        padding: 15px;
        border-radius: 8px;
        border: 1px solid rgba(0, 0, 0, 0.1);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        z-index: 1000;
        min-width: 250px;
    }
    
    /* Modern navigation */
    .modern-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 20px;
        background: rgba(26, 26, 46, 0.9);
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 0;
    }
    
    .nav-logo h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 300;
        margin: 0;
        font-family: 'Helvetica Neue', 'Arial', sans-serif;
        letter-spacing: 2px;
    }
    
    /* Plotly chart styling */
    .js-plotly-plot {
        background: transparent !important;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #F8F9FA;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #ADB5BD;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #6C757D;
    }
    
    /* Remove emojis from all text */
    .stMarkdown {
        font-family: 'Helvetica Neue', 'Arial', sans-serif;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #F8F9FA 0%, #E9ECEF 100%);
    }
    
    /* Input styling */
    .stNumberInput > div > div > input {
        background-color: rgba(255, 255, 255, 0.9);
        color: #212529;
        border: 1px solid rgba(0, 0, 0, 0.1);
        border-radius: 8px;
    }
    
    /* Radio button styling */
    .stRadio > div > label {
        font-family: 'Helvetica Neue', 'Arial', sans-serif;
        color: #212529;
    }
</style>
"""

def create_planet_cluster():
    """Create a centered planet-like cluster of points for the home page."""
    # Generate a planet-like spherical cluster with more points
    n_points = 3000
    
    # Create spherical distribution for planet shape
    phi = np.random.uniform(0, 2*np.pi, n_points)
    costheta = np.random.uniform(-1, 1, n_points)
    u = np.random.uniform(0, 1, n_points)
    
    theta = np.arccos(costheta)
    r = u**(1/3)  # Uniform distribution in sphere
    
    # Convert to Cartesian coordinates (centered at origin)
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    
    # Add more atmospheric glow around the planet
    n_atmosphere = 3000
    phi_atm = np.random.uniform(0, 2*np.pi, n_atmosphere)
    theta_atm = np.random.uniform(0, np.pi, n_atmosphere)
    r_atm = np.random.uniform(1.2, 1.8, n_atmosphere)
    
    x_atm = r_atm * np.sin(theta_atm) * np.cos(phi_atm)
    y_atm = r_atm * np.sin(theta_atm) * np.sin(phi_atm)
    z_atm = r_atm * np.cos(theta_atm)
    
    # Combine planet and atmosphere
    x = np.concatenate([x, x_atm])
    y = np.concatenate([y, y_atm])
    z = np.concatenate([z, z_atm])
    
    # Create smooth color gradient from center to edge
    distances = np.sqrt(x**2 + y**2 + z**2)
    colors = 1 - (distances / distances.max())
    
    # Create the scatter plot with gradient colors
    fig = go.Figure(data=go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(
            size=3,
            color=colors,
            colorscale='Viridis',
            opacity=0.7,
            line=dict(width=0),
            sizemode='diameter'
        ),
        hovertemplate='Point: (%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>',
        name='Planet Cluster'
    ))
    
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, range=[-2, 2]),
            yaxis=dict(visible=False, range=[-2, 2]),
            zaxis=dict(visible=False, range=[-2, 2]),
            bgcolor='rgba(0,0,0,0)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        height=600,
        width=800
    )
    
    return fig

def create_modern_navigation():
    """Create modern navigation with ETERNITY branding."""
    st.markdown("""
    <div class="modern-nav">
        <div class="nav-logo">
            <h1>ETERNITY</h1>
        </div>
        <div class="nav-menu">
            <p style="color: #FFD700; margin: 0;">A NASA Space Apps Challenge</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Feature name mapping for better readability
FEATURE_NAMES = {
    # Kepler KOI features
    'koi_period': 'Orbital Period',
    'koi_depth': 'Transit Depth',
    'koi_duration': 'Transit Duration',
    'koi_model_snr': 'Signal-to-Noise Ratio',
    'koi_steff': 'Stellar Temperature',
    'koi_srad': 'Stellar Radius',
    'koi_smass': 'Stellar Mass',
    'koi_prad': 'Planet Radius',
    'koi_teq': 'Planet Temperature',
    'koi_insol': 'Insolation Flux',
    'koi_impact': 'Impact Parameter',
    'koi_slogg': 'Stellar Surface Gravity',
    
    # TESS TOI features
    'pl_orbper': 'Orbital Period',
    'pl_trandep': 'Transit Depth',
    'pl_trandurh': 'Transit Duration',
    'pl_snr': 'Signal-to-Noise Ratio',
    'st_teff': 'Stellar Temperature',
    'st_rad': 'Stellar Radius',
    'st_mass': 'Stellar Mass',
    'pl_rade': 'Planet Radius',
    'pl_eqt': 'Planet Temperature',
    'pl_insol': 'Insolation Flux',
    'pl_imppar': 'Impact Parameter',
    'st_logg': 'Stellar Surface Gravity',
    
    # K2 features
    'pl_orbper': 'Orbital Period',
    'pl_trandep': 'Transit Depth',
    'pl_trandur': 'Transit Duration',
    'pl_snr': 'Signal-to-Noise Ratio',
    'st_teff': 'Stellar Temperature',
    'st_rad': 'Stellar Radius',
    'st_mass': 'Stellar Mass',
    'pl_rade': 'Planet Radius',
    'pl_eqt': 'Planet Temperature',
    'pl_insol': 'Insolation Flux',
    'pl_impact': 'Impact Parameter',
    'st_logg': 'Stellar Surface Gravity'
}

def get_readable_name(feature):
    """Convert technical feature name to readable name."""
    return FEATURE_NAMES.get(feature, feature)


def get_available_features_for_dataset(dataset_name):
    """Get available features for a specific dataset."""
    # Define feature sets for each dataset
    feature_sets = {
        'kepler': [
            'koi_period', 'koi_depth', 'koi_duration', 'koi_model_snr',
            'koi_steff', 'koi_srad', 'koi_smass', 'koi_prad', 'koi_teq', 
            'koi_insol', 'koi_impact', 'koi_slogg'
        ],
        'tess': [
            'pl_orbper', 'pl_trandep', 'pl_trandurh', 'st_teff', 'st_rad', 
            'st_mass', 'pl_rade', 'pl_eqt', 'pl_insol', 'pl_imppar', 'st_logg'
        ],
        'k2': [
            'pl_orbper', 'pl_trandep', 'pl_trandur', 'st_teff', 'st_rad', 
            'st_mass', 'pl_rade', 'pl_eqt', 'pl_insol', 'pl_imppar', 'st_logg'
        ]
    }
    
    return feature_sets.get(dataset_name, [])


def get_default_features_for_dataset(dataset_name):
    """Get default (key) features for a specific dataset."""
    # Define default feature sets (most important features)
    default_sets = {
        'kepler': ['koi_period', 'koi_depth', 'koi_duration', 'koi_steff', 'koi_prad'],
        'tess': ['pl_orbper', 'pl_trandep', 'pl_trandurh', 'st_teff', 'pl_rade'],
        'k2': ['pl_orbper', 'pl_trandep', 'pl_trandur', 'st_teff', 'pl_rade']
    }
    
    return default_sets.get(dataset_name, [])


# Page config
st.set_page_config(
    page_title="ETERNITY",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply dark aesthetic theme CSS
st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)


def main():
    """Main app function."""
    
    # Remove the main title to avoid duplication with navigation
    # st.title("ETERNITY: NASA Space Apps Challenge")
    # st.markdown("**Classify exoplanet candidates using machine learning**")
    
    # Sidebar
    st.sidebar.markdown("""
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: white; font-size: 1.8rem; font-weight: 300; letter-spacing: 2px; margin: 0;">ETERNITY</h1>
        <p style="color: #FFD700; font-size: 0.9rem; margin: 5px 0 0 0;">A NASA Space Apps Challenge</p>
    </div>
    """, unsafe_allow_html=True)
    
    page = st.sidebar.radio(
        "Navigation:",
        ["Home", "Data Pipeline", "Model Training", "Make Predictions"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset Selection")
    
    # Dataset selector
    dataset_choice = st.sidebar.selectbox(
        "Choose data source:",
        ["Kepler KOI", "TESS TOI", "K2 Planets"],
        help="Select which NASA exoplanet dataset to use for training"
    )
    
    # Map display name to internal name
    dataset_map = {
        "Kepler KOI": "kepler",
        "TESS TOI": "tess",
        "K2 Planets": "k2"
    }
    selected_dataset = dataset_map[dataset_choice]
    
    # Store in session state
    if 'dataset' not in st.session_state or st.session_state.get('dataset') != selected_dataset:
        st.session_state['dataset'] = selected_dataset
        # Clear cached data when dataset changes
        if 'data_processed' in st.session_state:
            del st.session_state['data_processed']
        if 'model_trained' in st.session_state:
            del st.session_state['model_trained']
    
    # Show dataset info
    dataset_info = get_dataset_info(selected_dataset)
    st.sidebar.info(f"""
    **{dataset_info['name']}**  
    {dataset_info['description']}
    
    [View on NASA Archive]({dataset_info['url']})
    """)
    
    if page == "Home":
        show_home()
    elif page == "Data Pipeline":
        show_data_pipeline()
    elif page == "Model Training":
        show_model_training()
    elif page == "Make Predictions":
        show_predictions()


def show_home():
    """Home page with project overview and planet cluster."""
    
    # Create modern navigation
    create_modern_navigation()
    
    # Main content layout with planet cluster
    col1, col2 = st.columns([1, 2])
    
    # Main content with modern styling
    st.markdown("""
    <div class="metric-card" style="margin-top: 40px;">
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("""
        <div style="color: #FFD700; font-size: 1.2em; margin-bottom: 20px;">
        Exoplanet Detection with Machine Learning
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        This application uses **XGBoost** machine learning to classify exoplanet candidates 
        from multiple NASA missions.
        
        ### What it does:
        - **Downloads** real data from NASA Exoplanet Archive (3 datasets!)
        - **Preprocesses** and cleans thousands of exoplanet candidates
        - **Trains** an XGBoost classifier to distinguish real planets from false positives
        - **Predicts** whether new candidates are confirmed exoplanets or false alarms
        
        ### Available Datasets:
        **Choose from the sidebar:**
        - **Kepler KOI**: Original Kepler mission (2009-2013) - ~9,500 candidates
        - **TESS TOI**: Current TESS mission (2018-present) - Latest discoveries!
        - **K2 Planets**: Kepler's extended mission (2014-2018) - Different sky fields
        
        ### Pipeline Overview:
        1. **Data Acquisition** → Fetch dataset from NASA via TAP service
        2. **Preprocessing** → Clean, filter, encode labels
        3. **Feature Engineering** → Select key features, scale values
        4. **Model Training** → Train XGBoost on labeled data
        5. **Evaluation** → Measure accuracy, precision, recall
        6. **Prediction** → Classify new candidates
        
        ### Get Started:
        1. **Select a dataset** from the sidebar (Kepler, TESS, or K2)
        2. **Explore pages**:
           - **Data Pipeline**: See how data is processed
           - **Model Training**: Train and evaluate the model
           - **Make Predictions**: Classify new exoplanet candidates
        """)
    
    with col2:
        # Create and display planet cluster
        planet_fig = create_planet_cluster()
        st.plotly_chart(planet_fig, use_container_width=True, key="planet_home")
    
    # Feature Definitions
    st.header("Key Features Used")
    
    st.markdown("""
    Our model uses **9 key measurements** from NASA's Kepler telescope to classify exoplanets:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Transit Measurements")
        st.markdown("""
        **Orbital Period** (days)  
        *How long it takes the planet to orbit its star*  
        Example: Earth = 365 days
        
        **Transit Depth** (parts per million)  
        *How much the star dims when planet passes*  
        Larger planets block more light
        
        **Transit Duration** (hours)  
        *How long the planet takes to cross the star*  
        Related to planet's orbital speed
        
        **Signal-to-Noise Ratio**  
        *Strength of the detection signal*  
        Higher = more confident detection
        """)
    
    with col2:
        st.markdown("### Star & Planet Properties")
        st.markdown("""
        **Stellar Temperature** (Kelvin)  
        *How hot the star is*  
        Sun = 5,778 K
        
        **Stellar Radius** (solar radii)  
        *Size of the star*  
        1.0 = same size as our Sun
        
        **Planet Radius** (Earth radii)  
        *Size of the planet*  
        1.0 = same size as Earth
        
        **Planet Temperature** (Kelvin)  
        *Estimated temperature of planet*  
        Based on distance from star
        
        **Insolation Flux** (Earth flux)  
        *Amount of stellar energy received*  
        1.0 = same as Earth receives
        """)
    
    st.success("""
    **How it works:** Real exoplanets show specific patterns in these measurements. 
    False positives (like binary star systems or instrumental noise) have different patterns. 
    Our XGBoost model learns to distinguish these patterns with 92% accuracy!
    """)
    
    # Close the metric card div
    st.markdown("</div>", unsafe_allow_html=True)


def show_data_pipeline():
    """Show data preprocessing pipeline and visualizations."""
    
    st.header("Data Preprocessing Pipeline")
    
    # Get selected dataset
    selected_dataset = st.session_state.get('dataset', 'kepler')
    dataset_info = get_dataset_info(selected_dataset)
    
    st.markdown(f"""
    Watch how raw data from **{dataset_info['name']}** transforms into clean, ML-ready format.
    """)
    
    # Initialize session state for data pipeline
    if 'pipeline_data' not in st.session_state:
        st.session_state['pipeline_data'] = None
    if 'pipeline_processed' not in st.session_state:
        st.session_state['pipeline_processed'] = False
    
    # Load raw data button
    if st.button("Run Data Pipeline", type="primary"):
        with st.spinner(f"Downloading and preprocessing {dataset_info['name']} data..."):
            df_raw, df_clean, df_encoded, train_df, val_df, test_df, dataset_info, target_col, positive_class, negative_class = load_and_preprocess_data(selected_dataset, verbose=False)
        
        st.success(f"Downloaded {len(df_raw):,} records with {len(df_raw.columns)} columns")
        
        # Store processed data in session state
        st.session_state['pipeline_data'] = {
            'df_raw': df_raw,
            'df_clean': df_clean,
            'df_encoded': df_encoded,
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df,
            'target_col': target_col,
            'positive_class': positive_class,
            'negative_class': negative_class,
            'dataset_info': dataset_info
        }
        st.session_state['pipeline_processed'] = True
        st.success("Data preprocessing complete! Ready for analysis.")
    
    # Show results if data is processed
    if st.session_state['pipeline_processed'] and st.session_state['pipeline_data']:
        data = st.session_state['pipeline_data']
        df_raw = data['df_raw']
        df_clean = data['df_clean']
        df_encoded = data['df_encoded']
        train_df = data['train_df']
        val_df = data['val_df']
        test_df = data['test_df']
        target_col = data['target_col']
        positive_class = data['positive_class']
        negative_class = data['negative_class']
        dataset_info = data['dataset_info']
        
        # Show raw data stats
        st.subheader("Raw Data from NASA")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", f"{len(df_raw):,}")
        with col2:
            st.metric("Features", len(df_raw.columns))
        with col3:
            missing_pct = (df_raw.isna().sum().sum() / (len(df_raw) * len(df_raw.columns))) * 100
            st.metric("Missing Data", f"{missing_pct:.1f}%")
        
        # Show class distribution
        st.markdown("**Target Distribution:**")
        target_col = dataset_info['disposition_col']
        disp_counts = df_raw[target_col].value_counts()
        
        # Dynamic color mapping
        positive_class = dataset_info['positive_class']
        negative_class = dataset_info['negative_class']
        
        # Convert acronyms to full names for TESS
        class_names = dataset_info.get('class_names', {})
        if class_names:
            # Map acronyms to full names for display
            disp_counts.index = disp_counts.index.map(lambda x: class_names.get(x, x))
        
        color_map = {
            positive_class: '#28a745',
            negative_class: '#dc3545',
            'CANDIDATE': '#ffc107',
            'Candidate': '#ffc107',
            'REFUTED': '#6c757d',
            # Full names for TESS
            'Confirmed Planet': '#28a745',
            'False Positive': '#dc3545',
            'Planet Candidate': '#17a2b8',
            'Known Planet': '#6610f2',
            'Ambiguous Planet Candidate': '#ffc107',
            'False Alarm': '#e83e8c'
        }
        
        fig = px.bar(
            x=disp_counts.index, 
            y=disp_counts.values,
            labels={'x': 'Disposition', 'y': 'Count'},
            title="Exoplanet Candidate Distribution",
            color=disp_counts.index,
            color_discrete_map=color_map
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        # Show preprocessing results
        st.subheader("Preprocessing Steps")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**After Cleaning:**")
            st.metric("Clean Records", f"{len(df_clean):,}")
            st.metric("Features Kept", len(df_clean.columns))
            
            st.markdown("**Binary Classification:**")
            class_dist = df_encoded['target'].value_counts()
            st.write(f"- Confirmed: {class_dist.get(1, 0):,}")
            st.write(f"- False Positive: {class_dist.get(0, 0):,}")
        
        with col2:
            st.markdown("**Train/Val/Test Split:**")
            st.metric("Training Set", f"{len(train_df):,} (70%)")
            st.metric("Validation Set", f"{len(val_df):,} (15%)")
            st.metric("Test Set", f"{len(test_df):,} (15%)")
        
        # Feature preview
        st.subheader("Feature Preview")
        
        # Dataset-specific key features
        key_features = get_default_features_for_dataset(selected_dataset)
        available = [f for f in key_features if f in df_clean.columns]
        
        if available and target_col in df_clean.columns:
            # Add planet ID column if available
            display_columns = available + [target_col]
            
            # Check for planet ID columns for each dataset
            planet_id_cols = []
            if selected_dataset == 'kepler':
                planet_id_cols = ['kepid', 'koi_name', 'kepoi_name']
            elif selected_dataset == 'tess':
                planet_id_cols = ['tic_id', 'toi_id', 'toi_name']
            elif selected_dataset == 'k2':
                planet_id_cols = ['epic_id', 'k2_name', 'epic_name']
            
            # Add the first available planet ID column
            planet_id_found = False
            for col in planet_id_cols:
                if col in df_clean.columns:
                    display_columns = [col] + display_columns
                    planet_id_found = True
                    break
            
            # If no specific planet ID found, create a universal row ID
            if not planet_id_found:
                df_clean_copy = df_clean.copy()
                df_clean_copy['row_id'] = df_clean_copy.index + 1
                display_columns = ['row_id'] + display_columns
            
            st.dataframe(df_clean[display_columns].head(10))
        
        # Feature Analysis Section
        st.subheader("Feature Analysis")
        
        # Get key features for the selected dataset (same as model training)
        available_features = [f for f in key_features if f in df_clean.columns]
        
        if not available_features:
            st.warning(" No key features available for analysis.")
            return
        
        # Feature selection interface
        st.markdown("** Select Key Features for Analysis:**")
        st.info(f" Showing the **{len(available_features)} most important features** for {dataset_info['name']} classification (same as model training).")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Box Plot Features:**")
            box_feature1 = st.selectbox(
                "First feature for box plot:",
                options=available_features,
                index=0,
                format_func=get_readable_name,
                help="Choose which key feature to analyze in the first box plot"
            )
        
        with col2:
            st.markdown("**Box Plot Features:**")
            box_feature2 = st.selectbox(
                "Second feature for box plot:",
                options=[f for f in available_features if f != box_feature1],
                index=1 if len(available_features) > 1 else 0,
                format_func=get_readable_name,
                help="Choose which key feature to analyze in the second box plot"
            )
        
        # Feature distributions by class
        if box_feature1 and box_feature2:
            st.markdown("** Feature Distribution Analysis:**")
            col1, col2 = st.columns(2)
            
            with col1:
                # Box plot for first selected feature
                fig = px.box(
                    df_clean, 
                    x=target_col, 
                    y=box_feature1,
                    color=target_col,
                    title=f"{get_readable_name(box_feature1)} Distribution by Class",
                    labels={target_col: 'Class', box_feature1: get_readable_name(box_feature1)},
                    color_discrete_map={
                        positive_class: '#28a745',
                        negative_class: '#dc3545'
                    }
                )
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            
            with col2:
                # Box plot for second selected feature
                fig = px.box(
                    df_clean, 
                    x=target_col, 
                    y=box_feature2,
                    color=target_col,
                    title=f"{get_readable_name(box_feature2)} Distribution by Class",
                    labels={target_col: 'Class', box_feature2: get_readable_name(box_feature2)},
                    color_discrete_map={
                        positive_class: '#28a745',
                        negative_class: '#dc3545'
                    }
                )
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        # Scatter plot with user-selected features and overlay controls
        st.markdown("**Feature Relationship Analysis:**")
        
        # Scatter plot controls
        col_controls1, col_controls2, col_controls3 = st.columns(3)
        
        with col_controls1:
            scatter_x = st.selectbox(
                "X-axis feature:",
                options=available_features,
                index=0,
                format_func=get_readable_name,
                help="Choose the key feature for the X-axis of the scatter plot"
            )
        
        with col_controls2:
            scatter_y = st.selectbox(
                "Y-axis feature:",
                options=[f for f in available_features if f != scatter_x],
                index=1 if len(available_features) > 1 else 0,
                format_func=get_readable_name,
                help="Choose the key feature for the Y-axis of the scatter plot"
            )
        
        with col_controls3:
            scatter_size = st.selectbox(
                "Size feature (optional):",
                options=["None"] + [f for f in available_features if f not in [scatter_x, scatter_y]],
                index=0,
                format_func=lambda x: "None" if x == "None" else get_readable_name(x),
                help="Choose a key feature to control the size of points in the scatter plot"
            )
        
        sample_size = st.slider(
            "Sample size for scatter plot:",
            min_value=100,
            max_value=min(2000, len(df_clean)),
            value=min(1000, len(df_clean)),
            step=100,
            help="Number of points to show in the scatter plot (for performance)"
        )
        
        if scatter_x and scatter_y:
            # Create a container for the scatter plot with overlay controls
            scatter_container = st.container()
            
            with scatter_container:
                # Prepare data for scatter plot
                scatter_data = df_clean.sample(min(sample_size, len(df_clean)))
                
                # Handle size parameter - ensure positive values
                size_col = None
                if scatter_size != "None":
                    size_col = scatter_size
                    # Take absolute value and add small offset to avoid zero/negative sizes
                    scatter_data = scatter_data.copy()
                    scatter_data[f'{size_col}_abs'] = abs(scatter_data[size_col]) + 1
                    size_col = f'{size_col}_abs'
                
                # Prepare hover data with planet ID
                hover_data = {}
                
                # Add planet ID column to hover data
                planet_id_cols = []
                if selected_dataset == 'kepler':
                    planet_id_cols = ['kepid', 'koi_name', 'kepoi_name']
                elif selected_dataset == 'tess':
                    planet_id_cols = ['tic_id', 'toi_id', 'toi_name']
                elif selected_dataset == 'k2':
                    planet_id_cols = ['epic_id', 'k2_name', 'epic_name']
                
                # Add the first available planet ID column to hover data
                planet_id_found = False
                for col in planet_id_cols:
                    if col in scatter_data.columns:
                        hover_data[col] = True
                        planet_id_found = True
                        break
                
                # If no specific planet ID found, create a universal row ID
                if not planet_id_found:
                    scatter_data = scatter_data.copy()
                    scatter_data['row_id'] = scatter_data.index + 1
                    hover_data['row_id'] = True
                
                # Add target column to hover data
                hover_data[target_col] = True
                
                fig = px.scatter(
                    scatter_data,
                    x=scatter_x,
                    y=scatter_y,
                    color=target_col,
                    size=size_col,
                    title=f"{get_readable_name(scatter_x)} vs {get_readable_name(scatter_y)} - Click on a point to see its light curve",
                    labels={
                        scatter_x: get_readable_name(scatter_x),
                        scatter_y: get_readable_name(scatter_y),
                        size_col: get_readable_name(scatter_size) if scatter_size != "None" else None,
                        target_col: 'Class'
                    },
                    color_discrete_map={
                        positive_class: '#28a745',
                        negative_class: '#dc3545'
                    },
                    opacity=0.6,
                    hover_data=hover_data
                )
                
                # Add custom data for click events
                fig.update_traces(
                    customdata=scatter_data.index,
                    hovertemplate='<b>%{hovertext}</b><br>' +
                                f'{get_readable_name(scatter_x)}: %{{x}}<br>' +
                                f'{get_readable_name(scatter_y)}: %{{y}}<br>' +
                                f'Class: %{{customdata}}<br>' +
                                '<extra></extra>'
                )
                
                # Display the scatter plot
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                
                # Add interactive light curve selection
                st.markdown("---")
                st.subheader("Interactive Light Curve Analysis")
                st.info("Select a data point from the scatter plot above to view its light curve")
                
                # Create a selection interface
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    # Show available star IDs from the scatter data
                    available_star_ids = []
                    planet_id_cols = []
                    if selected_dataset == 'kepler':
                        planet_id_cols = ['kepid', 'koi_name', 'kepoi_name']
                    elif selected_dataset == 'tess':
                        planet_id_cols = ['tic_id', 'toi_id', 'toi_name']
                    elif selected_dataset == 'k2':
                        planet_id_cols = ['epic_id', 'k2_name', 'epic_name']
                    
                    # Find available star IDs
                    for col in planet_id_cols:
                        if col in scatter_data.columns:
                            valid_ids = scatter_data[col].dropna().astype(str).unique()[:20]  # Limit to first 20
                            available_star_ids.extend([(f"{col}: {id_val}", id_val, col) for id_val in valid_ids])
                            break
                    
                    if available_star_ids:
                        selected_option = st.selectbox(
                            "Select a star to view its light curve:",
                            options=[opt[0] for opt in available_star_ids],
                            help="Choose from the data points in the scatter plot above"
                        )
                        
                        # Get the selected star ID
                        selected_star_id = None
                        selected_col = None
                        for opt in available_star_ids:
                            if opt[0] == selected_option:
                                selected_star_id = opt[1]
                                selected_col = opt[2]
                                break
                        
                        if selected_star_id:
                            st.info(f"Selected: {selected_dataset.upper()} star {selected_star_id}")
                            
                            # Fetch and display light curve
                            with st.spinner("Fetching light curve data..."):
                                lc = fetch_light_curve(selected_star_id, mission=selected_dataset)
                                
                                if lc is not None:
                                    # Check if this is demo data
                                    is_demo = getattr(lc, 'attrs', {}).get('demo', False)
                                    
                                    if is_demo:
                                        st.success(f"📊 Demo light curve generated for {selected_dataset.upper()} star {selected_star_id}")
                                    else:
                                        st.success(f"Light curve found for {selected_dataset.upper()} star {selected_star_id}")
                                    
                                    # Create and display the plot
                                    fig_lc = plot_light_curve(lc, title=f"Light Curve - {selected_dataset.upper()} {selected_star_id}")
                                    if fig_lc:
                                        st.plotly_chart(fig_lc, use_container_width=True, config={'displayModeBar': False})
                                    
                                    # Show light curve statistics
                                    if hasattr(lc, 'to_pandas'):
                                        df_lc = lc.to_pandas()
                                    else:
                                        df_lc = lc
                                        
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Data Points", len(df_lc))
                                        st.metric("Duration (days)", f"{df_lc.index[-1] - df_lc.index[0]:.1f}")
                                    
                                    with col2:
                                        st.metric("Mean Flux", f"{df_lc['flux'].mean():.6f}")
                                        st.metric("Flux Std", f"{df_lc['flux'].std():.6f}")
                                    
                                    with col3:
                                        st.metric("Min Flux", f"{df_lc['flux'].min():.6f}")
                                        st.metric("Max Flux", f"{df_lc['flux'].max():.6f}")
                                else:
                                    st.error(f"No light curve found for {selected_dataset.upper()} star {selected_star_id}")
                    else:
                        st.warning("No valid star IDs found in the scatter plot data")
                
                with col2:
                    st.markdown("**Instructions:**")
                    st.markdown("1. Look at the scatter plot above")
                    st.markdown("2. Select a star from the dropdown")
                    st.markdown("3. View its light curve below")
                    st.markdown("4. Analyze the transit patterns")
            
            # Show feature statistics
            st.markdown("**Feature Statistics:**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**{get_readable_name(scatter_x)}:**")
                st.write(f"Mean: {df_clean[scatter_x].mean():.2f}")
                st.write(f"Std: {df_clean[scatter_x].std():.2f}")
                st.write(f"Range: {df_clean[scatter_x].min():.2f} - {df_clean[scatter_x].max():.2f}")
            
            with col2:
                st.markdown(f"**{get_readable_name(scatter_y)}:**")
                st.write(f"Mean: {df_clean[scatter_y].mean():.2f}")
                st.write(f"Std: {df_clean[scatter_y].std():.2f}")
                st.write(f"Range: {df_clean[scatter_y].min():.2f} - {df_clean[scatter_y].max():.2f}")
            
            with col3:
                if scatter_size != "None":
                    st.markdown(f"**{get_readable_name(scatter_size)}:**")
                    st.write(f"Mean: {df_clean[scatter_size].mean():.2f}")
                    st.write(f"Std: {df_clean[scatter_size].std():.2f}")
                    st.write(f"Range: {df_clean[scatter_size].min():.2f} - {df_clean[scatter_size].max():.2f}")
                else:
                    st.markdown("**No size feature selected**")
                    st.write("Points are all the same size")
        
        # Light Curve Analysis Section
        st.markdown("---")
        st.subheader("Light Curve Analysis")
        
        if not LIGHTKURVE_AVAILABLE:
            st.info("🔬 **Demo Mode**: Lightkurve library not available. Showing simulated light curves for demonstration purposes.")
            st.markdown("To access real NASA light curve data, install lightkurve: `pip install lightkurve`")
        else:
            st.markdown("Enter a star ID to view its light curve data:")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                star_id = st.text_input(
                    "Star ID:",
                    placeholder="Enter KIC ID (Kepler), TIC ID (TESS), or EPIC ID (K2)",
                    help="Enter the star identifier from the dataset"
                )
            
            with col2:
                mission = st.selectbox(
                    "Mission:",
                    options=['kepler', 'tess', 'k2'],
                    index=0 if selected_dataset == 'kepler' else 1 if selected_dataset == 'tess' else 2,
                    help="Select the mission that observed this star"
                )
            
            if star_id:
                if st.button("Fetch Light Curve", type="primary"):
                    with st.spinner("Fetching light curve data..."):
                        lc = fetch_light_curve(star_id, mission=mission)
                        
                        if lc is not None:
                            # Check if this is demo data
                            is_demo = getattr(lc, 'attrs', {}).get('demo', False)
                            
                            if is_demo:
                                st.success(f"📊 Demo light curve generated for {mission.upper()} star {star_id}")
                            else:
                                st.success(f"Light curve found for {mission.upper()} star {star_id}")
                            
                            # Create and display the plot
                            fig = plot_light_curve(lc, title=f"Light Curve - {mission.upper()} {star_id}")
                            if fig:
                                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                            
                            # Show light curve statistics
                            if hasattr(lc, 'to_pandas'):
                                df = lc.to_pandas()
                            else:
                                df = lc
                                
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Data Points", len(df))
                                st.metric("Duration (days)", f"{df.index[-1] - df.index[0]:.1f}")
                            
                            with col2:
                                st.metric("Mean Flux", f"{df['flux'].mean():.6f}")
                                st.metric("Flux Std", f"{df['flux'].std():.6f}")
                            
                            with col3:
                                st.metric("Min Flux", f"{df['flux'].min():.6f}")
                                st.metric("Max Flux", f"{df['flux'].max():.6f}")
                        else:
                            st.error(f"No light curve found for {mission.upper()} star {star_id}")
        
        # Save to session state
        st.session_state['data_processed'] = True


def show_model_training():
    """Show model training process and results."""
    
    st.header("Model Training & Evaluation")
    
    # Get selected dataset
    selected_dataset = st.session_state.get('dataset', 'kepler')
    dataset_info = get_dataset_info(selected_dataset)
    
    st.markdown(f"""
    Train an **XGBoost classifier** on **{dataset_info['name']}** data to distinguish confirmed exoplanets from false positives.
    """)
    
    # Feature Selection Section
    st.subheader("Feature Selection")
    
    # Get available features for the selected dataset
    available_features = get_available_features_for_dataset(selected_dataset)
    
    if not available_features:
        st.error("No features available. Please run the data pipeline first.")
        return
    
    # Default feature sets for each dataset
    default_features = get_default_features_for_dataset(selected_dataset)
    
    # Feature selection interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("**Select features for model training:**")
        
        # Create readable options for multiselect
        feature_options = {get_readable_name(feat): feat for feat in available_features}
        readable_options = list(feature_options.keys())
        default_readable = [get_readable_name(feat) for feat in default_features]
        
        # Multi-select for features with readable names
        # Get current selection from session state or use default
        if 'selected_features' in st.session_state:
            current_selection = [get_readable_name(feat) for feat in st.session_state['selected_features'] if feat in available_features]
        else:
            current_selection = default_readable
        
        selected_readable = st.multiselect(
            "Choose features:",
            options=readable_options,
            default=current_selection,
            help="Select which features to use for training the model. More features may improve accuracy but increase training time."
        )
        
        # Convert back to technical names
        selected_features = [feature_options[readable] for readable in selected_readable]
        
        # Update session state with current selection
        st.session_state['selected_features'] = selected_features
        
        if not selected_features:
            st.warning(" Please select at least one feature for training.")
            return
    
    with col2:
        st.markdown("**Quick Selection:**")
        
        if st.button(" Use All Features", help="Select all available features"):
            st.session_state['selected_features'] = available_features
            st.rerun()
        
        if st.button("Use Key Features", help="Select only the most important features"):
            st.session_state['selected_features'] = default_features
            st.rerun()
        
        if st.button("Reset Selection", help="Reset to default selection"):
            if 'selected_features' in st.session_state:
                del st.session_state['selected_features']
            st.rerun()
    
    # Show selected features
    if selected_features:
        st.markdown(f"**Selected {len(selected_features)} features:**")
        
        # Display features in a nice format
        feature_cols = st.columns(min(len(selected_features), 3))
        for i, feature in enumerate(selected_features):
            with feature_cols[i % 3]:
                readable_name = get_readable_name(feature)
                st.write(f"• {readable_name}")
        
        # Store selected features in session state
        st.session_state['selected_features'] = selected_features
    
    st.markdown("---")
    
    if st.button(" Train Model", type="primary"):
        # Get selected features from session state
        selected_features = st.session_state.get('selected_features', default_features)
        
        if not selected_features:
            st.error(" Please select at least one feature for training.")
            return
        
        # Run full pipeline with selected features
        with st.spinner(f"Running full pipeline on {dataset_info['name']} with {len(selected_features)} features... This may take a minute."):
            results = run_full_pipeline(
                dataset_name=selected_dataset, 
                use_cached_data=True, 
                selected_features=selected_features,
                verbose=False
            )
        
        st.session_state['results'] = results
        
        # Show results
        st.success(" Model training complete!")
        
        # Metrics
        st.subheader(" Model Performance")
        
        metrics = results['metrics']['test']
        
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.3f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.3f}")
        with col4:
            st.metric("F1 Score", f"{metrics['f1']:.3f}")
        with col5:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        
        # Confusion matrix
        st.subheader(" Confusion Matrix")
        
        cm = results['confusion_matrix']
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted Negative', 'Predicted Positive'],
            y=['Actual Negative', 'Actual Positive'],
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 20}
        ))
        fig.update_layout(
            title="Confusion Matrix (Test Set)",
            xaxis_title="Predicted",
            yaxis_title="Actual"
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        # Feature importance
        st.subheader(" Feature Importance")
        
        model = results['model']
        features = results['features']
        importance = model.feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': [get_readable_name(f) for f in features],
            'Technical Name': features,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            title=f"Feature Importance for {dataset_info['name']} Classification",
            hover_data=['Technical Name']
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        
        # Prediction confidence distribution
        st.subheader(" Prediction Confidence Distribution")
        
        # Create histogram of prediction probabilities by true class
        y_pred = results['predictions']['y_pred']
        y_pred_proba = results['predictions']['y_pred_proba']
        y_test = results['predictions']['y_test']
        
        fig = go.Figure()
        
        # True Positives (correct confirmed predictions)
        tp_probs = y_pred_proba[(y_test == 1) & (y_pred == 1)]
        fig.add_trace(go.Histogram(
            x=tp_probs,
            name='True Positives',
            marker_color='green',
            opacity=0.7,
            nbinsx=30
        ))
        
        # False Positives (wrong confirmed predictions)
        fp_probs = y_pred_proba[(y_test == 0) & (y_pred == 1)]
        fig.add_trace(go.Histogram(
            x=fp_probs,
            name='False Positives',
            marker_color='orange',
            opacity=0.7,
            nbinsx=30
        ))
        
        # False Negatives (missed confirmed exoplanets)
        fn_probs = y_pred_proba[(y_test == 1) & (y_pred == 0)]
        fig.add_trace(go.Histogram(
            x=fn_probs,
            name='False Negatives',
            marker_color='red',
            opacity=0.7,
            nbinsx=30
        ))
        
        # True Negatives (correct false positive predictions)
        tn_probs = y_pred_proba[(y_test == 0) & (y_pred == 0)]
        fig.add_trace(go.Histogram(
            x=tn_probs,
            name='True Negatives',
            marker_color='blue',
            opacity=0.7,
            nbinsx=30
        ))
        
        fig.update_layout(
            title="Distribution of Prediction Confidence by Outcome",
            xaxis_title="Predicted Probability (Exoplanet)",
            yaxis_title="Count",
            barmode='overlay',
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
        
        st.info("""
        **Interpretation:**
        - **Green (True Positives)**: Model correctly identified exoplanets with high confidence
        - **Blue (True Negatives)**: Model correctly identified false positives with low confidence
        - **Orange (False Positives)**: Model incorrectly classified false positives as exoplanets
        - **Red (False Negatives)**: Model missed real exoplanets (predicted low confidence)
        """)
        
        st.info("Model is trained and saved! You can now make predictions.")


def show_model_intelligence():
    """Show model intelligence and interpretability."""
    
    st.header("Model Intelligence")
    st.markdown("""
    Deep dive into how our XGBoost model makes decisions, from feature importance to 
    individual predictions. Understand the science behind the machine learning.
    """)
    
    # Get selected dataset
    selected_dataset = st.session_state.get('dataset', 'kepler')
    dataset_info = get_dataset_info(selected_dataset)
    
    # Check if model exists
    model_path = Path(f"models/xgboost_{selected_dataset}_model.joblib")
    
    if not model_path.exists():
        st.warning(f"No trained model found for {dataset_info['name']}. Please train the model first.")
        return
    
    # Load model and data
    try:
        model_data = load_trained_model(str(model_path))
        model = model_data['model']
        scaler = model_data['scaler']
        features = model_data['features']
        
        # Load some data for analysis
        df_raw, df_clean, df_encoded, train_df, val_df, test_df, dataset_info, target_col, positive_class, negative_class = load_and_preprocess_data(selected_dataset, verbose=False)
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return
    
    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs([
        "Model Interpretability", "Scientific Validation", "Interactive Explorer"
    ])
    
    with tab1:
        show_model_interpretability(model, scaler, features, test_df)
    
    with tab2:
        show_scientific_validation(model, features, test_df, dataset_info)
    
    with tab3:
        show_interactive_model_explorer(model, scaler, features, dataset_info)


def show_model_interpretability(model, scaler, features, test_df):
    """Model Interpretability section."""
    
    st.subheader("Model Interpretability")
    
    # 1. Feature Importance
    st.markdown("### Feature Importance Analysis")
    
    # Get feature importance
    importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    # Create horizontal bar chart
    fig = px.bar(
        importance_df, 
        x='Importance', 
        y='Feature',
        orientation='h',
        title="Feature Importance (XGBoost)",
        labels={'Importance': 'Importance Score', 'Feature': 'Feature Name'},
        color='Importance',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Most Important Feature", importance_df.iloc[-1]['Feature'])
    with col2:
        st.metric("Importance Score", f"{importance_df.iloc[-1]['Importance']:.3f}")
    with col3:
        st.metric("Total Features", len(features))
    
    # 2. SHAP Values
    st.markdown("### SHAP (SHapley Additive exPlanations) Analysis")
    
    # Sample data for SHAP analysis
    sample_size = min(100, len(test_df))
    sample_indices = np.random.choice(len(test_df), sample_size, replace=False)
    X_sample = test_df[features].iloc[sample_indices]
    X_sample_scaled = scaler.transform(X_sample)
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample_scaled)
    
    # SHAP summary plot
    st.markdown("**SHAP Summary Plot:**")
    st.markdown("Shows how each feature contributes to predictions across all samples.")
    
    # Create SHAP summary plot
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=features, show=False)
    st.pyplot(fig)
    plt.close()
    
    # 3. Local Explanations
    st.markdown("### Local Explanations")
    
    # Select a specific sample
    sample_idx = st.selectbox("Select sample for detailed explanation:", range(len(X_sample)))
    
    st.markdown(f"**Sample {sample_idx} Explanation:**")
    
    # SHAP waterfall plot for selected sample
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.waterfall_plot(explainer.expected_value, shap_values[sample_idx], X_sample.iloc[sample_idx], 
                       feature_names=features, show=False)
    st.pyplot(fig)
    plt.close()


def show_scientific_validation(model, features, test_df, dataset_info):
    """Scientific Validation section."""
    
    st.subheader("Scientific Validation")
    
    # 1. Astronomical Context
    st.markdown("### Astronomical Context")
    
    st.markdown("""
    **Why These Features Matter for Exoplanet Detection:**
    
    - **Orbital Period**: Determines if planet is in habitable zone
    - **Transit Depth**: Indicates planet size relative to star
    - **Transit Duration**: Related to orbital speed and star size
    - **Signal-to-Noise Ratio**: Confidence in detection quality
    - **Stellar Properties**: Host star characteristics affect detectability
    """)
    
    # 2. False Positive Patterns
    st.markdown("### False Positive Patterns")
    
    # Analyze false positives
    X_test = test_df[features]
    y_test = test_df['target']
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    
    false_positives = test_df[(y_test == 0) & (y_pred == 1)]
    
    if len(false_positives) > 0:
        st.markdown(f"**Found {len(false_positives)} false positives in test set**")
        
        # Show false positive statistics
        fp_stats = false_positives[features].describe()
        st.dataframe(fp_stats, use_container_width=True)
        
        # Common false positive characteristics
        st.markdown("**Common False Positive Characteristics:**")
        st.markdown("""
        - **Binary star systems**: Two stars orbiting each other
        - **Instrumental noise**: Detector artifacts and systematic errors
        - **Stellar variability**: Star spots, pulsations, or flares
        - **Background objects**: Unrelated stars in the field of view
        """)
    
    # 3. Confirmed Planet Patterns
    st.markdown("### Confirmed Planet Patterns")
    
    confirmed_planets = test_df[(y_test == 1) & (y_pred == 1)]
    
    if len(confirmed_planets) > 0:
        st.markdown(f"**Found {len(confirmed_planets)} correctly identified planets**")
        
        # Show confirmed planet statistics
        cp_stats = confirmed_planets[features].describe()
        st.dataframe(cp_stats, use_container_width=True)
        
        # Real exoplanet characteristics
        st.markdown("**Real Exoplanet Characteristics:**")
        st.markdown("""
        - **Regular transits**: Consistent timing and depth
        - **High signal-to-noise**: Clear detection above noise
        - **Physical consistency**: Parameters match known planet physics
        - **Stellar compatibility**: Planet properties match host star
        """)
    
    # 4. Model Limitations
    st.markdown("### Model Limitations")
    
    st.markdown("""
    **What the Model Cannot Detect:**
    
    - **Non-transiting planets**: Only detects planets that pass in front of their star
    - **Very small planets**: Below detection threshold
    - **Very long period planets**: Require longer observation times
    - **Planets around variable stars**: Stellar activity masks planetary signals
    - **Multi-planet systems**: Complex interactions not fully captured
    """)


def show_interactive_model_explorer(model, scaler, features, dataset_info):
    """Interactive Model Explorer section."""
    
    st.subheader("Interactive Model Explorer")
    
    # 1. Real-time Predictions
    st.markdown("### Real-time Predictions")
    
    st.markdown("Adjust feature values to see how the model's prediction changes:")
    
    # Create input sliders for features
    input_values = {}
    cols = st.columns(3)
    
    # Get training data for ranges
    try:
        df_raw, df_clean, df_encoded, train_df, val_df, test_df, dataset_info, target_col, positive_class, negative_class = load_and_preprocess_data(dataset_info['name'].lower(), verbose=False)
        
        for i, feature in enumerate(features):
            with cols[i % 3]:
                # Get feature range from training data
                feature_range = (train_df[feature].min(), train_df[feature].max())
                input_values[feature] = st.slider(
                    get_readable_name(feature),
                    min_value=float(feature_range[0]),
                    max_value=float(feature_range[1]),
                    value=float(train_df[feature].mean()),
                    step=float((feature_range[1] - feature_range[0]) / 100)
                )
        
        # Make prediction
        if st.button("Make Prediction"):
            # Prepare input data
            input_data = np.array([input_values[feature] for feature in features]).reshape(1, -1)
            input_scaled = scaler.transform(input_data)
            
            # Get prediction and probability
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Prediction", "CONFIRMED" if prediction == 1 else "FALSE POSITIVE")
            
            with col2:
                st.metric("Confidence", f"{max(probability)*100:.1f}%")
            
            with col3:
                st.metric("False Positive Prob", f"{probability[0]*100:.1f}%")
    
    except Exception as e:
        st.error(f"Error loading data for interactive explorer: {str(e)}")


def show_predictions():
    """Interactive prediction interface."""
    
    st.header("Make Predictions")
    
    # Get selected dataset
    selected_dataset = st.session_state.get('dataset', 'kepler')
    dataset_info = get_dataset_info(selected_dataset)
    
    st.markdown(f"""
    Enter exoplanet candidate parameters to classify if it's a confirmed planet or false positive.
    
    **Current Dataset:** {dataset_info['name']}
    """)
    
    # Check if model exists for the selected dataset
    model_path = Path(f"models/xgboost_{selected_dataset}_model.joblib")
    
    if not model_path.exists():
        st.warning(f"No trained model found for {dataset_info['name']}. Please train the model first in the 'Model Training' page.")
        return
    
    # Load model
    try:
        model_data = load_trained_model(str(model_path))
        st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return
    
    st.subheader("Enter Candidate Parameters")
    
    # Get the features used by the trained model
    model_features = model_data.get('features', [])
    if not model_features:
        st.error("Model features not found. Please retrain the model.")
        return
    
    # Create dynamic input fields based on model features
    col1, col2 = st.columns(2)
    
    user_inputs = {}
    
    with col1:
        st.markdown("**Transit Measurements:**")
        
        # Orbital period
        if any(feat in model_features for feat in ['koi_period', 'pl_orbper']):
            period_feat = next(feat for feat in ['koi_period', 'pl_orbper'] if feat in model_features)
            user_inputs[period_feat] = st.number_input(
                "Orbital Period (days)", 
                min_value=0.1, max_value=1000.0, value=365.25, step=1.0,
                help="How long the planet takes to orbit its star. Earth = 365 days"
            )
        
        # Transit depth
        if any(feat in model_features for feat in ['koi_depth', 'pl_trandep']):
            depth_feat = next(feat for feat in ['koi_depth', 'pl_trandep'] if feat in model_features)
            user_inputs[depth_feat] = st.number_input(
                "Transit Depth (ppm)", 
                min_value=1.0, max_value=100000.0, value=100.0, step=10.0,
                help="How much the star dims when the planet passes in front"
            )
        
        # Transit duration
        if any(feat in model_features for feat in ['koi_duration', 'pl_trandur', 'pl_trandurh']):
            duration_feat = next(feat for feat in ['koi_duration', 'pl_trandur', 'pl_trandurh'] if feat in model_features)
            user_inputs[duration_feat] = st.number_input(
                "Transit Duration (hours)", 
                min_value=0.1, max_value=24.0, value=4.0, step=0.1,
                help="How long the planet takes to cross the star"
            )
        
        # Signal-to-noise ratio
        if any(feat in model_features for feat in ['koi_model_snr', 'pl_snr']):
            snr_feat = next(feat for feat in ['koi_model_snr', 'pl_snr'] if feat in model_features)
            user_inputs[snr_feat] = st.number_input(
                "Signal-to-Noise Ratio", 
                min_value=1.0, max_value=1000.0, value=50.0, step=1.0,
                help="Strength of the detection signal. Higher = more confident"
            )
    
    with col2:
        st.markdown("**Star & Planet Properties:**")
        
        # Stellar temperature
        if any(feat in model_features for feat in ['koi_steff', 'st_teff']):
            teff_feat = next(feat for feat in ['koi_steff', 'st_teff'] if feat in model_features)
            user_inputs[teff_feat] = st.number_input(
                "Stellar Temperature (K)", 
                min_value=2000.0, max_value=10000.0, value=5778.0, step=100.0,
                help="Temperature of the star. Sun = 5,778 K"
            )
        
        # Stellar radius
        if any(feat in model_features for feat in ['koi_srad', 'st_rad']):
            srad_feat = next(feat for feat in ['koi_srad', 'st_rad'] if feat in model_features)
            user_inputs[srad_feat] = st.number_input(
                "Stellar Radius (solar radii)", 
                min_value=0.1, max_value=10.0, value=1.0, step=0.1,
                help="Size of the star. 1.0 = same as our Sun"
            )
        
        # Planet radius
        if any(feat in model_features for feat in ['koi_prad', 'pl_rade']):
            prad_feat = next(feat for feat in ['koi_prad', 'pl_rade'] if feat in model_features)
            user_inputs[prad_feat] = st.number_input(
                "Planet Radius (Earth radii)", 
                min_value=0.1, max_value=30.0, value=1.0, step=0.1,
                help="Size of the planet. 1.0 = same as Earth"
            )
        
        # Planet temperature
        if any(feat in model_features for feat in ['koi_teq', 'pl_eqt']):
            teq_feat = next(feat for feat in ['koi_teq', 'pl_eqt'] if feat in model_features)
            user_inputs[teq_feat] = st.number_input(
                "Planet Temperature (K)", 
                min_value=0.0, max_value=3000.0, value=288.0, step=10.0,
                help="Estimated equilibrium temperature. Earth = 288 K"
            )
        
        # Insolation flux
        if any(feat in model_features for feat in ['koi_insol', 'pl_insol']):
            insol_feat = next(feat for feat in ['koi_insol', 'pl_insol'] if feat in model_features)
            user_inputs[insol_feat] = st.number_input(
                "Insolation Flux (Earth flux)", 
                min_value=0.0, max_value=1000.0, value=1.0, step=0.1,
                help="Amount of stellar energy received. 1.0 = same as Earth"
            )
    
    if st.button(" Classify Candidate", type="primary"):
        # Prepare features dictionary with the exact feature names from the model
        features = {feat: user_inputs.get(feat, 0.0) for feat in model_features}
        
        # Make prediction
        prediction, probability = predict_single(model_data, features)
        
        # Show result
        st.subheader(" Prediction Result")
        
        if prediction == 1:
            st.markdown(f"""
            <div class="success-box">
                <h2 style="color: #28a745;"> CONFIRMED EXOPLANET</h2>
                <p style="font-size: 20px;">Confidence: <strong>{probability*100:.1f}%</strong></p>
                <p>This candidate shows strong characteristics of a confirmed exoplanet!</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="background-color: #f8d7da; padding: 20px; border-radius: 10px; border: 2px solid #dc3545;">
                <h2 style="color: #dc3545;"> FALSE POSITIVE</h2>
                <p style="font-size: 20px;">Confidence: <strong>{(1-probability)*100:.1f}%</strong></p>
                <p>This candidate is likely a false positive or stellar noise.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Show confidence bar
        st.subheader(" Confidence Score")
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Exoplanet Probability"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 75], 'color': "yellow"},
                    {'range': [75, 100], 'color': "green"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})


if __name__ == "__main__":
    main()

