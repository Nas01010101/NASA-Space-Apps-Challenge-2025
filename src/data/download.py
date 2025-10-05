"""
Data download utilities for NASA Exoplanet Archive datasets.

Functions for fetching KOI, K2, and TESS data via TAP service or bulk downloads.
"""

import requests
import pandas as pd
from pathlib import Path
from typing import Optional
import time

def save_and_cache_data(df, output_path, dataset_name, verbose=False):
    """Helper function to save data and handle caching."""
    try:
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to cache
        df.to_csv(output_path, index=False)
        if verbose:
            print(f"✓ Saved {len(df)} rows to {output_path}")
        
        return df
    
    except Exception as e:
        print(f"❌ Error saving {dataset_name} data: {e}")
        return df


def fetch_koi_data(
    output_path: Optional[str] = None,
    use_cache: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Fetch Kepler Objects of Interest (KOI) dataset from NASA Exoplanet Archive.
    
    Downloads the cumulative KOI table containing all Kepler planet candidates
    with their transit characteristics, stellar parameters, and dispositions.
    
    Args:
        output_path: Path to save downloaded CSV (default: data/koi_data.csv)
        use_cache: If True, use cached file if it exists
        verbose: If True, print progress messages
        
    Returns:
        DataFrame containing KOI data
        
    Example:
        >>> df = fetch_koi_data()
        >>> print(df.shape)
        (9564, 48)
        >>> print(df['koi_disposition'].value_counts())
    """
    if output_path is None:
        output_path = Path(__file__).parent.parent.parent / "data" / "koi_data.csv"
    else:
        output_path = Path(output_path)
    
    # Check cache
    if use_cache and output_path.exists():
        if verbose:
            print(f"✓ Loading cached data from {output_path}")
        df = pd.read_csv(output_path)
        if verbose:
            print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    
    # Download from NASA Exoplanet Archive
    if verbose:
        print("📡 Downloading KOI data from NASA Exoplanet Archive...")
    
    # SQL query to fetch KOI cumulative table
    # Only get entries with disposition labels (for training)
    query = """
    SELECT * FROM cumulative 
    WHERE koi_disposition IS NOT NULL
    """
    
    try:
        df = download_via_tap(query, verbose=verbose)
        
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to cache
        df.to_csv(output_path, index=False)
        if verbose:
            print(f"✓ Saved {len(df)} rows to {output_path}")
        
        return df
    
    except Exception as e:
        print(f"❌ Error downloading KOI data: {e}")
        print("\n💡 Alternative: Download manually from:")
        print("   https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative")
        print(f"   Save as: {output_path}")
        raise


def fetch_k2_data(
    output_path: Optional[str] = None,
    use_cache: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Fetch K2 Planets and Candidates from NASA Exoplanet Archive.
    
    The K2 mission was the extended mission of Kepler, observing different
    fields across the sky. This dataset contains confirmed planets and 
    planet candidates from K2.
    
    Args:
        output_path: Path to save downloaded CSV (default: data/k2_data.csv)
        use_cache: If True, use cached file if it exists
        verbose: If True, print progress messages
        
    Returns:
        DataFrame containing K2 data
        
    Example:
        >>> df = fetch_k2_data()
        >>> print(df.shape)
        >>> print(df['pl_name'].head())
    
    Note:
        Dataset from: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc
    """
    if output_path is None:
        output_path = Path(__file__).parent.parent.parent / "data" / "k2_data.csv"
    else:
        output_path = Path(output_path)
    
    # Check cache
    if use_cache and output_path.exists():
        if verbose:
            print(f"✓ Loading cached K2 data from {output_path}")
        df = pd.read_csv(output_path)
        if verbose:
            print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    
    # Download from NASA Exoplanet Archive
    if verbose:
        print("📡 Downloading K2 data from NASA Exoplanet Archive...")
    
    # SQL query for K2 planets and candidates table
    # Note: K2 table doesn't have a simple disposition column like KOI
    # We'll fetch all and filter during preprocessing
    query = """
    SELECT * FROM k2pandc
    """
    
    try:
        df = download_via_tap(query, verbose=verbose)
        
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to cache
        df.to_csv(output_path, index=False)
        if verbose:
            print(f"✓ Saved {len(df)} rows to {output_path}")
        
        return df
    
    except Exception as e:
        print(f"❌ Error downloading K2 data: {e}")
        print("\n💡 Alternative: Download manually from:")
        print("   https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc")
        print(f"   Save as: {output_path}")
        raise


def fetch_tess_data(
    output_path: Optional[str] = None,
    use_cache: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Fetch TESS Objects of Interest (TOI) data from NASA Exoplanet Archive.
    
    TESS (Transiting Exoplanet Survey Satellite) is NASA's current exoplanet
    hunter. This dataset contains TESS planet candidates and confirmed planets.
    
    Args:
        output_path: Path to save downloaded CSV (default: data/tess_data.csv)
        use_cache: If True, use cached file if it exists
        verbose: If True, print progress messages
        
    Returns:
        DataFrame containing TESS TOI data
        
    Example:
        >>> df = fetch_tess_data()
        >>> print(df.shape)
        >>> print(df['tfopwg_disp'].value_counts())
    
    Note:
        Dataset from: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI
    """
    if output_path is None:
        output_path = Path(__file__).parent.parent.parent / "data" / "tess_data.csv"
    else:
        output_path = Path(output_path)
    
    # Check cache
    if use_cache and output_path.exists():
        if verbose:
            print(f"✓ Loading cached TESS data from {output_path}")
        df = pd.read_csv(output_path)
        if verbose:
            print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
        return df
    
    # Download from NASA Exoplanet Archive
    if verbose:
        print("📡 Downloading TESS TOI data from NASA Exoplanet Archive...")
    
    # SQL query for TESS TOI table
    # tfopwg_disp is the disposition column (CP=Confirmed Planet, FP=False Positive, etc.)
    query = """
    SELECT * FROM toi
    WHERE tfopwg_disp IS NOT NULL
    """
    
    try:
        df = download_via_tap(query, verbose=verbose)
        
        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to cache
        df.to_csv(output_path, index=False)
        if verbose:
            print(f"✓ Saved {len(df)} rows to {output_path}")
        
        return df
    
    except Exception as e:
        print(f"❌ Error downloading TESS data: {e}")
        print("\n💡 Alternative: Download manually from:")
        print("   https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI")
        print(f"   Save as: {output_path}")
        raise


def fetch_dataset(
    dataset_name: str = 'kepler',
    use_cache: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Fetch any supported exoplanet dataset by name.
    
    Unified interface for downloading different NASA exoplanet datasets.
    
    Args:
        dataset_name: Which dataset to fetch ('kepler', 'k2', or 'tess')
        use_cache: Use cached data if available
        verbose: Print progress messages
        
    Returns:
        DataFrame with the requested dataset
        
    Example:
        >>> df_kepler = fetch_dataset('kepler')
        >>> df_tess = fetch_dataset('tess')
        >>> df_k2 = fetch_dataset('k2')
    """
    dataset_name = dataset_name.lower()
    
    if dataset_name in ['kepler', 'koi']:
        return fetch_koi_data(use_cache=use_cache, verbose=verbose)
    elif dataset_name == 'k2':
        return fetch_k2_data(use_cache=use_cache, verbose=verbose)
    elif dataset_name == 'tess':
        return fetch_tess_data(use_cache=use_cache, verbose=verbose)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: 'kepler', 'k2', 'tess'")


def get_dataset_info(dataset_name: str = 'kepler') -> dict:
    """
    Get information about a specific dataset including column mappings.
    
    Returns:
        Dictionary with dataset metadata including:
        - name: Display name
        - disposition_col: Column containing classification labels
        - positive_class: Label for confirmed planets
        - negative_class: Label for false positives
        - url: NASA Archive URL
    """
    dataset_name = dataset_name.lower()
    
    info = {
        'kepler': {
            'name': 'Kepler KOI',
            'disposition_col': 'koi_disposition',
            'positive_class': 'CONFIRMED',
            'negative_class': 'FALSE POSITIVE',
            'url': 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative',
            'description': 'Kepler Objects of Interest from the primary Kepler mission (2009-2013)'
        },
        'k2': {
            'name': 'K2 Planets and Candidates',
            'disposition_col': 'disposition',  # Fixed: correct column name
            'positive_class': 'CONFIRMED',
            'negative_class': 'FALSE POSITIVE',
            'url': 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc',
            'description': 'K2 mission extended observations (2014-2018) across different sky fields'
        },
        'tess': {
            'name': 'TESS TOI',
            'disposition_col': 'tfopwg_disp',
            'positive_class': 'CP',  # Confirmed Planet
            'negative_class': 'FP',  # False Positive
            'url': 'https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI',
            'description': 'TESS Objects of Interest from ongoing TESS mission (2018-present)',
            # Full names for display
            'class_names': {
                'PC': 'Planet Candidate',
                'FP': 'False Positive',
                'CP': 'Confirmed Planet',
                'KP': 'Known Planet',
                'APC': 'Ambiguous Planet Candidate',
                'FA': 'False Alarm'
            }
        }
    }
    
    if dataset_name not in info:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from: {list(info.keys())}")
    
    return info[dataset_name]


def download_via_tap(query: str, output_format: str = 'csv', verbose: bool = True) -> pd.DataFrame:
    """
    Generic function to query NASA Exoplanet Archive TAP service.
    
    The TAP (Table Access Protocol) service allows SQL-like queries
    against the NASA Exoplanet Archive database.
    
    Args:
        query: SQL query string for TAP service
        output_format: Output format (csv, json, votable)
        verbose: Print progress messages
        
    Returns:
        DataFrame with query results
        
    Example:
        >>> query = "SELECT * FROM cumulative WHERE koi_disposition='CONFIRMED'"
        >>> df = download_via_tap(query)
    """
    base_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    params = {
        'query': query,
        'format': output_format
    }
    
    if verbose:
        print(f"   Query: {query.strip()[:80]}...")
    
    try:
        # Make request with timeout
        response = requests.get(base_url, params=params, timeout=60)
        response.raise_for_status()  # Raise exception for bad status codes
        
        # Parse CSV response
        from io import StringIO
        df = pd.read_csv(StringIO(response.text))
        
        if verbose:
            print(f"   ✓ Downloaded {len(df)} rows, {len(df.columns)} columns")
        
        return df
    
    except requests.exceptions.Timeout:
        raise Exception("Request timed out. NASA server may be slow. Try again later.")
    except requests.exceptions.RequestException as e:
        raise Exception(f"Network error: {e}")
    except Exception as e:
        raise Exception(f"Failed to parse response: {e}")

