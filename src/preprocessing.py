import pandas as pd
import numpy as np

def clean_data(df):
    """
    Cleans the geochemical dataset by applying filters.
    
    Filters:
    1. LOI < 4.0 wt%
    2. 52 <= SiO2 <= 75 wt%
    3. Remove records with missing essential major oxides (SiO2, Al2O3, MgO)
    """
    initial_shape = df.shape
    
    # Standardize column names
    # Priority for decimal columns if they exist
    potential_lats = ['Lat_Decimal', 'Latitude_Decimal', 'decimalLatitude', 'Lat', 'Latitude', 'LATITUDE']
    potential_lons = ['Lon_Decimal', 'Longitude_Decimal', 'decimalLongitude', 'Lon', 'Longitude', 'LONGITUDE']
    
    # Simple strategy: find the first available from priority list
    found_lat = next((c for c in potential_lats if c in df.columns), None)
    found_lon = next((c for c in potential_lons if c in df.columns), None)
    
    if found_lat:
        df['Lat'] = df[found_lat]
    if found_lon:
        df['Lon'] = df[found_lon]
    
    # 1. Coerce to Numeric
    # Many geochemical datasets contain strings like "< 0.01" or "bdl".
    # We force conversion to numeric, turning these into NaNs.
    for col in df.columns:
        if col in ['SampleID', 'LabID', 'Sample', 'Type', 'Group', 'Location', 'RockType', 'Lithology']:
            continue
        # Attempt conversion
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except Exception:
            pass
            
    # 1. LOI Filter
    if 'LOI' in df.columns:
        df = df[df['LOI'] < 4.0]
    
    # 2. SiO2 Range
    if 'SiO2' in df.columns:
        df = df[(df['SiO2'] >= 52.0) & (df['SiO2'] <= 75.0)]
        
    # 3. Remove records with missing essential major oxides
    essential_oxides = ['SiO2', 'Al2O3', 'MgO']
    df = df.dropna(subset=[c for c in essential_oxides if c in df.columns])
    
    # 4. Handle non-positive values (<= 0)
    # Replace <= 0 with NaN for numerical columns (except Lat/Lon/Depth if applicable)
    # This prevents log(0) errors and geochemically impossible values
    cols_to_clean = [c for c in df.select_dtypes(include=[np.number]).columns 
                     if c not in ['Lat', 'Lon', 'Latitude', 'Longitude', 'Depth', 'Elevation', 'SampleID']]
    
    for col in cols_to_clean:
        # Check if column has values <= 0
        if (df[col] <= 0).any():
            # Count affected
            n_affected = (df[col] <= 0).sum()
            # Replace
            df.loc[df[col] <= 0, col] = np.nan
            # Optional: Warning if many affected?
            # print(f"Warning: {col} has {n_affected} non-positive values replaced with NaN.")

    print(f"Data cleaned: {initial_shape[0]} -> {df.shape[0]} samples.")
    return df

def validate_units(df):
    """
    Checks if major oxides sum to ~100% (90-102%).
    """
    majors = ['SiO2', 'Al2O3', 'Fe2O3', 'FeO', 'MgO', 'CaO', 'Na2O', 'K2O', 'TiO2', 'P2O5', 'MnO']
    present_majors = [c for c in majors if c in df.columns]
    
    if not present_majors:
        print("No major oxides found for unit validation.")
        return df
        
    # Calculate Sum
    df['Sum_Calc'] = df[present_majors].sum(axis=1)
    
    # Check if sum is roughly 100%
    # If data is normalized to 1, sum would be ~1.
    mean_sum = df['Sum_Calc'].mean()
    
    if 0.5 < mean_sum < 1.5:
        print("WARNING: Major oxides appear to be fraction (0-1). converting to wt% (0-100).")
        for col in present_majors:
            df[col] = df[col] * 100.0
        df['Sum_Calc'] = df['Sum_Calc'] * 100.0
        
    # Flag bad sums
    # 85% to 110% allowed (loose due to LOI potential mess or analytical metals)
    bad_sum_mask = (df['Sum_Calc'] < 85.0) | (df['Sum_Calc'] > 110.0)
    n_bad = bad_sum_mask.sum()
    
    if n_bad > 0:
        print(f"WARNING: {n_bad} samples have major oxide sums outside 85-110%. They may be problematic.")
        # Optional: Filter them? 
        # For now, just mark them? 
        # Let's keep them but print warning.
        
    return df

def normalize_anhydrous(df):
    """
    Re-normalizes major oxides to 100% anhydrous.
    """
    majors = ['SiO2', 'Ti', 'TiO2', 'Al2O3', 'Fe2O3', 'Fe2O3T', 'FeO', 'FeO*', 'FeOT', 'MnO', 'MgO', 'CaO', 'Na2O', 'K2O', 'P2O5']
    
    # Identify which majors are present
    present_majors = [c for c in majors if c in df.columns]
    
    if not present_majors:
        return df
        
    # Calculate current sum of these oxides
    current_sum = df[present_majors].sum(axis=1)
    
    # Normalize
    # New_Val = (Old_Val / Sum) * 100
    for col in present_majors:
        df[col] = (df[col] / current_sum) * 100.0
        
    print("Major oxides normalized to 100% anhydrous basis.")
    return df

def convert_oxides(df):
    """
    Converts Fe2O3(total) to FeO* if FeO* is not present.
    Standard conversion: FeO* = Fe2O3_tot * 0.8998
    """
    df = df.copy()
    
    # Check for Total Iron column
    # Common names: Fe2O3T, Fe2O3t, Fe2O3(t), Fe2O3_T, FeOT, FeOt
    # We prioritize calculated FeO* if available, else derive it.
    
    if 'FeO*' in df.columns:
        # Already have it, ensure it's used
        pass
    elif 'FeO' in df.columns:
        # Assume FeO is total if no Fe2O3? Or just use as is.
        # Ideally we want FeO* (total iron as FeO)
        pass
    else:
        # Try to find Fe2O3T
        fe_cols = [c for c in df.columns if 'Fe2O3' in c and any(x in c.upper() for x in ['T', 'TOT'])]
        
        if not fe_cols and 'Fe2O3' in df.columns:
            # Fallback to Fe2O3 assuming it is total or the only iron source
            fe_cols = ['Fe2O3']
            
        if fe_cols:
            col = fe_cols[0]
            # Fe2O3 -> FeO * 0.8998
            df['FeO*'] = df[col] * 0.8998
            print(f"Created FeO* derived from {col}")
            
    # Normalize to 'FeO' column for simplicity in ratios if needed, 
    # but 'FeO*' is the standard notation for total.
    # Let's ensure we have a 'FeO_MgO' calc base.
    
    iron_col = 'FeO*' if 'FeO*' in df.columns else ('FeO' if 'FeO' in df.columns else None)
    
    if iron_col and 'MgO' in df.columns:
        df['FeO_MgO'] = df[iron_col] / df['MgO']
        
    return df
