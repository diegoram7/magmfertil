import pandas as pd
import numpy as np
import pyrolite.geochem


def normalize_ree(df, reference='McDonough1995'):
    """
    Normalizes REE columns to Chondrite using Pyrolite.
    Appends _N suffix to normalized columns.
    """
    # List of REE elements
    ree_elements = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']
    
    # Select present elements
    present_ree = [el for el in ree_elements if el in df.columns]
    
    if not present_ree:
        print("No REE elements found for normalization.")
        return df
    
    # Use Pyrolite to normalize
    # We need to extract the sub-dataframe, normalize, and add back with suffix
    sub_df = df[present_ree]
    
    # Pyrolite normalization methods often operate on pyrolite arrays or via accessors
    # simplistic approach: use pre-defined values if pyrolite accessors fail or for explicit control
    # But pyrolite `pyrochem.normalize_to` is standard.
    
    try:
        # Chondrite McDonough & Sun (1995) CI values (ppm)
        chondrite_mq95 = {
            'La': 0.237, 'Ce': 0.613, 'Pr': 0.0928, 'Nd': 0.457, 'Sm': 0.148, 
            'Eu': 0.0563, 'Gd': 0.197, 'Tb': 0.0361, 'Dy': 0.246, 'Ho': 0.0546, 
            'Er': 0.160, 'Tm': 0.0247, 'Yb': 0.161, 'Lu': 0.0246
        }
        
        # Unit Check
        # If mean of La is < 1.0, it might be wt% or ratio? 
        # Actually La in rocks is usu distinct. 
        # Just warn if very low.
        if 'La' in df.columns:
            mean_la = df['La'].mean()
            if mean_la < 0.01:
                print(f"WARNING: Mean La is {mean_la:.4f}. Check if units are ppm. Normalization assumes ppm.")
                
        for el in present_ree:
             if el in chondrite_mq95:
                 # Check for 0 division just in case
                 if chondrite_mq95[el] != 0:
                    df[f'{el}_N'] = df[el] / chondrite_mq95[el]
                 
    except Exception as e:
        print(f"Error in REE normalization: {e}")
        
    return df

def calculate_ratios(df):
    """
    Calculates key geochemical ratios.
    """
    # Key ratios for fertility
    # Sr/Y, La/Yb, Th/Yb, Nb/Yb, V/Sc, Ba/Nb, Sr/Nb, Th/Nb, FeO/MgO
    
    # Helper to safe divide
    def safe_div(a, b):
        if a in df.columns and b in df.columns:
            return df[a] / df[b]
        return np.nan

    df['Sr_Y'] = safe_div('Sr', 'Y')
    df['La_Yb'] = safe_div('La', 'Yb')
    
    # Normalized La/Yb often useful too, but raw is requested for some checks
    if 'La_N' in df.columns and 'Yb_N' in df.columns:
        df['La_Yb_N'] = df['La_N'] / df['Yb_N']
        
    df['Th_Yb'] = safe_div('Th', 'Yb')
    df['Nb_Yb'] = safe_div('Nb', 'Yb')
    df['V_Sc'] = safe_div('V', 'Sc')
    df['Ba_Nb'] = safe_div('Ba', 'Nb')
    df['Sr_Nb'] = safe_div('Sr', 'Nb')
    df['Th_Nb'] = safe_div('Th', 'Nb')
    # Prefer FeO* (Total) for FeO/MgO ratio, fallback to FeO
    fe_col = 'FeO*' if 'FeO*' in df.columns else ('FeO' if 'FeO' in df.columns else None)
    
    if fe_col and 'MgO' in df.columns:
        df['FeO_MgO'] = df[fe_col] / df['MgO']

    # New Ratios for QA/QC and Petrogenesis
    df['Zr_Hf'] = safe_div('Zr', 'Hf')
    df['Nb_Ta'] = safe_div('Nb', 'Ta')
        
    # Eu anomalies (requires normalized Sm, Eu, Gd)
    if all(col in df.columns for col in ['Sm_N', 'Eu_N', 'Gd_N']):
        # Use geometric mean of Sm and Gd
        # Handle cases where Sm or Gd might be NaN (result will be NaN)
        df['Eu_Eu_star'] = df['Eu_N'] / np.sqrt(df['Sm_N'] * df['Gd_N'])
        
    return df
