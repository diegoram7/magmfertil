import pandas as pd
import numpy as np

def select_features(df):
    """
    Selects only geochemical variables for modeling to ensure geological meaning.
    Excludes spatial coordinates, sample IDs, and non-geochemical metadata.
    """
    # 1. Defined Whitelist of Geochemical Elements (from User request)
    majors = ['SiO2', 'Al2O3', 'Fe2O3', 'MnO', 'MgO', 'CaO', 'Na2O', 'K2O', 'TiO2', 'P2O5', 'LOI', 'Sum', 'FeO*', 'Fe2O3T']
    traces = ['Sc', 'Be', 'V', 'Cr', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Ag', 
              'In', 'Sn', 'Sb', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 
              'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Tl', 'Pb', 'Bi', 'Th', 'U', 'Au', 'Hg', 'Cd', 'TOT/C', 'TOT/S', 'Ti']
    
    # Elements used in labeling proxies (to avoid direct circularity if necessary, 
    # but the user requested ONLY geochemical variables including these, 
    # so we will include them unless they are the exact target).
    # We exclude elements that are typically considered 'ore metals' to prevent 
    # identifying deposits instead of fertility signatures, as per previous constraints.
    forbidden_ore = ['Cu', 'Mo', 'Au', 'Ag', 'As', 'Pb', 'Zn']
    
    # 2. Geochemical Ratios and Normalized values (Derived from elements)
    # These are geologically meaningful (e.g., Sr/Y for pressure, La/Yb for fractionation)
    # We include any column that is a ratio (contains / or _) or normalized (_N)
    # provided it's derived from the whitelist.
    
    geochem_whitelist = majors + traces
    
    # Start filtering
    all_cols = df.columns.tolist()
    
    selected = []
    for col in all_cols:
        # Check if it's an exact element in whitelist (and not forbidden)
        if col in geochem_whitelist and col not in forbidden_ore:
            selected.append(col)
            continue
            
        # Check if it's a ratio (e.g., Sr_Y, V_Sc) or Normalized (e.g., La_N)
        # We verify it's part of the geochemical logic
        if any(x in col for x in ['_N', '_Y', '_Yb', '_Nb', '_Sc', 'FeO_MgO']):
            # Filter out the internal axis bools and labels
            if not any(x in col for x in ['Axis', 'Class', 'Target', 'Sum', 'Lat', 'Lon', 'IGM', 'Sample']):
                selected.append(col)
                
    return selected

def transform_features(df, features):
    """
    Applies log transformation to trace elements that span orders of magnitude.
    """
    df = df.copy()
    
    # Heuristic: if max/min > 1000, apply log
    # Or just list typical trace elements
    trace_elements = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
                      'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Ba', 'Th', 'U', 'V', 'Cr', 'Ni', 'Sc']
    
    for f in features:
        # Check if it's a trace element name (exact match or part of it?)
        # Simple check by name
        is_trace = f in trace_elements or any(x in f for x in ['_N']) # Logic for normalized
        
        if is_trace and f in df.columns:
            # Shift to avoid log(0)
            if df[f].min() <= 0:
                df[f] = np.log1p(df[f])
            else:
                df[f] = np.log(df[f])
                
    return df
