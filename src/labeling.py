import pandas as pd
import numpy as np

def apply_pseudo_labels(df):
    """
    Applies the 3-Axis Pseudo-Labeling System to generate Fertility Classes.
    
    Axis 1: Pressure / Crustal Thickness (Proxy: High Sr/Y, High La/Yb)
    Axis 2: Oxidation (Proxy: Mod-High V/Sc, Intermed FeO/MgO)
    Axis 3: Fertile Subduction Signature (Proxy: High Ba/Nb, Sr/Nb)
    
    Returns:
    - df with boolean columns for axes
    - 'Fertility_Class' (High, Medium, Low)
    """
    
    # Copy to avoid setting on view
    df = df.copy()
    
    # Default Thresholds (Percentiles)
    # These can be tuned based on expert review.
    thresholds = {
        'Axis1': {'Sr_Y': 0.67, 'La_Yb': 0.67},
        'Axis2': {'V_Sc': 0.50, 'FeO_MgO_min': 0.25, 'FeO_MgO_max': 0.75},
        'Axis3': {'Ba_Nb': 0.67, 'Sr_Nb': 0.67, 'Th_Nb_min': 0.20, 'Th_Nb_max': 0.80}
    }
    
    # --- AXIS 1: Pressure ---
    # High Sr/Y and High La/Yb
    p_SrY = df['Sr_Y'].quantile(thresholds['Axis1']['Sr_Y'])
    p_LaYb = df['La_Yb'].quantile(thresholds['Axis1']['La_Yb'])
    
    df['Axis1_Pressure'] = (df['Sr_Y'] >= p_SrY) & (df['La_Yb'] >= p_LaYb)
    
    # --- AXIS 2: Oxidation ---
    # V/Sc : Magnetite fractionation (High fO2) removes V, lowering V/Sc in the melt.
    # Therefore, fertile (oxidized) evolved magmas should have LOWER V/Sc.
    # We invert the logic to select the lower 50% (or tunable).
    
    p_VSc = df['V_Sc'].quantile(thresholds['Axis2']['V_Sc'])
    p_FeMg_min = df['FeO_MgO'].quantile(thresholds['Axis2']['FeO_MgO_min'])
    p_FeMg_max = df['FeO_MgO'].quantile(thresholds['Axis2']['FeO_MgO_max'])
    
    # MODIFIED: V/Sc <= p_VSc (Low V/Sc indicates V depletion via magnetite)
    df['Axis2_Oxidation'] = (df['V_Sc'] <= p_VSc) & \
                            (df['FeO_MgO'] >= p_FeMg_min) & (df['FeO_MgO'] <= p_FeMg_max)

    # --- AXIS 3: Source / Subduction ---
    # High Ba/Nb, Sr/Nb, Mod Th/Nb
    
    p_BaNb = df['Ba_Nb'].quantile(thresholds['Axis3']['Ba_Nb'])
    p_SrNb = df['Sr_Nb'].quantile(thresholds['Axis3']['Sr_Nb'])
    
    p_ThNb_min = df['Th_Nb'].quantile(thresholds['Axis3']['Th_Nb_min'])
    p_ThNb_max = df['Th_Nb'].quantile(thresholds['Axis3']['Th_Nb_max'])
    
    df['Axis3_Source'] = (df['Ba_Nb'] >= p_BaNb) & \
                         (df['Sr_Nb'] >= p_SrNb) & \
                         (df['Th_Nb'] >= p_ThNb_min) & (df['Th_Nb'] <= p_ThNb_max)
    
    # --- SCORE & CLASSIFICATION ---
    # Sum the axes
    df['Axes_Sum'] = df['Axis1_Pressure'].astype(int) + \
                     df['Axis2_Oxidation'].astype(int) + \
                     df['Axis3_Source'].astype(int)
    
    # Class Assignment
    # High: >= 2 axes
    # Medium: 1 axis
    # Low: 0 axes
    
    conditions = [
        (df['Axes_Sum'] >= 2),
        (df['Axes_Sum'] == 1),
        (df['Axes_Sum'] == 0)
    ]
    choices = ['High', 'Medium', 'Low']
    
    df['Fertility_Class'] = np.select(conditions, choices, default='Low')
    
    # Map to numeric target for regression/probability calibration if needed
    # But we will use Class for classification tasks.
    df['Fertility_Target'] = df['Axes_Sum'] # 0, 1, 2, 3
    
    return df
