import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
from folium.plugins import HeatMap
import pyrolite.plot

def plot_spider(df, group_col='Fertility_Class', elements=None):
    """
    Generates spider diagrams (REE) per fertility class.
    """
    if elements is None:
        # Standard REE order
        elements = ['La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu']
    
    # Ensure we use normalized columns
    # We assume columns like 'La_N' exist or we use raw if already normalized?
    # Creating a temp df with just the elements of interest for plotting
    
    # Check if normalized columns exist
    cols_to_plot = []
    for el in elements:
        if f'{el}_N' in df.columns:
            cols_to_plot.append(f'{el}_N')
        elif el in df.columns:
            cols_to_plot.append(el) # Fallback to raw (should be warned)
    
    if not cols_to_plot:
        print("No elements to plot.")
        return

    # Aggregate by class
    grouped = df.groupby(group_col)[cols_to_plot].median()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot each group
    colors = {'High': 'red', 'Medium': 'orange', 'Low': 'blue'}
    
    for cls in grouped.index:
        y_vals = grouped.loc[cls].values
        x_vals = range(len(cols_to_plot))
        label_map = [c.replace('_N', '') for c in cols_to_plot]
        
        ax.plot(x_vals, y_vals, label=cls, marker='o', color=colors.get(cls, 'gray'))
        
    ax.set_xticks(range(len(cols_to_plot)))
    ax.set_xticklabels([c.replace('_N', '') for c in cols_to_plot])
    ax.set_yscale('log')
    ax.set_ylabel('Sample / Chondrite')
    ax.set_title(f'Median REE Patterns by {group_col}')
    ax.legend()
    ax.grid(True, which="both", ls="-", alpha=0.2)
    
    return fig

def create_map(df, lat_col='Lat', lon_col='Lon', score_col='Fertility_Score_Prob', class_col='Fertility_Class'):
    """
    Creates a Folium map with sample points colored by fertility.
    """
    # Center map
    # Filter out samples with missing coordinates for center calculation
    valid_coords = df.dropna(subset=[lat_col, lon_col])
    
    if not valid_coords.empty:
        center_lat = valid_coords[lat_col].mean()
        center_lon = valid_coords[lon_col].mean()
    else:
        # Fallback to a default location (e.g. 0,0)
        center_lat, center_lon = 0.0, 0.0
        
    m = folium.Map(location=[center_lat, center_lon], zoom_start=6, tiles='OpenStreetMap')
    
    # Color mapping
    colors = {'High': 'red', 'Medium': 'orange', 'Low': 'blue'}
    
    # Add points
    for idx, row in df.iterrows():
        # Check for NaN coords
        if pd.isna(row[lat_col]) or pd.isna(row[lon_col]):
            continue
            
        color = colors.get(row[class_col], 'gray')
        
        # Popup content
        popup_text = f"Class: {row[class_col]}<br>Score: {row.get(score_col, 'N/A'):.2f}"
        
        folium.CircleMarker(
            location=[row[lat_col], row[lon_col]],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=popup_text
        ).add_to(m)
        
    # Legend could be added as HTML element but keeping it simple for now
    
    return m

def plot_shap_summary(shap_values, X, show=True):
    """
    Plots SHAP summary.
    """
    import shap
    
    if shap_values is None:
        print("Warning: shap_values is None. Cannot plot summary.")
        return plt.gcf()

    # Check if shap_values is a list (multiclass) or array (binary)
    # For multiclass, shap_values is a list of arrays (one per class).
    
    if isinstance(shap_values, list):
        print("Multiclass SHAP values detected. Plotting for Class 2 (High Fertility) if available, else Class 0.")
        # Assuming index 2 is High, but check length
        target_index = 2 if len(shap_values) > 2 else 0
        current_shap = shap_values[target_index]
    else:
        current_shap = shap_values

    # Check for shape mismatch and try to fix it if X is a DataFrame
    if hasattr(current_shap, 'shape') and isinstance(X, pd.DataFrame):
        if current_shap.shape[1] != X.shape[1]:
            print(f"Shape mismatch: SHAP ({current_shap.shape[1]}) vs X ({X.shape[1]}).")
            print("Attempting to align by dropping all-NaN columns from X...")
            X_refined = X.dropna(axis=1, how='all')
            if X_refined.shape[1] == current_shap.shape[1]:
                print("Alignment successful.")
                X = X_refined
            else:
                print(f"Alignment failed. (X refined shape: {X_refined.shape[1]})")

    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[target_index], X, show=show)
    else:
        # Final check if it has shape (NoneType error protection)
        if hasattr(shap_values, 'shape'):
            shap.summary_plot(shap_values, X, show=show)
        
    return plt.gcf()
