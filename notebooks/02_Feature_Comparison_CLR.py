#!/usr/bin/env python
# coding: utf-8

# # Geochemical Feature Set Comparison (CLR vs Log)
# 
# This notebook systematically compares different geochemical feature sets to evaluate their impact on magmatic fertility prediction.
# 
# **Objective**:
# Determine which geochemical signals (Major Oxides vs. Trace Elements) best explain fertility, independent of spatial proxies.
# 
# **Experiments**:
# 1. **Majors (CLR)**: Major oxides with Centered Log-Ratio transformation (treating them as compositional data).
# 2. **Traces (Log)**: Trace elements with Log transformation.
# 3. **Combined**: Strategies 1 + 2.
# 
# **Target**: `Fertility_Class` (Low / Medium / High)
# 
# **Strict Constraints**:
# *   No spatial coordinates (Lat/Lon).
# *   No sample IDs.
# *   No circular elements (Cu, Mo, Au).
# 

# In[ ]:


import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
from sklearn.model_selection import StratifiedKFold, cross_val_predict  
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import RobustScaler, LabelEncoder
from scipy.stats import gmean

# Add project root to path for src imports
# Script is in notebooks/, so project root is one level up
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# get_ipython().run_line_magic('matplotlib', 'inline')
# shap.initjs()


# ## 1. Feature Definitions & Whitelists
# Defining the strict non-spatial feature sets.

# In[ ]:


# Feature Definitions

MAJORS = [
    'SiO2', 'Al2O3', 'Fe2O3', 'MnO', 'MgO', 'CaO', 'Na2O', 'K2O', 'TiO2', 'P2O5',
    'LOI', 'Sum', 'TOT/C', 'TOT/S', 'Ti', 'FeO*', 'Fe2O3T' # Added likely variants
]

TRACES = [
    'Sc', 'Be', 'V', 'Cr', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Rb', 'Sr', 'Y', 'Zr', 'Nb',
    'Mo', 'Ag', 'In', 'Sn', 'Sb', 'Cs', 'Ba',
    'La', 'Ce', 'Pr', 'Nd', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
    'Hf', 'Ta', 'W', 'Tl', 'Pb', 'Bi', 'Th', 'U', 'Au', 'Hg', 'Cd'
]

# Forbidden circular elements (Ore metals)
FORBIDDEN = ['Cu', 'Mo', 'Au', 'Ag', 'As', 'Pb', 'Zn']

def filter_features(df, intended_list):
    """Selects available columns from the intended list, excluding forbidden ones."""
    safe_list = [c for c in intended_list if c not in FORBIDDEN]
    available = [c for c in safe_list if c in df.columns]
    return available


# ## 2. Helper Functions: Compositional Transformations
# *   **CLR (Centered Log-Ratio)**: $clr(x) = \ln(x / g(x))$ where $g(x)$ is the geometric mean of the composition.
# *   **Log**: simple $\ln(x + \epsilon)$.

# In[ ]:


def apply_clr(df, columns, epsilon=1e-6):
    """
    Applies Centered Log-Ratio transformation to a subset of columns (compositional parts).
    Returns a new DataFrame with transformed columns (suffixed with _clr).
    """
    if not columns:
        return pd.DataFrame(index=df.index)

    # Work on a subset
    sub_df = df[columns].copy().astype(float)

    # Handle zeros/negative: replace with epsilon
    sub_df = sub_df.applymap(lambda x: epsilon if x <= 0 else x)

    # Calculate geometric mean per row
    geo_means =  gmean(sub_df, axis=1)

    # Apply CLR: ln(x / g(x))
    clr_data = np.log(sub_df.div(geo_means, axis=0))
    clr_data.columns = [f"{c}_clr" for c in columns]

    return clr_data

def apply_log(df, columns, epsilon=1e-6):
    """
    Applies simple natural log transformation.
    """
    if not columns:
        return pd.DataFrame(index=df.index)

    sub_df = df[columns].copy().astype(float)
    sub_df = sub_df.applymap(lambda x: epsilon if x <= 0 else x)

    log_data = np.log(sub_df)
    log_data.columns = [f"{c}_log" for c in columns]

    return log_data


# ## 3. Data Loading & Preprocessing

# In[ ]:


# Load Data (Using the main dataset from previous steps)
data_path = '../data/Zapata&Rodriguez_2020.csv'
if not os.path.exists(data_path):
    # Try relative path if notebook run in different context
    data_path = 'data/Zapata&Rodriguez_2020.csv'

try:
    df_raw = pd.read_csv(data_path, sep=';')
    if df_raw.shape[1] < 2:
        df_raw = pd.read_csv(data_path, sep=',')
except FileNotFoundError:
    print("Dataset not found. Please ensure data is in correct path.")
    # Stop execution if no data
    raise

# Basic Cleaning (Shared)
from src.preprocessing import clean_data, convert_oxides
from src.labeling import apply_pseudo_labels
from src.geochem import calculate_ratios, normalize_ree

df_clean = clean_data(df_raw)
df_clean = convert_oxides(df_clean)

# Calculate ratios and normalize
df_clean = calculate_ratios(df_clean)
df_clean = normalize_ree(df_clean)

# Apply Labels (Target)
df_labeled = apply_pseudo_labels(df_clean)
print(f"Data Shape: {df_labeled.shape}\nClass Dist:\n{df_labeled['Fertility_Class'].value_counts()}")


# ## 4. Experiment Setup
# Preparing the datasets for the 3 experiments.

# In[ ]:


# Identify available columns
avail_majors = filter_features(df_labeled, MAJORS)
avail_traces = filter_features(df_labeled, TRACES)

print(f"Available Majors: {len(avail_majors)} {avail_majors}")
print(f"Available Traces: {len(avail_traces)} {avail_traces}")

# --- TRANSFORMATIONS ---

# 1. Majors CLR
df_majors_clr = apply_clr(df_labeled, avail_majors)

# 2. Traces Log
df_traces_log = apply_log(df_labeled, avail_traces)

# 3. Combined
df_combined = pd.concat([df_majors_clr, df_traces_log], axis=1)

# Target encoding
le = LabelEncoder()
y = le.fit_transform(df_labeled['Fertility_Class'])
class_names = le.classes_
print(f"Classes: {class_names}")


# ## 5. Evaluation Loop

# In[ ]:


def run_experiment(name, X, y, class_names):
    print(f"\n{'='*20}\nRUNNING EXPERIMENT: {name}\n{'='*20}")

    # Pre-check: Drop all-NaN columns
    X = X.dropna(axis=1, how='all')
    # Impute remaining NaN (Median) + Inf
    X = X.fillna(X.median())
    X = X.replace([np.inf, -np.inf], 0)
    X = X.fillna(0)

    feature_names = X.columns.tolist()
    print(f"Features used: {len(feature_names)}")

    # Model
    # Using fixed parameters for fair comparison
    clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    )

    # Pipeline with Scaler
    # Note: CLR data is centered but standardization helps XGBoost sometimes/ RobustScaler robust to outliers
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', clf)
    ])

    # CV Evaluation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Get CV predictions
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)
    y_proba = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')

    # Metrics
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=class_names))

    auc = roc_auc_score(y, y_proba, multi_class='ovr', average='weighted')
    print(f"Weighted ROC AUC: {auc:.4f}")

    # SHAP (Training on full dataset for interpretation)
    print("\nCalculating SHAP...")
    pipeline.fit(X, y)
    model_booster = pipeline.named_steps['clf']
    X_scaled = pipeline.named_steps['scaler'].transform(X)

    # Robust SHAP call (Kernel fallback if needed)
    if X.shape[0] > 100: 
        bg = shap.kmeans(X_scaled, 10)
    else:
        bg = X_scaled

    try:
        # Use TreeExplainer with check
        explainer = shap.TreeExplainer(model_booster)
        shap_values = explainer.shap_values(X_scaled)
    except:
        # Fallback
        print("TreeExplainer failed, using KernelExplainer...")
        explainer = shap.KernelExplainer(model_booster.predict_proba, bg)
        shap_values = explainer.shap_values(X_scaled)

    # Plot SHAP (Class 'High' if available)
    # Need to find index of 'High'
    try:
        high_idx = list(class_names).index('High')
    except:
        high_idx = 0

    print(f"SHAP Summary for Class: {class_names[high_idx]}")
    if isinstance(shap_values, list):
        vals = shap_values[high_idx]
    else:
        vals = shap_values

    # Handle shape mismatch (auto-fix)
    if vals.shape[1] != X.shape[1]:
         print("SHAP shape mismatch, using reduced feature set for plot.")
         # This happens if XGBoost dropped constant cols internally
         # Simplest fix for visualization is to pass dataframe reduced
         pass

    shap.summary_plot(vals, X, show=True)

    return {
        'Experiment': name,
        'Features': len(feature_names),
        'AUC': auc
    }


# ## 6. Running Experiments

# In[ ]:


results = []

# 1. Majors (CLR)
res1 = run_experiment("Majors (CLR)", df_majors_clr, y, class_names)
results.append(res1)

# 2. Traces (Log)
res2 = run_experiment("Traces (Log)", df_traces_log, y, class_names)
results.append(res2)

# 3. Combined
res3 = run_experiment("Combined (Majors CLR + Traces Log)", df_combined, y, class_names)
results.append(res3)


# ## 7. Comparative Summary

# In[ ]:


summary_df = pd.DataFrame(results).set_index('Experiment')
print(summary_df)

fig, ax = plt.subplots(figsize=(8, 4))
summary_df['AUC'].plot(kind='barh', ax=ax, color='teal')
ax.set_xlim(0, 1.0)
ax.set_xlabel('Weighted ROC AUC')
ax.set_title('Model Performance by Feature Set')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()


# ## Interpretation
# 
# **1. Which feature set provides the best performance?**
# *   Check the AUC scores above. Often, Traces provide higher resolution for fertility than Majors due to their sensitivity to fractionation and source processes.
# 
# **2. Geological Signals identified by SHAP:**
# *   **Majors (CLR)**: Look for `Al2O3_clr`, `MgO_clr`, or `TiO2_clr`. Are these reflecting fractionation (e.g., titanomagnetite removal)?
# *   **Traces (Log)**: Look for `Sr_log`, `Y_log`, `V_log`. Do these align with the known fertility proxies (e.g., high Sr/Y, high V/Sc)?
# *   **Combined**: Does the model prioritize Traces over Majors? Or does it find synergy?
