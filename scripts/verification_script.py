import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add project root to path
# Assuming script is run from project root or scripts folder
# We need to add src parent
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Try imports
try:
    from src import preprocessing, geochem, labeling, features
except ImportError:
    # If run from root via module?
    pass

def verify_pipeline():
    print("Running Verification Script...")
    
    # 1. Load Data
    # Path relative to project root
    data_path = os.path.join(project_root, 'data', 'Zapata&Rodriguez_2020.csv')
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    # Try reading with correct separator
    try:
        df = pd.read_csv(data_path, sep=';')
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    print(f"Loaded {len(df)} samples.")
    
    # 2. Preprocessing & Validation
    df = preprocessing.clean_data(df)
    df = preprocessing.validate_units(df)
    df = preprocessing.normalize_anhydrous(df)
    df = preprocessing.convert_oxides(df)
    
    # 3. Geochemistry
    df = geochem.calculate_ratios(df)
    df = geochem.normalize_ree(df)
    
    # 4. Labeling
    df = labeling.apply_pseudo_labels(df)
    
    print("Fertility Class Distribution:")
    if 'Fertility_Class' in df.columns:
        print(df['Fertility_Class'].value_counts())
    else:
        print("Fertility_Class column missing!")
    
    # 5. Verification Plots
    output_dir = os.path.join(project_root, 'results', 'verification')
    os.makedirs(output_dir, exist_ok=True)
    
    # A. Spider Diagram by Class
    # REE Elements
    # Use normalized columns ending with _N
    ree_el = ['La_N', 'Ce_N', 'Pr_N', 'Nd_N', 'Sm_N', 'Eu_N', 'Gd_N', 'Tb_N', 'Dy_N', 'Ho_N', 'Er_N', 'Tm_N', 'Yb_N', 'Lu_N']
    present_ree = [c for c in ree_el if c in df.columns]
    
    if present_ree:
        # Prepare data for plotting
        # Melt REE columns
        melted = df.melt(id_vars='Fertility_Class', value_vars=present_ree, var_name='Element', value_name='Concentration')
        
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=melted, x='Element', y='Concentration', hue='Fertility_Class', errorbar=('ci', 95))
        plt.yscale('log')
        plt.title('REE Patterns (Chondrite Normalized) by Fertility Class')
        plt.ylabel('Sample / Chondrite')
        plt.xlabel('Element')
        plt.xticks(rotation=45)
        plt.legend(title='Fertility Class')
        plt.grid(True, which="both", ls="-", alpha=0.5)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'verify_spider_ree.png'))
        print("Saved verify_spider_ree.png")
    else:
        print("No REE elements found for spider plot.")
    
    # B. Bivariate: Sr/Y vs Y
    if 'Sr_Y' in df.columns and 'Y' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='Y', y='Sr_Y', hue='Fertility_Class', style='Fertility_Class', alpha=0.7)
        plt.yscale('log')
        plt.xscale('log') 
        plt.title('Sr/Y vs Y (Adakite Discriminant)')
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.savefig(os.path.join(output_dir, 'verify_adakite.png'))
        print("Saved verify_adakite.png")

    # C. Bivariate: V vs Sc
    if 'V' in df.columns and 'Sc' in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=df, x='Sc', y='V', hue='Fertility_Class', alpha=0.7)
        plt.title('V vs Sc (Oxidation Proxy)')
        plt.grid(True, alpha=0.5)
        plt.savefig(os.path.join(output_dir, 'verify_v_sc.png'))
        print("Saved verify_v_sc.png")
        
    # D. QC: Zr vs Hf
    if 'Zr' in df.columns and 'Hf' in df.columns:
        plt.figure(figsize=(6, 6))
        sns.scatterplot(data=df, x='Hf', y='Zr', color='black', s=10, alpha=0.5)
        plt.title('Zr vs Hf (QC check ~30-40)')
        # Add reference line
        x_max = df['Hf'].max()
        if not np.isnan(x_max):
             plt.plot([0, x_max], [0, 36*x_max], 'r--', label='Zr/Hf=36')
        plt.legend()
        plt.grid(True, alpha=0.5)
        plt.savefig(os.path.join(output_dir, 'verify_qc_zrhf.png'))
        print("Saved verify_qc_zrhf.png")

    print(f"Verification results saved to {output_dir}")

if __name__ == "__main__":
    verify_pipeline()
