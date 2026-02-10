import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from src import preprocessing, geochem, labeling, features, models, visualization

def main():
    print("Starting Magmatic Fertility Analysis Pipeline...")
    
    # 1. Load Data
    data_path = os.path.join('data', 'Zapata&Rodriguez_2020.csv')
        
    print(f"Loading data from {data_path}...")
    # Dataset uses semicolon separator
    df = pd.read_csv(data_path, sep=';')
    
    # 2. Preprocessing
    print("Step 2: Preprocessing...")
    df = preprocessing.clean_data(df)
    
    # New: Unit Validation (Check sums)
    df = preprocessing.validate_units(df)
    
    # New: Anhydrous Normalization (optional but recommended for comparison)
    df = preprocessing.normalize_anhydrous(df)
    
    df = preprocessing.convert_oxides(df)
    
    # 3. Geochemical Calculations
    print("Step 3: Geochemical Ratios & Normalization...")
    # Ratios first or after normalization? Ratios often use raw. 
    # normalize_ree adds _N columns.
    df = geochem.calculate_ratios(df)
    df = geochem.normalize_ree(df)
    
    # 4. Labeling (Pseudo-Labels)
    print("Step 4: Pseudo-Labeling...")
    df = labeling.apply_pseudo_labels(df)
    print("Class Distribution:")
    print(df['Fertility_Class'].value_counts())
    
    # 5. Feature Selection
    print("Step 5: Feature Engineering...")
    selected_features = features.select_features(df)
    print(f"Selected {len(selected_features)} features.")
    
    # Transform (log)
    df_transformed = features.transform_features(df, selected_features)
    
    # 6. Model Training & Evaluation
    print("Step 6: Model Training...")
    
    # Cross Validation
    models.evaluate_cross_validation(df_transformed, selected_features)
    
    # Final Model
    xgb_model, fertility_scores, shap_values, final_cols = models.train_and_evaluate(df_transformed, selected_features)
    
    # Assign scores back to original df (careful with indices if dropna happened? 
    # The pipeline should preserve index alignment or we re-index)
    # We used df_transformed which is a copy.
    df['Fertility_Score_Prob'] = fertility_scores
    
    # 7. Visualization
    print("Step 7: Visualization...")
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Results CSV
    df.to_csv(os.path.join(output_dir, 'magmfertil_results.csv'), index=False)
    print(f"Results saved to {output_dir}/magmfertil_results.csv")
    
    # Spider Plot
    # Filter only High/Medium/Low
    fig_spider = visualization.plot_spider(df)
    if fig_spider:
        fig_spider.savefig(os.path.join(output_dir, 'spider_diagram.png'))
        print("Spider diagram saved.")
    
    # SHAP Summary
    if shap_values is not None:
        fig_shap = visualization.plot_shap_summary(shap_values, df_transformed[selected_features], show=False)
        fig_shap.savefig(os.path.join(output_dir, 'shap_summary.png'))
        print("SHAP summary saved.")
        
    # Map
    if 'Lat' in df.columns and 'Lon' in df.columns:
        m = visualization.create_map(df)
        m.save(os.path.join(output_dir, 'fertility_map.html'))
        print("Map saved to fertility_map.html")
    else:
        print("Lat/Lon columns missing, map skipped.")
        
    print("Pipeline Completed Successfully.")

if __name__ == "__main__":
    main()
