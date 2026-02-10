import nbformat as nbf
import os

notebook_path = 'c:/Users/diego/Projects/Magmfertil/notebooks/02_Feature_Comparison_CLR.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

# 1. Update Imports
for cell in nb.cells:
    if cell.cell_type == 'code':
        if 'import pandas as pd' in cell.source:
            lines = cell.source.split('\n')
            new_lines = []
            imblearn_added = False
            for line in lines:
                if 'from sklearn.preprocessing import RobustScaler' in line:
                    if 'LabelEncoder' not in line:
                        new_lines.append('from sklearn.preprocessing import RobustScaler, LabelEncoder')
                    else:
                        new_lines.append(line)
                    new_lines.append('from sklearn.impute import SimpleImputer')
                    if not imblearn_added:
                        new_lines.append('from imblearn.over_sampling import SMOTE')
                        new_lines.append('from imblearn.pipeline import Pipeline as ImbPipeline')
                        imblearn_added = True
                else:
                    new_lines.append(line)
            cell.source = '\n'.join(new_lines)
            break

# 2. Update Feature Definitions
for cell in nb.cells:
    if cell.cell_type == 'code' and '# Feature Definitions' in cell.source:
        if 'RATIOS = [' not in cell.source:
            insertion = "RATIOS = ['Sr_Y', 'La_Yb', 'Eu_Eu_star', 'V_Sc', 'La_Yb_N']"
            if 'FORBIDDEN =' in cell.source:
                cell.source = cell.source.replace('FORBIDDEN =', insertion + '\nFORBIDDEN =')
        break

# 3. Update Data Loading (Merge classes)
for cell in nb.cells:
    if cell.cell_type == 'code' and '# Apply Labels (Target)' in cell.source:
        if 'Prospective' not in cell.source:
            merge_code = '\n# Refine Classes: Merge Medium and High into "Prospective"\ndf_labeled["Fertility_Class"] = df_labeled["Fertility_Class"].replace({"Medium": "Prospective", "High": "Prospective"})\n'
            cell.source = cell.source.replace('df_labeled = apply_pseudo_labels(df_clean)', 'df_labeled = apply_pseudo_labels(df_clean)' + merge_code)
        break

# 4. Update Experiment Setup
for cell in nb.cells:
    if cell.cell_type == 'code' and 'df_combined = pd.concat' in cell.source:
        if 'df_ratios' not in cell.source:
             cell.source = cell.source.replace(
                 'df_combined = pd.concat([df_majors_clr, df_traces_log], axis=1)',
                 'df_ratios = df_labeled[filter_features(df_labeled, RATIOS)]\ndf_combined = pd.concat([df_majors_clr, df_traces_log, df_ratios], axis=1)'
             )
        break

# 5. Update run_experiment function with better SHAP handling
for cell in nb.cells:
    if cell.cell_type == 'code' and 'def run_experiment' in cell.source:
        import re
        
        new_func_source = """def run_experiment(name, df, y, class_names):
    print(f"--- Running Experiment: {name} ---")
    X = df.values
    feature_names = df.columns.tolist()
    
    unique, counts = np.unique(y, return_counts=True)
    class_counts = dict(zip(unique, counts))
    print(f"Class counts: {class_counts}")
    
    spw = 1.0
    if len(unique) == 2:
        try:
            prospective_idx = list(class_names).index('Prospective')
            low_idx = list(class_names).index('Low')
            spw = counts[low_idx] / counts[prospective_idx]
            print(f"Calculated scale_pos_weight: {spw:.2f}")
        except:
            pass

    k_smote = min(3, max(1, min(counts) - 1))
    
    pipeline = ImbPipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler()),
        ('sampler', SMOTE(random_state=42, k_neighbors=k_smote)),
        ('clf', xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            eval_metric='logloss' if len(unique) == 2 else 'mlogloss',
            scale_pos_weight=spw,
            random_state=42,
            use_label_encoder=False
        ))
    ])

    cv = StratifiedKFold(n_splits=min(5, min(counts)), shuffle=True, random_state=42)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)
    y_proba = cross_val_predict(pipeline, X, y, cv=cv, method='predict_proba')

    print("Classification Report:")
    print(classification_report(y, y_pred, target_names=class_names))
    
    if len(unique) == 2:
        auc = roc_auc_score(y, y_proba[:, 1])
    else:
        auc = roc_auc_score(y, y_proba, multi_class='ovr', average='weighted')
    print(f"Weighted ROC AUC: {auc:.4f}")
    
    print("Calculating SHAP (simplified for small dataset)...")
    pipeline.fit(X, y)
    model_booster = pipeline.named_steps['clf']
    
    X_imputed = pipeline.named_steps['imputer'].transform(X)
    X_scaled = pipeline.named_steps['scaler'].transform(X_imputed)
    
    target_class = 'Prospective' if 'Prospective' in class_names else 'High'
    try:
        high_idx = list(class_names).index(target_class)
    except:
        high_idx = 0
    
    try:
        explainer = shap.Explainer(model_booster, X_scaled)
        shap_values = explainer(X_scaled)
        
        if hasattr(shap_values, 'values'):
            if len(shap_values.values.shape) == 3:
                vals = shap_values.values[:, :, high_idx]
            else:
                vals = shap_values.values
        else:
            vals = shap_values
            
        plt.figure(figsize=(10, 6))
        shap.summary_plot(vals, X_scaled, feature_names=feature_names, show=False)
        plt.title(f"SHAP - {name} ({class_names[high_idx]})")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"SHAP visualization skipped due to: {str(e)[:100]}")
        print("Note: SHAP can be unstable with very small datasets and SMOTE")
    
    return {
        'Experiment': name,
        'Features': len(feature_names),
        'AUC': auc
    }
"""
        cell.source = re.sub(r'def run_experiment\(.*?\):.*?return \{.*?\}', new_func_source, cell.source, flags=re.DOTALL)
        break

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook refined successfully (v7 - robust SHAP handling).")
