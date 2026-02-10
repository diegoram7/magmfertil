import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import shap

def train_and_evaluate(df, features, target_col='Fertility_Class'):
    """
    Trains models and returns the trained model, predictions, and feature importance.
    Target should be discrete classes or mapped integers.
    """
    
    X = df[features].copy()
    y = df[target_col]
    
    # 1. Force Numeric
    # Coerce errors to NaN (handles any accidental strings)
    X = X.apply(pd.to_numeric, errors='coerce')
    
    # 2. Drop columns that are ALL NaN (RobustScaler fails on these)
    print(f"Initial features: {X.shape[1]}")
    X = X.dropna(axis=1, how='all')
    print(f"Features after dropping all-NaN columns: {X.shape[1]}")
    
    # 2.1 Update features list to match X columns
    features = X.columns.tolist()
    
    # 3. Simple Imputation (Median)
    X = X.fillna(X.median())
    
    # 4. Handle Infinite
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X = X.fillna(X.max()) # Fill inf with max of that column or 0
    X = X.fillna(0) # Final fallback

    # Map target if string to int for XGBoost
    label_map = {'Low': 0, 'Medium': 1, 'High': 2}
    if y.dtype == 'O':
        y_int = y.map(label_map)
    else:
        y_int = y
        
    # --- Random Forest (Baseline) ---
    rf = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    # --- XGBoost (Advanced) ---
    num_class = len(label_map)
    xgb_clf = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, 
                                  random_state=42, objective='multi:softprob', 
                                  num_class=num_class, eval_metric='mlogloss'))
    ])
    
    # Train XGBoost on Full Data
    print("Training XGBoost Model on full dataset...")
    xgb_clf.fit(X, y_int)
    
    # Get probabilities (Score) for class 2 (High Fertility)
    probs = xgb_clf.predict_proba(X)
    # probs shape: (n_samples, 3) -> [Low, Medium, High] if classes are 0, 1, 2
    
    # Fertility Score = Probability of 'High' class
    high_fertility_score = probs[:, 2] 
    
    # Feature Importance (SHAP)
    print("Calculating SHAP values...")
    try:
        # Use transformed X for SHAP
        X_scaled = xgb_clf.named_steps['scaler'].transform(X)
        
        # Background data for fallback/explainers
        if X_scaled.shape[0] > 100:
             X_background = shap.kmeans(X_scaled, 10)
        else:
             X_background = X_scaled
             
        model_booster = xgb_clf.named_steps['clf']

        try:
            # Attempt 1: Standard TreeExplainer
            explainer = shap.TreeExplainer(model_booster)
            # Use X_scaled for SHAP values
            try:
                # XGBoost multiclass often returns a list of arrays
                shap_values = explainer.shap_values(X_scaled)
            except Exception as e_inner:
                print(f"Internal TreeExplainer call failed: {e_inner}")
                # Fallback to direct calculation
                explanation = explainer(X_scaled)
                shap_values = explanation.values
                if len(shap_values.shape) == 3:
                     # Convert to list of arrays if it's (samples, features, classes)
                     shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]
                     
        except Exception as e1:
            print(f"TreeExplainer failed ({e1}). Using KernelExplainer fallback...")
            # Fallback for complex models or version mismatches
            # multiclass predict_proba is safer for KernelExplainer
            explainer = shap.KernelExplainer(model_booster.predict_proba, X_background)
            shap_values = explainer.shap_values(X_scaled)
            
    except Exception as e:
        print(f"SHAP calculation failed: {e}")
        import traceback
        traceback.print_exc()
        shap_values = None
    
    return xgb_clf, high_fertility_score, shap_values, X.columns

def evaluate_cross_validation(df, features, target_col='Fertility_Class', n_splits=5):
    """
    Performs Stratified K-Fold Cross Validation and reports metrics.
    Returns the average ROC AUC and Classification Report.
    """
    from sklearn.metrics import classification_report, roc_auc_score
    
    X = df[features].copy()
    y = df[target_col]
    
    # Preprocessing (same as train)
    X = X.apply(pd.to_numeric, errors='coerce') # Force numeric
    X = X.dropna(axis=1, how='all') # Drop all-NaN cols
    features = X.columns.tolist() # Update feature list
    
    X = X.fillna(X.median())
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X = X.fillna(0)
    
    label_map = {'Low': 0, 'Medium': 1, 'High': 2}
    if y.dtype == 'O':
        y_int = y.map(label_map)
    else:
        y_int = y
        
    num_class = len(label_map)
    num_class = len(label_map)
    clf_pipeline = Pipeline([
        ('scaler', RobustScaler()),
        ('clf', xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, 
                                  random_state=42, objective='multi:softprob',
                                  num_class=num_class))
    ])
    
    # Check class distribution
    class_counts = y_int.value_counts()
    min_class_count = class_counts.min()
    
    # Adjust n_splits if necessary
    if min_class_count < n_splits:
        n_splits = max(2, min_class_count)  # Use at least 2 folds, at most min_class_count
        print(f"WARNING: Adjusted n_splits to {n_splits} due to class imbalance (min class has {min_class_count} samples)")
    
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    y_true_list = []
    y_pred_list = []
    y_probs_list = []
    
    print(f"Starting {n_splits}-Fold Cross-Validation...")
    
    for fold_num, (train_idx, val_idx) in enumerate(cv.split(X, y_int), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y_int.iloc[train_idx], y_int.iloc[val_idx]
        
        clf_pipeline.fit(X_train, y_train)
        preds = clf_pipeline.predict(X_val)
        probs = clf_pipeline.predict_proba(X_val)
        
        # Ensure probs has columns for ALL classes (0, 1, ..., num_class-1)
        if probs.shape[1] < num_class:
            model_classes = clf_pipeline.named_steps['clf'].classes_
            new_probs = np.zeros((probs.shape[0], num_class))
            for i, cls in enumerate(model_classes):
                new_probs[:, cls] = probs[:, i]
            probs = new_probs
        
        # Ensure preds is class indices (not probabilities)
        # Some versions of XGBoost return probabilities if multi:softprob is set
        if len(preds.shape) > 1 and preds.shape[1] > 1:
            preds = np.argmax(preds, axis=1)
            
        y_true_list.append(np.array(y_val).ravel())
        y_pred_list.append(np.array(preds).ravel())
        y_probs_list.append(probs)
        
    print("\n--- Cross-Validation Results ---")
    
    # Final arrays using robust concatenation
    y_true_all = np.concatenate(y_true_list)
    y_pred_all = np.concatenate(y_pred_list)
    y_probs_array = np.vstack(y_probs_list)
    
    print(f"Validated Shapes: y_true={y_true_all.shape}, y_pred={y_pred_all.shape}, y_probs={y_probs_array.shape}")
    
    unique_labels = np.unique(np.concatenate([y_true_all, y_pred_all]))
    target_names_filtered = [['Low', 'Medium', 'High'][int(i)] for i in unique_labels]
    
    print(classification_report(y_true_all, y_pred_all, 
                                labels=unique_labels,
                                target_names=target_names_filtered,
                                zero_division=0))
    
    try:
        auc = roc_auc_score(y_true_all, y_probs_array, multi_class='ovr', average='weighted', labels=unique_labels)
        print(f"Weighted ROC AUC: {auc:.4f}")
    except Exception as e:
        print(f"Could not calculate ROC AUC: {e}")
        
    return classification_report(y_true_all, y_pred_all, labels=unique_labels, output_dict=True, zero_division=0)
