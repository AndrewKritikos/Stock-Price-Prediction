import pandas as pd
import numpy as np
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

def calculate_merit(feature_indices, correlation_matrix, target_corr):
    """
    Calculate CFS merit score for a feature subset
    Merit(S) = k * r̄cf / √(k + k(k-1) * r̄ff)
    """
    k = len(feature_indices)
    if k == 0:
        return 0

    # Average feature-class correlation
    avg_feature_class = np.mean([target_corr[f] for f in feature_indices])

    # Average feature-feature correlation
    if k > 1:
        ff_corrs = []
        for i, f1 in enumerate(feature_indices):
            for f2 in feature_indices[i+1:]:
                ff_corrs.append(abs(correlation_matrix.loc[f1, f2]))
        avg_feature_feature = np.mean(ff_corrs) if ff_corrs else 0
    else:
        avg_feature_feature = 0

    # Merit calculation
    numerator = k * avg_feature_class
    denominator = np.sqrt(k + k * (k - 1) * avg_feature_feature)

    return numerator / denominator if denominator != 0 else 0

def cfs_feature_selection(X, y, feature_names,  max_features=10):
    """
    Real CFS using forward selection with merit function
    Gradually builds feature subset to maximize merit score
    """
    # Create DataFrame for correlation analysis
    data = pd.DataFrame(X, columns=feature_names)

    y_values = y.values.ravel() if hasattr(y, 'values') else y
    data['target'] = y_values

    # Calculate correlations
    correlation_matrix = data.corr()

    # Get correlation with target (absolute values)
    target_corr = abs(correlation_matrix['target']).drop('target')

    # Initialize forward search
    selected_features = []
    remaining_features = list(feature_names)

    #merit_history = []

    print("\nForward Selection Progress:")
    print("-" * 40)

    # Build feature set incrementally
    for iteration in range(min(max_features, len(feature_names))):
        best_merit = -1
        best_feature = None
        current_merit = calculate_merit(selected_features, correlation_matrix, target_corr)

        # Try each remaining feature
        for feature in remaining_features:
            # Calculate merit if we add this feature
            temp_subset = selected_features + [feature]
            merit = calculate_merit(temp_subset, correlation_matrix, target_corr)

            if merit > best_merit:
                best_merit = merit
                best_feature = feature

        # Add best feature if it improves merit
        if best_feature:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)
            print(f"Step {iteration + 1}: Added '{best_feature}'")
        
    return selected_features


def reduction(X_train, y_train, X_test, y_test, n_components, feature_cols):
    
    results = {}

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    #---- Γραμμικό Μοντέλο για Συγκριση ------
    modelBase = LinearRegression()
    modelBase.fit(X_train_scaled, y_train)
    mseBase = mean_squared_error(y_test, modelBase.predict(X_test_scaled))
    results['Baseline (All Features)'] = mseBase

    #---- PCA ------

    print('-------PCA-------')
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    model_pca = LinearRegression()
    model_pca.fit(X_train_pca, y_train)

    pred_pca = model_pca.predict(X_test_pca)
    results['PCA'] = mean_squared_error(y_test, pred_pca)

    #---- CFS -----

    print('-------CFS-------')

    feature_cols_list = list(feature_cols)
    cfs_selected_cols = cfs_feature_selection(
        X_train_scaled, y_train, feature_cols_list, max_features=n_components
    )
    cfs_indicies = [feature_cols_list.index(f) for f in cfs_selected_cols]
    X_train_cfs = X_train_scaled[:, cfs_indicies]
    X_test_cfs = X_test_scaled[:, cfs_indicies]

    model_cfs = LinearRegression()
    model_cfs.fit(X_train_cfs, y_train)

    pred_cfs = model_cfs.predict(X_test_cfs)
    results['CFS'] = mean_squared_error(y_test, pred_cfs)

    #---- RFE ----

    print('-------RFE------')
    estimator = LinearRegression()
    rfe = RFE(estimator, n_features_to_select=n_components, step=1)

    rfe.fit(X_train_scaled, y_train)
    X_train_rfe = rfe.transform(X_train_scaled)
    X_test_rfe = rfe.transform(X_test_scaled)

    model_rfe = LinearRegression()
    model_rfe.fit(X_train_rfe, y_train)

    pred_rfe = model_rfe.predict(X_test_rfe)
    results['RFE'] = mean_squared_error(y_test, pred_rfe)

    print(f"\n{'Method':<25} | {'Val MSE':<15} | {'Διαφορά από Baseline'}")
    print("-" * 65)
    
    best_mse = min(results.values())
    
    for name, mse in results.items():
        diff = mse - mseBase
        marker = " <<< BEST" if mse == best_mse else ""
        print(f"{name:<25} | {mse:.4f}          | {diff:+.4f}{marker}")
    
    print("-" * 65)

    print(f"\nΧαρακτηριστικά που επέλεξε το RFE ({n_components} από {len(feature_cols)}):")
    selected = [f for f, s in zip(feature_cols, rfe.support_) if s]
    print(selected)

    config = {
        'type': 'CFS',
        'scaler': scaler,
        'model': model_cfs,
        'indicies': cfs_indicies,
        'feature_names':feature_cols_list
    }
    
    return results, config

def predict_with_cfs(config, df):
    print("\n------- Πρόβλεψη Δεκεμρβρίου Ιανουαρίου -------")

    scaler = config['scaler']
    model = config['model']
    feature_names = config['feature_names']
    method = config['type']

    december = {}

#select features
    for col in feature_names:
        if'_t-' in col:
            parts = col.split('_t-')
            base_name = parts[0]
            lag = int(parts[1])

            if base_name == 'Close':
                base_name = 'Close_Filtered'
            if base_name in df.columns:
                target_row = -lag
                if abs(target_row) <= len(df):
                    december[col] = df.iloc[target_row][base_name]
                else:
                    december[col] = 0
    X_dec = pd.DataFrame([december])
    X_dec = X_dec[feature_names]

    X_dec_scaled = scaler.transform(X_dec)
    indicies = config['indicies']
    X_dec_final = X_dec_scaled[:, indicies]
    pred_dec = model.predict(X_dec_final)[0]

    print(f"Πρόβλεψη για Δεκέμβριο 2025: {pred_dec:.4f}")

    january = december.copy()
    for col in feature_names:
        if'_t-' in col:
            parts = col.split('_t-')
            base_name = parts[0]
            lag = int(parts[1])

            if base_name == 'Close':
                base_name = 'Close_Filtered'
            if lag == 1:
                january[col] = pred_dec
            else:
                new_target_row = -lag+1
                if abs(new_target_row) <= len(df):
                    january[col] = df.iloc[new_target_row][base_name]
                    
    X_jan = pd.DataFrame([january], columns=feature_names)
    X_jan_scaled = scaler.transform(X_jan)
    X_jan_final = X_jan_scaled[:, indicies]
    pred_jan_array = model.predict(X_jan_final)
    pred_jan = float(pred_jan_array[0]) if pred_jan_array.ndim == 1 else float(pred_jan_array[0][0])
    print(f"Πρόβλεψη για Ιανουάριο 2026: {pred_jan:.4f}")
