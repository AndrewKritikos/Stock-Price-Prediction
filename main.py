import pandas as pd
from importData import getData
from preprocessData import loadAndPreprocess, splitData
from preprocessData import lagging
from linearRegression import trainAndEvaluate
from dimentionalityReduction import reduction, predict_with_cfs
from polynomialRegression import trainPolynomial
API_KEY = "F740R2LFGZ10L4FK"
STOCK_SYMBOL = "LMT"

#getData(API_KEY, STOCK_SYMBOL)

#--------- Data Preprocessing ------------
processed_data = loadAndPreprocess('LMT_daily_prices.csv')
lagged_data = lagging(processed_data, 2)
X_train, y_train, X_test, y_test = splitData(lagged_data)

#--------- Linear Regression ------------
trained_model = trainAndEvaluate(X_train, y_train, X_test, y_test)

#--------- Polynomial Regression ------------

degrees = [1, 2, 3, 4, 5, 6, 7, 8]
alphas = [0.01, 0.1, 1, 10]
modelsToTest = ['Ridge', 'Lasso']

best_mse = float('inf')
best_config = {}
best_preds = []

print("------ Έναρξη Δοκιμών ------")

for m_type in modelsToTest:
    for deg in degrees:
        for a in alphas:
            res = trainPolynomial(X_train, y_train, X_test, y_test
                                  , deg, a, m_type)
            print(f"Model: {m_type:<5} | Deg:{deg} | Alpha:{a:<5} | Val MSE:{res['mse_test']:.2f}")

            if res['mse_test'] < best_mse:
                best_mse = res['mse_test']
                best_config = {
                    'type': m_type, 
                    'degree': deg,
                    'alpha': a,
                    'model': res['model'],
                    'poly': res['poly'],
                    'scaler': res['scaler']
                }
                best_preds = res['predictions']
print("\n" + "-"*50)
print(f"Καλύτερο Μοντέλο: {best_config['type']} (Degree={best_config['degree']}, Alpha={best_config['alpha']})")   
print(f"Validation MSE: {best_mse:.4f}")
print("-"*50)

print("\n Συντελεστές Μοντέλου:")
print(f"Intercept:{best_config['model'].intercept_:.4f}")
print(f"Coefficients: {best_config['model'].coef_}") 


#----------------- Dimentionality Reduction -----------
results = reduction(X_train, y_train, X_test, y_test, n_components=6, feature_cols=X_train.columns )

#---------------- Predictions ------------------

all_feature_cols = [c for c in lagged_data.columns if '_t-' in c]

# Καλούμε τη reduction

results, config = reduction(X_train, y_train, X_test, y_test, 
                                n_components=4, 
                                feature_cols=all_feature_cols)


predict_with_cfs(config, df=lagged_data)
