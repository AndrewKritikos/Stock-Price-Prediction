from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error

def trainPolynomial(X_train, y_train, X_test, y_test, degree, alpha, modelType):
    
    scaler = StandardScaler()
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    X_train_scaled = scaler.fit_transform(X_train_poly)
    X_test_scaled = scaler.transform(X_test_poly)

    if modelType == 'L1':
        model = Lasso(alpha=alpha, max_iter=100000)
        title = f'Polynomial Regression με L1 κανονικοποίηση, alpha={alpha}'
    else:
        model = Ridge(alpha=alpha)
        title = f'Polynomial Regression με L2 κανονικοποίηση, alpha={alpha}'
    
    model.fit(X_train_scaled, y_train)

    test_preds = model.predict(X_test_scaled)
    train_preds = model.predict(X_train_scaled)

    mse_test = mean_squared_error(y_test,test_preds)
    mse_train = mean_squared_error(y_train, train_preds)

    return{
        'model': model,
        'poly': poly, 
        'scaler': scaler,
        'mse_test': mse_test,
        'mse_train': mse_train,
        'predictions': test_preds
    }

