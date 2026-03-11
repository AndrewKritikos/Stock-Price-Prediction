from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import  StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd

def trainAndEvaluate(X_train, y_train, X_test, y_test):

    scale = StandardScaler()
    X_train_scaled = scale.fit_transform(X_train)
    X_test_scaled = scale.transform(X_test)     
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    intercept = model.intercept_
    coefficients = model.coef_

    print("--------Παράμετροι Μοντέλου--------")
    print(f"Σταθερός όρος{model.intercept_:.4f}")
    for feature_name, weight in zip(X_train.columns, model.coef_):
        print(f"Βάρος για {feature_name}: {weight:.4f}")

    trainPredict = model.predict(X_train_scaled)
    testPredict = model.predict(X_test_scaled)
    mseTrain = mean_squared_error(y_train, trainPredict)
    mseTest = mean_squared_error(y_test,testPredict)

    print(f"Training mse:{mseTrain:.4f}")
    print(f"Testing mse:{mseTest:.4f}")
    return model