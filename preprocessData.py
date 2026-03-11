import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d

def loadAndPreprocess(filename):
    df = pd.read_csv(filename)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)

    
    #df = scaleVolume(df) used for scaling Volume
    
    #Gaussian Filtering
    df['Close_Filtered'] = gaussian_filter1d(df['Close'], sigma = 5)
    monthly_df = df.resample('ME').mean()
    return monthly_df

def lagging(df, lags):
    df_lagged = df.copy()
    for i in range(1, lags + 1):
        df_lagged[f'Close_t-{i}'] = df_lagged['Close_Filtered'].shift(i)
        df_lagged[f'Volume_t-{i}'] = df_lagged['Volume'].shift(i)
        df_lagged[f'High_t-{i}'] = df_lagged['High'].shift(i)
        df_lagged[f'Open_t-{i}'] = df_lagged['Open'].shift(i)
    df_lagged.dropna(inplace = True)
    return df_lagged

def splitData(df):
    split_date = '2025-01-01'
    target_col = 'Close_Filtered'
    feature_cols = [col for col in df.columns if '_t-' in col]

    X = df[feature_cols]
    y = df[target_col]

    X_train = X[X.index < split_date]
    y_train = y[y.index < split_date]
    X_test = X[X.index >= split_date]
    y_test = y[y.index >= split_date]

    return X_train, y_train, X_test, y_test

def scaleVolume(df):
    if 'Volume' in df.columns:
        df['Volume'] = df['Volume'] / 1000
    return df