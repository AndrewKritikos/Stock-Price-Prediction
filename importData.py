import requests
import pandas as pd
import json
import csv

def getData(API_key, companyName):
    url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={companyName}&outputsize=full&apikey={API_key}'
    r = requests.get(url)
    data = r.json()

    time_series = data.get("Time Series (Daily)", {})   

    csv_data = [("Date", "Open", "High", "Low", "Close","Volume")] 

    for date, daily_data in time_series.items():
        open_price = daily_data.get("1. open", None)
        high_price = daily_data.get("2. high", None)
        low_price = daily_data.get("3. low", None)
        close_price = daily_data.get("4. close", None)
        volume = daily_data.get("5. volume", None)
        
        #if close_price and open_price and high_price and low_price and volume:
        csv_data.append((date, open_price, high_price, low_price, close_price, volume))

    csv_file = f'{companyName}_daily_prices.csv'
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(csv_data)

    print(f"Data saved to {csv_file}")