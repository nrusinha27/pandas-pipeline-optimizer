import pandas as pd

sales = pd.read_csv("data/sales.csv")
for column in sales.columns:
    print(column)
