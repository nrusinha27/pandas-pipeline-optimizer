import pandas as pd

sales = pd.read_csv("data/sales.csv", usecols=["name", "sales"])
result = sales[["name", "sales"]]
print(result)
