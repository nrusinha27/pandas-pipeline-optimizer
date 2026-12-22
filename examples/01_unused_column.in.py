import pandas as pd

sales = pd.read_csv("data/sales.csv")
result = sales[["name", "sales"]]
print(result)
