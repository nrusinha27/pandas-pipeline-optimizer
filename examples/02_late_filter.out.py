import pandas as pd

sales = pd.read_csv("data/sales.csv", usecols=["name", "sales", "region"])
filtered = sales[sales["sales"] > 100][["name", "sales", "region"]]
print(filtered)
