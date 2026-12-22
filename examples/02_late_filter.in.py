import pandas as pd

sales = pd.read_csv("data/sales.csv")
selected = sales[["name", "sales", "region"]]
filtered = selected[selected["sales"] > 100]
print(filtered)
