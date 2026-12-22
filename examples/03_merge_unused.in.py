import pandas as pd

sales = pd.read_csv("data/sales.csv")
regions = pd.read_csv("data/regions.csv")
merged = sales.merge(regions, on="region")
print(merged[["name", "sales"]])
