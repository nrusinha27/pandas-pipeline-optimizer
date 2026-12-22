import pandas as pd

sales = pd.read_csv("data/sales.csv", usecols=["name", "sales", "region"])
regions = pd.read_csv("data/regions.csv", usecols=["region"])
merged = sales.merge(regions, on="region")
print(merged[["name", "sales"]])
