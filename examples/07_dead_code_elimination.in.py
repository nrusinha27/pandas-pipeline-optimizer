import pandas as pd

unused = pd.read_csv("data/sales.csv")
selected = unused[["name"]]
print()
