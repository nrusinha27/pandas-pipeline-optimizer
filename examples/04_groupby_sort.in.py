import pandas as pd

sales = pd.read_csv("data/sales.csv")
summary = sales.groupby("region", as_index=False).agg(total=("sales", "sum"))
summary = summary.sort_values("total", ascending=False)
print(summary)
