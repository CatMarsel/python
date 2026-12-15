from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "transactions.csv", index_col=0)
data.columns = data.columns.str.strip().str.upper()

paid = data[data["STATUS"].str.strip() == "OK"]
print("Три самых крупных проведённых платежа")
print(paid.nlargest(3, "SUM").to_string(index=False))

umbrella = paid[paid["CONTRACTOR"].str.strip() == "Umbrella, Inc"]
print("Общая сумма для Umbrella, Inc —", umbrella["SUM"].sum())
