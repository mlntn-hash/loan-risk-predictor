import pandas as pd

df = pd.read_csv("data/data.csv")
print(df.shape)
print(df["default"].value_counts())
print(df["default"].value_counts(normalize=True))

baseline_accuracy = (df["default"] == 0).mean()
print(f'baseline accuracy (always predict: "no default"): {baseline_accuracy:.3f}')