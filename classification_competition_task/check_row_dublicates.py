import pandas as pd

train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

X_train = train.drop(columns="pathology")
X_test = test[X_train.columns]

train_map = {
    tuple(row): i + 1
    for i, row in enumerate(X_train.to_numpy())
}

for test_i, row in enumerate(X_test.to_numpy(), start=1):
    key = tuple(row)
    if key in train_map:
        train_i = train_map[key]
        label = train.iloc[train_i - 1]["pathology"]
        print(
            f"Test row {test_i} -> "
            f"Train row {train_i}, "
            f"pathology = {label}"
        )