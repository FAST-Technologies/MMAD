import pandas as pd
from typing import Dict, Tuple, Any

import sklearn
import catboost

print("scikit-learn:", sklearn.__version__)
print("CatBoost:", catboost.__version__)

train: pd.DataFrame = pd.read_csv("data/train_data.csv")
test: pd.DataFrame = pd.read_csv("data/test_data.csv")

X_train: pd.DataFrame = train.drop(columns="pathology")
X_test: pd.DataFrame = test[X_train.columns]

train_map: Dict[Tuple[Any, ...], int] = {
    tuple(row): i + 1
    for i, row in enumerate(X_train.to_numpy())
}

for test_i, row in enumerate(X_test.to_numpy(), start=1):
    key: Tuple[Any, ...] = tuple(row)
    if key in train_map:
        train_i: int = train_map[key]
        label: float = train.iloc[train_i - 1]["pathology"]
        print(
            f"Test row {test_i} -> "
            f"Train row {train_i}, "
            f"pathology = {label}"
        )