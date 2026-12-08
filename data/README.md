# Data

Four public classification datasets from the UCI Machine Learning Repository. Each file has one row per sample, one column per feature and a last column, `target`, with the class label.

| File | Rows | Features | Classes | Source |
|---|---|---|---|---|
| `breast_cancer.csv` | 569 | 30 | `benign`, `malignant` | Wolberg, W., Mangasarian, O., Street, N. and Street, W. (1993) *Breast Cancer Wisconsin (Diagnostic)*. https://doi.org/10.24432/C5DW2B |
| `iris.csv` | 150 | 4 | `setosa`, `versicolor`, `virginica` | Fisher, R.A. (1936) *Iris*. https://doi.org/10.24432/C56C76 |
| `wine.csv` | 178 | 13 | `class_0`, `class_1`, `class_2` | Aeberhard, S. and Forina, M. (1992) *Wine*. https://doi.org/10.24432/C5PC7J |
| `digits.csv` | 1,797 | 64 | `0` to `9` | Alpaydin, E. and Kaynak, C. (1998) *Optical Recognition of Handwritten Digits*. https://doi.org/10.24432/C50P49 |

All four are distributed by UCI under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).

## How the files were made

The files were exported from the copies bundled with scikit-learn 1.9.0 (`sklearn.datasets.load_breast_cancer`, `load_iris`, `load_wine` and `load_digits`), so no download is needed to run the notebook. Feature names were converted to lower case with underscores, and the numeric class codes were replaced by the class names, except for the digits. Feature values are unchanged: reading a file back gives exactly the array that scikit-learn returns.

`digits.csv` is the test part of the UCI dataset, with each 8x8 image flattened into the columns `pixel_0_0` to `pixel_7_7`. scikit-learn's copy of the iris data corrects two entries of the UCI file to match Fisher's paper.

```python
import re
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine

loaders = {"breast_cancer": load_breast_cancer, "iris": load_iris,
           "wine": load_wine, "digits": load_digits}
for name, loader in loaders.items():
    bunch = loader()
    columns = [re.sub(r"[^0-9a-z]+", "_", c.lower()).strip("_") for c in bunch.feature_names]
    frame = pd.DataFrame(bunch.data, columns=columns)
    if name == "digits":
        frame = frame.astype(int)
        frame["target"] = bunch.target
    else:
        frame["target"] = np.asarray(bunch.target_names)[bunch.target]
    frame.to_csv(f"{name}.csv", index=False)
```
