# CART Classification Tree from Scratch

Final project for DATA2060. We implement the CART decision-tree classifier with NumPy only, test every method, and show that it reproduces scikit-learn's `DecisionTreeClassifier` exactly: the same tree, the same thresholds and the same predictions.

The whole project is one notebook, [`src/cart_classifier.ipynb`](src/cart_classifier.ipynb). It has four parts:

1. **Overview.** The representation, loss and optimizer of CART, with equations and pseudo-code.
2. **Model.** The `CARTClassifier` class, written with Python and NumPy only.
3. **Check model.** 61 unit tests, then a node-by-node comparison with scikit-learn on public datasets.
4. **References.**

## Results

| Check | Result |
|---|---|
| Unit tests | 61 of 61 pass |
| Breast cancer, iris and wine data, 600 hyperparameter and seed settings each | 1,800 of 1,800 trees identical to scikit-learn's |
| Predicted probabilities for every row and class over those 1,800 settings | 1,273,200 compared, 0 differ; largest difference exactly 0 |
| Thresholds, node class proportions, training and test accuracy over those settings | largest difference exactly 0 |
| Random number generator, compared with the one compiled into scikit-learn | same output on 2,005 of 2,005 states |
| Iris, 1,000 seeds, where two first splits are exactly tied | same first split and same tree as scikit-learn for every seed |
| 600 random problems with planted ties | no unexplained difference |

"Identical" means the same nodes, the same split feature and bit-identical threshold in every node, the same class proportions, and exactly equal predicted labels and probabilities on training and test rows.

scikit-learn breaks ties between equally good splits by visiting the features in a pseudo-random order, so its trees depend on `random_state`. `CARTClassifier` reproduces scikit-learn's random number generator and that order, which is why the same seed gives the same tree. The only non-zero difference in the comparison above is in the last bit of some entropy node impurities (at most 2.2e-16 on Apple Silicon), which changes no split or prediction.

### One known limit

When two candidate splits are mirror images of each other and exactly tied, the tree that scikit-learn returns depends on how its compiled code rounds one expression. The Apple Silicon builds we tested (conda-forge and PyPI) use a fused multiply-add there, and the x86-64 build we tested (conda-forge) does not. On Apple Silicon, some trees on tie-heavy data such as the digits dataset therefore differ from ours at a node where both splits are equally good. The part of the notebook titled "Where exactness ends" demonstrates this and shows that rounding the same way removes every difference.

## Using the class

The class is defined in the Model cell of the notebook.

```python
model = CARTClassifier(criterion="gini", max_depth=3, random_state=0)
model.train(X_train, y_train)

model.predict(X_test)          # predicted labels
model.predict_proba(X_test)    # class proportions of the leaf each row reaches
model.accuracy(X_test, y_test)
model.loss(X_test, y_test)     # Brier score for "gini", cross-entropy for "entropy"
```

Hyperparameters: `criterion` (`"gini"` or `"entropy"`), `max_depth`, `min_samples_split`, `min_samples_leaf`, `min_impurity_decrease` and `random_state`. They have the same meaning as in scikit-learn. Cost-complexity pruning (`ccp_alpha`) is not implemented.

## Running the notebook

```bash
conda env create -f environment.yml
conda activate data2060-cart
jupyter lab src/cart_classifier.ipynb
```

To run everything from the command line (about 20 seconds), and to rebuild the PDF report (needs a LaTeX installation):

```bash
jupyter nbconvert --to notebook --execute --inplace src/cart_classifier.ipynb
jupyter nbconvert --to pdf --output-dir . --output report src/cart_classifier.ipynb
```

### Software versions

The code was developed and run with the following versions, which `environment.yml` pins.

| Package | Version |
|---|---|
| Python | 3.14 |
| NumPy | 2.5.2 |
| scikit-learn | 1.9.0 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| pytest | 9.1.1 |
| JupyterLab | 4.6.4 |

Exact agreement was checked against scikit-learn 1.9.0. Other versions may break ties differently. The "Where exactness ends" part uses `math.fma`, which needs Python 3.13 or later; the rest of the notebook does not.

## Repository layout

```
├── data/                        four public datasets as CSV, with their sources
├── figures/                     figures written by the notebook
├── src/
│   └── cart_classifier.ipynb    the report: overview, model, checks, references
├── cart_regression_tree.ipynb   earlier regression-tree draft
├── environment.yml
├── LICENSE
├── presentation.pdf             slides of the final presentation
├── README.md
└── report.pdf                   PDF export of the notebook
```

## Data

The four datasets come from the UCI Machine Learning Repository and are distributed under the CC BY 4.0 licence. [`data/README.md`](data/README.md) lists the sources and explains how the CSV files were produced.

## Authors

| Name | Contact |
|---|---|
| Weijia Wang | [@weijiawang2003](https://github.com/weijiawang2003) |
| Daniel Ding | [@danielding110](https://github.com/danielding110) |
| Tanush Garg | [@gargtan123](https://github.com/gargtan123) |
| Thomas Lin | [@thomaslin312](https://github.com/thomaslin312) |

## License

The code is released under the [MIT License](LICENSE).
