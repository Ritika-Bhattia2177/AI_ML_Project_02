# Credit-risk model evaluation

Held-out test data (6,000 rows), stratified 80/20 split; tuning and winner selection used only five-fold stratified CV on training data. Confusion matrices use rows=true [non-default, default], columns=predicted [non-default, default].

| Model | Precision | Recall | F1 | ROC-AUC | Confusion matrix | CV F1 |
|---|---:|---:|---:|---:|---|---:|
| Logistic Regression | 0.4257 | 0.6194 | 0.5046 | 0.7360 | `[[3564, 1109], [505, 822]]` | 0.5235 |
| Decision Tree | 0.4416 | 0.6330 | 0.5203 | 0.7607 | `[[3611, 1062], [487, 840]]` | 0.5302 |
| Gradient Boosting | 0.6825 | 0.3466 | 0.4598 | 0.7751 | `[[4459, 214], [867, 460]]` | 0.4686 |

Selected by training CV F1: **Decision Tree** (test F1 0.5203, ROC-AUC 0.7607). Accuracy is reported but not the selection criterion.
