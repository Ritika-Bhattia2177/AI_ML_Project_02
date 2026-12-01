# Credit-risk dataset inspection and EDA

- Rows: 30,000; columns: 25; missing cells: 0; duplicate rows: 0.
- Default rate: 22.12% (6,636/30,000); class counts: {0: 23364, 1: 6636}.
- The source has six months of repayment status, statement balances, and payments. Engineered features summarize six-month mean bill, mean payment, maximum positive delay, and any positive delay.
- Numeric summary statistics are in `numeric_feature_summary.csv`; demographic category counts and observed default rates are in `categorical_default_rates.csv`. These are descriptive sample associations, not causal findings.
