# Model Interpretation Report

## SHAP Analysis

This report provides insights into the credit risk model's predictions using SHAP (SHapley Additive exPlanations) values.


### Feature Importance

The following table shows the most important features according to SHAP values:


| Rank | Feature | Importance |
|------|---------|------------|
| 1 | person_age | 0.2159 |
| 2 | person_income | 0.2159 |
| 3 | person_home_ownership | 0.0000 |
| 4 | person_emp_length | 0.0000 |
| 5 | loan_intent | 0.0000 |
| 6 | loan_grade | 0.0000 |
| 7 | loan_amnt | 0.0000 |
| 8 | loan_int_rate | 0.0000 |
| 9 | loan_percent_income | 0.0000 |
| 10 | cb_person_default_on_file | 0.0000 |
| 11 | cb_person_cred_hist_length | 0.0000 |

### Key Insights
- The most important feature is **person_age** with importance 0.2159
- Features contributing to higher risk (positive SHAP values) increase the probability of default
- Features with negative SHAP values decrease the default probability

### Visualizations
- `feature_importance.png`: Bar chart of feature importance
- `shap_summary.png`: SHAP summary plot showing feature impact on predictions
- `prediction_explanation_*.png`: Individual prediction explanations

### Data for UI
- `explanations.json`: JSON file with detailed explanations for sample predictions

Generated: 2026-02-04 21:42:35