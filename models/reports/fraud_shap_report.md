# Fraud Model SHAP Report

SHAP summary and single-sample explanation generated.
- Summary plot: `models/plots/fraud/shap_summary.png`
- Single sample plot: `models/plots/fraud/shap_single_sample.png`
- Top contributing features for sample #0:
- `is_late_night`: SHAP=-0.2092
- `time_of_day`: SHAP=-0.0915
- `amount`: SHAP=-0.0839
- `distance_from_home_km`: SHAP=-0.0683
- `is_foreign_transaction`: SHAP=-0.0382