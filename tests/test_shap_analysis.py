import numpy as np
import pandas as pd
import xgboost as xgb
from src.explainability import shap_analysis


def test_real_xgboost_shap_explanation():
    X = pd.DataFrame(np.random.default_rng(7).normal(size=(24, 4)), columns=['a','b','c','d'])
    y = (X['a'] + X['b'] > 0).astype(int)
    model = xgb.XGBClassifier(n_estimators=10, random_state=42, eval_metric='logloss').fit(X, y)
    explanation = shap_analysis.compute_shap_values(model, X, {})
    assert explanation.values.shape == X.shape
    importance = shap_analysis.global_feature_importance(explanation)
    assert list(importance.columns) == ['feature', 'mean_abs_shap']
    details = shap_analysis.explain_instance(explanation, 0, list(X.columns), X, 3)
    assert len(details['top_features']) == 3
