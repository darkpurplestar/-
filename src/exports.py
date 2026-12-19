"""Tabular outputs for uploads only. No stored A/B metrics enter the exports."""

import pandas as pd

from .models import FEATURES
from .statistics import strength
from .validation import best_model


def prediction_table(scores, details, method):
    """One row per test day. Both dates and model predictions stay in fold order."""
    selected = best_model(scores)
    if not selected:
        return pd.DataFrame()
    folds = details[selected]
    result = pd.DataFrame({
        "date": folds.date if "date" in folds else "Day " + folds.day.astype(str),
        "actual": folds.actual,
    })
    for m in FEATURES:
        result["predicted_Model_" + m] = details[m].predicted if m in details else None
    result["selected_model_prediction"] = folds.predicted
    result["validation"] = method
    result["selected_model"] = "Model " + selected
    result["flatulence_input"] = folds.flatulence_input
    for name in ("prediction_error", "absolute_error", "squared_error"):
        result[name] = folds[name]
    return result


def summary_table(report, validations):
    rows = []
    if report:
        for key, entry in report["descriptive"].items():
            variable = {"fodmap": "fodmap_total", "bowel_movements": "bowel_movement"}.get(key, key)
            rows.append(dict(section="descriptive", term=variable, **entry))
        for pair, entry in report["spearman"].items():
            rows.append(dict(section="spearman", term=pair, strength=strength(entry["rho"]), **entry))
        poisson = report["poisson"]
        if poisson:
            rows.append(dict(section="fit", model="Poisson",
                             **{k: v for k, v in poisson.items() if k not in ("coefficients", "covariance")}))
            for term, entry in poisson["coefficients"].items():
                rows.append(dict(section="coefficient", model="Poisson", term=term, **entry))
        for key, fit in report["fit"].items():
            model = "Model " + key
            rows.append(dict(section="fit", model=model,
                             **{k: v for k, v in fit.items() if k not in ("coefficients", "covariance")}))
            for term, entry in fit["coefficients"].items():
                rows.append(dict(section="coefficient", model=model, term=term, **entry))
        for key, values in report["vif"].items():
            for term, value in values.items():
                rows.append(dict(section="vif", model="Model " + key, term=term, vif=value))
        for name, reason in report["errors"].items():
            rows.append(dict(section="fit_error", model=name, reason=reason))
    for method, (scores, details, errors) in validations.items():
        selected = best_model(scores)
        for key, stats in scores.items():
            rows.append(dict(section="validation", validation=method, model="Model " + key,
                             selected_model="Model " + selected, n=len(details[key]), **stats))
        for key, reason in errors.items():
            rows.append(dict(section="validation_error", validation=method, model=key, reason=reason))
    return pd.DataFrame(rows).rename(columns={"adj_r2": "adjusted_r2", "p": "p_value"})
