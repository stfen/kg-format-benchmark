"""A logistic model of strict Hits@1 on the main grid: `hit ~ condition * model + (1 | question) + (1 | seed)`.

The mixed-effects model is fitted by variational Bayes (`statsmodels`' `BinomialBayesMixedGLM`, the only mixed
logistic model it has). If that does not converge, a GEE with questions as clusters is fitted instead; every row of
the result names the method used. The seed is a random effect, never a factor of interest: it only changes the
distractors and the triple order, which are controlled, not studied (D4, D16).
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from kg_format_benchmark.analysis.frame import ordered
from kg_format_benchmark.models.variants import FILL_TO_40, Ablation

MIXED = "mixed-effects logistic, variational Bayes (std_error is the posterior SD)"
GEE_METHOD = "GEE logistic, exchangeable correlation within questions, robust SE (seed not modelled)"
COLUMNS = ["benchmark", "method", "formula", "term", "estimate", "std_error", "z", "p_value"]


def main_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of the main grid: `fill_to_40` distractors and no ablation."""
    return frame[(frame["noise"] == FILL_TO_40) & (frame["ablation"] == Ablation.NONE)]


def hit_models(frame: pd.DataFrame, reference: str) -> pd.DataFrame:
    """The fitted coefficients of every benchmark's main grid (benchmarks are fitted apart: their questions differ)."""
    tables = [hit_model(rows, reference).assign(benchmark=benchmark) for benchmark, rows in main_grid(frame).groupby("benchmark")]
    tables = [table for table in tables if not table.empty]
    return pd.concat(tables, ignore_index=True)[COLUMNS] if tables else pd.DataFrame(columns=COLUMNS)


def hit_model(rows: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Coefficients of the logistic model of one benchmark, `reference` as the base condition.

    Empty with fewer than two conditions. Terms with one model or one seed are left out of the formula.
    """
    data = _model_data(rows, reference)
    if data["condition"].nunique() < 2:
        return pd.DataFrame(columns=COLUMNS)
    fixed = "hit ~ condition * model" if data["model"].nunique() > 1 else "hit ~ condition"
    random_effects = {"question": "0 + C(question_id)"}
    if data["seed"].nunique() > 1:
        random_effects["seed"] = "0 + C(seed)"
    formula = fixed + "".join(f" + (1 | {name})" for name in random_effects)
    try:
        table = _mixed(data, fixed, random_effects)
        method = MIXED
    except (ConvergenceWarning, np.linalg.LinAlgError, ValueError):
        method, formula = GEE_METHOD, f"{fixed}, clusters = questions"
        try:
            table = _gee(data, fixed)
        except (np.linalg.LinAlgError, ValueError) as error:
            table = pd.DataFrame({"term": [""]})
            method = f"not fitted: {error}"
    return table.assign(method=method, formula=formula, benchmark="").reindex(columns=COLUMNS)


def _model_data(rows: pd.DataFrame, reference: str) -> pd.DataFrame:
    """The columns the model uses; `condition` is categorical with `reference` (if present) as the first level."""
    conditions = ordered(pd.DataFrame({"condition": rows["condition"].unique()}))["condition"].tolist()
    if reference in conditions:
        conditions = [reference, *(condition for condition in conditions if condition != reference)]
    return pd.DataFrame(
        {
            "hit": rows["hits_at_1"].to_numpy(),
            "condition": pd.Categorical(rows["condition"], categories=conditions),
            "model": pd.Categorical(rows["model"], categories=sorted(rows["model"].unique())),
            "question_id": rows["question_id"].to_numpy(),
            "seed": rows["seed"].to_numpy(),
        }
    )


def _mixed(data: pd.DataFrame, fixed: str, random_effects: dict[str, str]) -> pd.DataFrame:
    """Fit the mixed model; a convergence warning is raised as an error, so the caller can fall back to GEE.

    Besides the fixed effects, the result has one `sd(<effect>)` row per random effect (posterior mean of its SD).
    """
    model = BinomialBayesMixedGLM.from_formula(fixed, random_effects, data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        result = model.fit_vb()
    estimates = np.asarray(result.fe_mean)
    errors = np.asarray(result.fe_sd)
    if not (np.all(np.isfinite(estimates)) and np.all(np.isfinite(errors))):
        raise ValueError("mixed model gave non-finite estimates")
    table = pd.DataFrame(
        {"term": model.fep_names, "estimate": estimates, "std_error": errors, "z": estimates / errors, "p_value": np.nan}
    )
    spreads = pd.DataFrame({"term": [f"sd({name})" for name in model.vcp_names], "estimate": np.exp(np.asarray(result.vcp_mean))})
    return pd.concat([table, spreads], ignore_index=True)


def _gee(data: pd.DataFrame, fixed: str) -> pd.DataFrame:
    """Fit the GEE with questions as clusters and an exchangeable working correlation; `ValueError` if it fails."""
    model = GEE.from_formula(fixed, groups="question_id", data=data, family=Binomial(), cov_struct=Exchangeable())
    result = model.fit()
    if result is None:
        raise ValueError("GEE could not estimate the parameters")
    return pd.DataFrame(
        {
            "term": result.params.index,
            "estimate": result.params.to_numpy(),
            "std_error": result.bse.to_numpy(),
            "z": result.tvalues.to_numpy(),
            "p_value": result.pvalues.to_numpy(),
        }
    )
