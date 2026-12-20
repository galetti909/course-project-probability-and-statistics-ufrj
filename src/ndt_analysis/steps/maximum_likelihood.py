import pandas as pd

from ..core.config import SELECTED_CLIENTS, VARIABLE_BY_KEY, VARIABLES
from ..core.data import observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import escape, num, write_csv, write_latex
from ..stats.mle import GammaFit, NormalFit
from ..stats.modeling import MODEL_NAMES, fit_by_maximum_likelihood, modeled_sample


def fit_summary(fit) -> dict[str, float]:
    if isinstance(fit, NormalFit):
        return {"mean": fit.mean, "variance": fit.variance}
    if isinstance(fit, GammaFit):
        return {"shape": fit.shape, "rate": fit.rate, "implied_mean": fit.shape / fit.rate}
    return {"probability": fit.probability, "trials": fit.trials}


def _estimates_cell(row) -> str:
    if row["model"] == "Normal":
        return rf"$\hat\mu = {num(row['mean'])}$, $\hat\sigma^2 = {num(row['variance'])}$"
    if row["model"] == "Gamma":
        return rf"$\hat k = {num(row['shape'])}$, $\hat\beta = {num(row['rate'])}$"
    return rf"$\hat p = {num(row['probability'])}$ ($n_t = {int(row['trials'])}$)"


def _write_table(table: pd.DataFrame) -> None:
    write_csv("mle_estimates", table)
    rows = [
        [
            row["client"],
            escape(VARIABLE_BY_KEY[row["variable"]].short_axis_label),
            row["model"],
            str(row["n"]),
            _estimates_cell(row),
        ]
        for _, row in table.iterrows()
    ]
    write_latex(
        "mle_estimates",
        ["Cliente", "Variável", "Modelo", "$n$", r"$\hat\theta_{\mathrm{MLE}}$"],
        rows,
        "lllrl",
        group_first_column=True,
    )


def run(measurements: pd.DataFrame) -> dict:
    rows, results = [], {}
    for variable in VARIABLES:
        samples, models = {}, {}
        for client in SELECTED_CLIENTS:
            sample = modeled_sample(variable, observations(measurements, variable, client=client))
            fit = fit_by_maximum_likelihood(variable, sample)
            samples[client], models[client] = sample, fit.distribution
            results.setdefault(client, {})[variable.key] = fit_summary(fit)
            rows.append(
                {
                    "client": client,
                    "variable": variable.key,
                    "model": MODEL_NAMES[variable.model],
                    "n": len(sample),
                    **fit_summary(fit),
                }
            )

        figure = plotting.fit_diagnostics(variable, samples, models, MODEL_NAMES[variable.model])
        save_figure(figure, f"mle_{variable.key}")

    table = pd.DataFrame(rows).drop(columns="implied_mean").sort_values("client", kind="stable")
    _write_table(table)
    return results
