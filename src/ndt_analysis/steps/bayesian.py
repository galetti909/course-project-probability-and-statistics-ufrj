import numpy as np
import pandas as pd

from ..core.config import (
    PACKETS_PER_TEST,
    PRIOR_PSEUDO_OBSERVATIONS,
    PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS,
    SELECTED_CLIENTS,
    VARIABLE_BY_KEY,
    VARIABLES,
    Model,
    Variable,
)
from ..core.data import chronological_split, observations
from ..output import plotting
from ..output.figures import save_figure
from ..output.latex import escape, num, write_csv, write_latex
from ..stats.bayes import (
    GammaRatePosterior,
    GammaRatePrior,
    LossProbabilityPosterior,
    NormalMeanPosterior,
    NormalMeanPrior,
)
from ..stats.mle import GammaFit, NormalFit
from ..stats.modeling import fit_by_maximum_likelihood, modeled_sample, pseudo_observation_prior

# For each selected client and variable, the chronologically first 70% of the
# tests form the training set. The parameter the likelihood treats as known
# (sigma2 or k) and the MLE used for comparison are both estimated on that
# training set only, so the test set never influences the prediction.


class BayesianAnalysis:
    def __init__(self, variable: Variable, values: np.ndarray, pseudo_observations: float):
        train_values, test_values = chronological_split(values)
        self.variable = variable
        self.train = modeled_sample(variable, train_values)
        self.test = modeled_sample(variable, test_values)
        self.train_fit = fit_by_maximum_likelihood(variable, self.train)
        self.prior = pseudo_observation_prior(variable, self.train_fit, pseudo_observations)
        self.posterior = self.prior.update(self.train)

    @property
    def predictive(self):
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive(PACKETS_PER_TEST)
        return self.posterior.predictive

    @property
    def predictive_mean(self) -> float:
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive_mean(PACKETS_PER_TEST)
        return self.posterior.predictive_mean

    @property
    def predictive_variance(self) -> float:
        if isinstance(self.posterior, LossProbabilityPosterior):
            return self.posterior.predictive_variance(PACKETS_PER_TEST)
        return self.posterior.predictive_variance

    # MLE of the parameter that the prior is placed on (mu, beta or p).
    @property
    def mle_parameter(self) -> float:
        if isinstance(self.train_fit, NormalFit):
            return self.train_fit.mean
        if isinstance(self.train_fit, GammaFit):
            return self.train_fit.rate
        return self.train_fit.probability

    @property
    def difference_from_mle_percent(self) -> float:
        return 100 * (self.posterior.mean - self.mle_parameter) / self.mle_parameter

    @property
    def train_mean_in_unit(self) -> float:
        if self.variable.model is Model.BINOMIAL:
            return 100 * float(np.mean(self.train)) / PACKETS_PER_TEST
        return float(np.mean(self.train))

    # mu_n for RTT, k / E[beta | y] for throughput and 100 E[p | D] for loss:
    # the quantity that the pseudo-observation prior pulls towards its guess.
    @property
    def posterior_mean_in_unit(self) -> float:
        posterior = self.posterior
        if isinstance(posterior, NormalMeanPosterior):
            return posterior.mean
        if isinstance(posterior, GammaRatePosterior):
            return posterior.likelihood_shape / posterior.mean
        return 100 * posterior.mean


def _known_parameter(fit) -> tuple[str, float]:
    if isinstance(fit, NormalFit):
        return "sigma2", fit.variance
    if isinstance(fit, GammaFit):
        return "k", fit.shape
    return "n_t", fit.trials


def _distribution(distribution) -> tuple[str, float, float]:
    if isinstance(distribution, (NormalMeanPrior, NormalMeanPosterior)):
        return "Normal", distribution.mean, distribution.variance
    if isinstance(distribution, (GammaRatePrior, GammaRatePosterior)):
        return "Gamma", distribution.a, distribution.b
    return "Beta", distribution.a, distribution.b


KNOWN_PARAMETER_SYMBOLS = {"sigma2": r"\sigma^2", "k": "k", "n_t": "n_t"}
PARAMETER_SYMBOLS = {Model.NORMAL: r"$\mu$", Model.GAMMA: r"$\beta$", Model.BINOMIAL: "$p$"}


def _known_parameter_cell(row) -> str:
    value = str(int(row.known_value)) if row.known_parameter == "n_t" else num(row.known_value)
    return f"${KNOWN_PARAMETER_SYMBOLS[row.known_parameter]} = {value}$"


def _distribution_cell(family: str, first: float, second: float) -> str:
    name = r"\mathcal{N}" if family == "Normal" else rf"\mathrm{{{family}}}"
    return rf"${name}({num(first)},\ {num(second)})$"


def _predictive_variable_cell(variable: Variable) -> str:
    if variable.model is Model.BINOMIAL:
        return "Perda (pacotes/1000)"
    return escape(variable.short_axis_label)


def _build_tables(analyses, sensitivity) -> dict[str, pd.DataFrame]:
    posteriors, predictive, versus_mle, sensitivity_rows = [], [], [], []
    for (client, variable), analysis in analyses.items():
        known_parameter, known_value = _known_parameter(analysis.train_fit)
        prior_family, prior_1, prior_2 = _distribution(analysis.prior)
        _, posterior_1, posterior_2 = _distribution(analysis.posterior)
        posteriors.append(
            {
                "client": client,
                "variable": variable.key,
                "n_train": len(analysis.train),
                "known_parameter": known_parameter,
                "known_value": known_value,
                "distribution": prior_family,
                "prior_param_1": prior_1,
                "prior_param_2": prior_2,
                "posterior_param_1": posterior_1,
                "posterior_param_2": posterior_2,
            }
        )
        predictive.append(
            {
                "client": client,
                "variable": variable.key,
                "predicted_mean": analysis.predictive_mean,
                "test_mean": float(np.mean(analysis.test)),
                "predicted_variance": analysis.predictive_variance,
                "test_variance": float(np.var(analysis.test, ddof=1)),
            }
        )
        versus_mle.append(
            {
                "client": client,
                "variable": variable.key,
                "mle": analysis.mle_parameter,
                "posterior_mean": analysis.posterior.mean,
                "difference_percent": analysis.difference_from_mle_percent,
            }
        )
        sensitivity_row = {
            "client": client,
            "variable": variable.key,
            "prior_guess": variable.prior_guess,
            "train_mean": analysis.train_mean_in_unit,
        }
        for n0, value in zip(PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS, sensitivity[client, variable]):
            sensitivity_row[f"n0={n0:g}"] = value
        sensitivity_rows.append(sensitivity_row)
    return {
        "bayes_posteriors": pd.DataFrame(posteriors),
        "bayes_predictive": pd.DataFrame(predictive),
        "bayes_vs_mle": pd.DataFrame(versus_mle),
        "bayes_sensitivity": pd.DataFrame(sensitivity_rows),
    }


def _write_tables(tables: dict[str, pd.DataFrame]) -> None:
    for name, table in tables.items():
        write_csv(name, table)

    def variable(row) -> Variable:
        return VARIABLE_BY_KEY[row.variable]

    posteriors = tables["bayes_posteriors"]
    write_latex(
        "bayes_posteriors",
        ["Cliente", "Variável", r"$n_{\mathrm{treino}}$", "Parâmetro fixo", "Prior", "Posterior"],
        [
            [
                row.client,
                escape(variable(row).short_label),
                str(row.n_train),
                _known_parameter_cell(row),
                _distribution_cell(row.distribution, row.prior_param_1, row.prior_param_2),
                _distribution_cell(row.distribution, row.posterior_param_1, row.posterior_param_2),
            ]
            for row in posteriors.itertuples()
        ],
        "llrlll",
        group_first_column=True,
    )

    predictive = tables["bayes_predictive"]
    write_latex(
        "bayes_predictive",
        [
            "Cliente",
            "Variável",
            "Média prevista",
            "Média do teste",
            "Variância prevista",
            "Variância do teste",
        ],
        [
            [
                row.client,
                _predictive_variable_cell(variable(row)),
                num(row.predicted_mean),
                num(row.test_mean),
                num(row.predicted_variance),
                num(row.test_variance),
            ]
            for row in predictive.itertuples()
        ],
        "llrrrr",
        group_first_column=True,
    )

    versus_mle = tables["bayes_vs_mle"]
    write_latex(
        "bayes_vs_mle",
        [
            "Cliente",
            "Variável",
            r"$\theta$",
            r"$\hat\theta_{\mathrm{MLE}}$",
            r"$\mathbb{E}[\theta \mid \mathrm{treino}]$",
            r"Diferença (\%)",
        ],
        [
            [
                row.client,
                escape(variable(row).short_label),
                PARAMETER_SYMBOLS[variable(row).model],
                num(row.mle, 6),
                num(row.posterior_mean, 6),
                num(row.difference_percent, 2),
            ]
            for row in versus_mle.itertuples()
        ],
        "llcrrr",
        group_first_column=True,
    )

    sensitivity = tables["bayes_sensitivity"]
    n0_columns = [f"n0={n0:g}" for n0 in PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS]
    write_latex(
        "bayes_sensitivity",
        ["Cliente", "Variável", "Palpite $m_0$", "Média treino"]
        + [rf"$n_0 = {n0:g}$" for n0 in PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS],
        [
            [
                row["client"],
                escape(VARIABLE_BY_KEY[row["variable"]].short_axis_label),
                num(row["prior_guess"]),
                num(row["train_mean"]),
            ]
            + [num(row[column]) for column in n0_columns]
            for _, row in sensitivity.iterrows()
        ],
        "llrr" + "r" * len(n0_columns),
        group_first_column=True,
    )


def run(measurements: pd.DataFrame) -> dict:
    analyses: dict[tuple[str, Variable], BayesianAnalysis] = {}
    sensitivity: dict[tuple[str, Variable], list[float]] = {}
    for client in SELECTED_CLIENTS:
        for variable in VARIABLES:
            values = observations(measurements, variable, client=client)
            analyses[client, variable] = BayesianAnalysis(variable, values, PRIOR_PSEUDO_OBSERVATIONS)
            sensitivity[client, variable] = [
                BayesianAnalysis(variable, values, n0).posterior_mean_in_unit
                for n0 in PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS
            ]

    # One block of rows per client, variables in the order of VARIABLES.
    analyses = dict(sorted(analyses.items(), key=lambda item: (item[0][0], VARIABLES.index(item[0][1]))))
    _write_tables(_build_tables(analyses, sensitivity))

    figure = plotting.predictive_grid(
        VARIABLES,
        SELECTED_CLIENTS,
        {key: analysis.test for key, analysis in analyses.items()},
        {key: analysis.predictive for key, analysis in analyses.items()},
    )
    save_figure(figure, "bayes_predictive")

    return {
        f"{client}/{variable.key}": {
            "n_train": len(analysis.train),
            "n_test": len(analysis.test),
            "prior": vars(analysis.prior),
            "posterior": vars(analysis.posterior),
            "predictive_mean": analysis.predictive_mean,
            "predictive_variance": analysis.predictive_variance,
            "test_mean": float(np.mean(analysis.test)),
            "test_variance": float(np.var(analysis.test, ddof=1)),
            "train_mean": float(np.mean(analysis.train)),
            "train_mean_in_unit": analysis.train_mean_in_unit,
            "mle_parameter": analysis.mle_parameter,
            "posterior_parameter_mean": analysis.posterior.mean,
            "sensitivity": dict(
                zip(map(str, PRIOR_SENSITIVITY_PSEUDO_OBSERVATIONS), sensitivity[client, variable])
            ),
        }
        for (client, variable), analysis in analyses.items()
    }
