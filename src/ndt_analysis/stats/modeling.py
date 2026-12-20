import numpy as np

from ..core.config import PACKETS_PER_TEST, Model, Variable
from ..core.data import loss_percent_to_counts
from .bayes import GammaRatePrior, LossProbabilityPrior, NormalMeanPrior
from .mle import BinomialFit, GammaFit, NormalFit, fit_binomial, fit_gamma, fit_normal

Fit = NormalFit | GammaFit | BinomialFit
Prior = NormalMeanPrior | GammaRatePrior | LossProbabilityPrior

MODEL_NAMES = {Model.NORMAL: "Normal", Model.GAMMA: "Gamma", Model.BINOMIAL: "Binomial"}


def modeled_sample(variable: Variable, values: np.ndarray) -> np.ndarray:
    # Loss is modeled as lost-packet counts, not as the measured percentage.
    if variable.model is Model.BINOMIAL:
        return loss_percent_to_counts(values, PACKETS_PER_TEST)
    return values


def fit_by_maximum_likelihood(variable: Variable, sample: np.ndarray) -> Fit:
    if variable.model is Model.NORMAL:
        return fit_normal(sample)
    if variable.model is Model.GAMMA:
        return fit_gamma(sample)
    return fit_binomial(sample, PACKETS_PER_TEST)


def pseudo_observation_prior(variable: Variable, fit: Fit, pseudo_observations: float) -> Prior:
    # Prior equivalent to n0 tests averaging the variable's prior guess. `fit`
    # supplies the parameter the likelihood treats as known (sigma2 or k).
    n0, guess = pseudo_observations, variable.prior_guess
    if isinstance(fit, NormalFit):
        return NormalMeanPrior(guess, fit.variance / n0, fit.variance)
    if isinstance(fit, GammaFit):
        return GammaRatePrior(n0 * fit.shape, n0 * guess, fit.shape)
    lost_packets = n0 * PACKETS_PER_TEST * guess / 100
    return LossProbabilityPrior(lost_packets, n0 * PACKETS_PER_TEST - lost_packets, PACKETS_PER_TEST)
