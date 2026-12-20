import numpy as np
from scipy import optimize, special, stats


class NormalFit:
    def __init__(self, mean, variance):
        self.mean = mean
        self.variance = variance

    @property
    def distribution(self):
        return stats.norm(loc=self.mean, scale=np.sqrt(self.variance))


class GammaFit:
    def __init__(self, shape, rate):
        self.shape = shape
        self.rate = rate

    @property
    def distribution(self):
        return stats.gamma(a=self.shape, scale=1 / self.rate)


class BinomialFit:
    def __init__(self, trials, probability):
        self.trials = trials
        self.probability = probability

    @property
    def distribution(self):
        return stats.binom(n=self.trials, p=self.probability)


def fit_normal(sample: np.ndarray) -> NormalFit:
    # The MLE of sigma2 divides by n, not n - 1.
    return NormalFit(float(np.mean(sample)), float(np.var(sample, ddof=0)))


def gamma_shape_statistic(sample: np.ndarray) -> float:
    return float(np.log(np.mean(sample)) - np.mean(np.log(sample)))


def solve_gamma_shape(statistic: float) -> float:
    # log(k) - digamma(k) decreases from +inf to 0, so the root is unique.
    def score(log_k: float) -> float:
        k = np.exp(log_k)
        return np.log(k) - special.digamma(k) - statistic

    log_k = optimize.brentq(score, np.log(1e-8), np.log(1e12), xtol=1e-12)
    return float(np.exp(log_k))


def fit_gamma(sample: np.ndarray) -> GammaFit:
    shape = solve_gamma_shape(gamma_shape_statistic(sample))
    return GammaFit(shape, shape / float(np.mean(sample)))


def fit_binomial(counts: np.ndarray, trials: int) -> BinomialFit:
    return BinomialFit(trials, float(np.sum(counts) / (trials * len(counts))))
