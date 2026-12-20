import numpy as np
from scipy import stats

from .mle import gamma_shape_statistic, solve_gamma_shape


class LikelihoodRatioTest:
    def __init__(self, statistic, alpha, nuisance, n_a, n_b, mean_a, mean_b):
        self.statistic = statistic
        self.alpha = alpha
        self.nuisance = nuisance
        self.n_a = n_a
        self.n_b = n_b
        self.mean_a = mean_a
        self.mean_b = mean_b
        self.pooled_mean = (n_a * mean_a + n_b * mean_b) / (n_a + n_b)

    # The statistic is chi-square(1) under H0.
    @property
    def critical_value(self) -> float:
        return float(stats.chi2.ppf(1 - self.alpha, df=1))

    @property
    def p_value(self) -> float:
        return float(stats.chi2.sf(self.statistic, df=1))

    @property
    def rejects_null(self) -> bool:
        return self.statistic > self.critical_value


# The nuisance parameter (Gamma shape k or Normal variance sigma2) is shared by
# the two groups and estimated under H1, with each group keeping its own rate
# or mean, so a difference between the groups does not inflate it.


def common_gamma_shape(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    # Profiling each rate out leaves log(k) - digamma(k) = sum_g n_g s_g / n,
    # where s_g is the single-sample statistic of group g.
    n_a, n_b = len(sample_a), len(sample_b)
    statistic = (n_a * gamma_shape_statistic(sample_a) + n_b * gamma_shape_statistic(sample_b)) / (n_a + n_b)
    return solve_gamma_shape(statistic)


def common_normal_variance(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    squared_deviations = np.concatenate([(sample - np.mean(sample)) ** 2 for sample in (sample_a, sample_b)])
    return float(np.mean(squared_deviations))


def gamma_rate_test(
    sample_a: np.ndarray, sample_b: np.ndarray, shape: float, alpha: float
) -> LikelihoodRatioTest:
    # -2 log(Lambda) = 2k [n_A log(Y / Y_A) + n_B log(Y / Y_B)]
    n_a, n_b = len(sample_a), len(sample_b)
    mean_a, mean_b = float(np.mean(sample_a)), float(np.mean(sample_b))
    pooled_mean = (n_a * mean_a + n_b * mean_b) / (n_a + n_b)
    statistic = 2 * shape * (n_a * np.log(pooled_mean / mean_a) + n_b * np.log(pooled_mean / mean_b))
    return LikelihoodRatioTest(float(statistic), alpha, shape, n_a, n_b, mean_a, mean_b)


def normal_mean_test(
    sample_a: np.ndarray, sample_b: np.ndarray, variance: float, alpha: float
) -> LikelihoodRatioTest:
    # -2 log(Lambda) = (1 / sigma2) * n_A n_B / (n_A + n_B) * (Y_A - Y_B)^2
    n_a, n_b = len(sample_a), len(sample_b)
    mean_a, mean_b = float(np.mean(sample_a)), float(np.mean(sample_b))
    statistic = (n_a * n_b / (n_a + n_b)) * (mean_a - mean_b) ** 2 / variance
    return LikelihoodRatioTest(float(statistic), alpha, variance, n_a, n_b, mean_a, mean_b)
