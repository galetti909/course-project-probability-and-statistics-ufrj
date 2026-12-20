import numpy as np
from scipy import stats

# Normal likelihood with known variance, Normal prior on the mean (RTT).


class NormalMeanPosterior:
    def __init__(self, mean, variance, noise_variance):
        self.mean = mean
        self.variance = variance
        self.noise_variance = noise_variance

    @property
    def predictive_mean(self) -> float:
        return self.mean

    @property
    def predictive_variance(self) -> float:
        return self.noise_variance + self.variance

    @property
    def predictive(self):
        return stats.norm(loc=self.predictive_mean, scale=np.sqrt(self.predictive_variance))


class NormalMeanPrior:
    def __init__(self, mean, variance, noise_variance):
        self.mean = mean
        self.variance = variance
        self.noise_variance = noise_variance

    def update(self, sample: np.ndarray) -> NormalMeanPosterior:
        n = len(sample)
        posterior_variance = 1 / (1 / self.variance + n / self.noise_variance)
        posterior_mean = posterior_variance * (
            self.mean / self.variance + n * np.mean(sample) / self.noise_variance
        )
        return NormalMeanPosterior(float(posterior_mean), float(posterior_variance), self.noise_variance)


# Binomial likelihood, Beta prior on the loss probability (packet loss).


class LossProbabilityPosterior:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    @property
    def variance(self) -> float:
        total = self.a + self.b
        return self.a * self.b / (total**2 * (total + 1))

    def predictive_mean(self, trials: int) -> float:
        return trials * self.mean

    def predictive_variance(self, trials: int) -> float:
        total = self.a + self.b
        return trials * self.a * self.b * (total + trials) / (total**2 * (total + 1))

    def predictive(self, trials: int):
        return stats.betabinom(n=trials, a=self.a, b=self.b)


class LossProbabilityPrior:
    def __init__(self, a, b, trials_per_test):
        self.a = a
        self.b = b
        self.trials_per_test = trials_per_test

    def update(self, counts: np.ndarray) -> LossProbabilityPosterior:
        total_lost = float(np.sum(counts))
        total_sent = float(self.trials_per_test * len(counts))
        return LossProbabilityPosterior(self.a + total_lost, self.b + total_sent - total_lost)


# Gamma likelihood with known shape k, Gamma prior on the rate (throughput).


class GammaRatePosterior:
    def __init__(self, a, b, likelihood_shape):
        self.a = a
        self.b = b
        self.likelihood_shape = likelihood_shape

    @property
    def mean(self) -> float:
        return self.a / self.b

    @property
    def variance(self) -> float:
        return self.a / self.b**2

    @property
    def predictive_mean(self) -> float:
        return self.likelihood_shape * self.b / (self.a - 1)

    @property
    def predictive_variance(self) -> float:
        k, a = self.likelihood_shape, self.a
        return k * (k + a - 1) * self.b**2 / ((a - 1) ** 2 * (a - 2))

    @property
    def predictive(self):
        # Beta prime(k, a) scaled by b.
        return stats.betaprime(self.likelihood_shape, self.a, scale=self.b)


class GammaRatePrior:
    def __init__(self, a, b, likelihood_shape):
        self.a = a
        self.b = b
        self.likelihood_shape = likelihood_shape

    def update(self, sample: np.ndarray) -> GammaRatePosterior:
        return GammaRatePosterior(
            self.a + len(sample) * self.likelihood_shape,
            self.b + float(np.sum(sample)),
            self.likelihood_shape,
        )
