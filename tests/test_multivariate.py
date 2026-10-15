import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from yule import kl_divergence, log_likelihood, multivariate


def correlation_break(n=1000, m0=500, seed=0):
    # Four series with unit variance throughout: independent, then correlated at 0.9
    rng = np.random.default_rng(seed)
    cov = np.full((4, 4), 0.9) + 0.1 * np.eye(4)
    return np.vstack(
        [rng.normal(size=(m0, 4)), rng.multivariate_normal(np.zeros(4), cov, n - m0)]
    )


def variance_break(n=1000, m0=500, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(0, 1, (m0, k)), rng.normal(0, 3, (n - m0, k))])


def test_segment_loglik_matches_the_multivariate_density():
    x = np.random.default_rng(0).multivariate_normal([1, 2], [[2, 0.5], [0.5, 1]], 300)
    cov = np.cov(x.T, bias=True)  # 1/N

    expected = multivariate_normal(x.mean(axis=0), cov).logpdf(x).sum()

    assert multivariate.segment_loglik(300, cov[None])[0] == pytest.approx(expected)


def test_divergence_is_zero_for_identical_parameters_and_symmetric():
    mean = np.array([[0.1, -0.2]])
    cov = np.array([[[2.0, 0.3], [0.3, 1.0]]])
    other_mean = np.array([[0.4, 0.0]])
    other_cov = np.array([[[1.0, -0.2], [-0.2, 3.0]]])

    assert multivariate.symmetric_kl(mean, cov, mean, cov)[0] == pytest.approx(0)
    d12 = multivariate.symmetric_kl(mean, cov, other_mean, other_cov)
    d21 = multivariate.symmetric_kl(other_mean, other_cov, mean, cov)
    assert d12[0] > 0
    assert d12[0] == pytest.approx(d21[0])


def test_k1_matches_the_univariate_curves():
    x = np.random.default_rng(1).standard_t(4, 800)
    x = (x - x.mean()) / x.std()

    pairs = [
        (multivariate.global_divergence(x), kl_divergence.global_divergence(x)),
        (multivariate.global_loglik(x), log_likelihood.global_loglik(x)),
        (multivariate.local_divergence(x, 40), kl_divergence.local_divergence(x, 40)),
        (multivariate.local_llr(x, 40), log_likelihood.local_llr(x, 40)),
    ]
    for joint, single in pairs:
        # Only the regularisation eps differs
        assert np.allclose(joint, single, rtol=1e-4, atol=1e-6)
        assert list(joint.index) == list(single.index)


def test_k1_gives_the_same_breaks_as_the_univariate_detectors():
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0, s, 400) for s in (1, 4, 1, 5)])

    assert list(multivariate.detect(x, 60, "ll")) == list(log_likelihood.detect(x, 60))
    univariate_kl = kl_divergence.find_breaks(kl_divergence.local_divergence(x, 60), 60)
    assert list(multivariate.detect(x, 60, "kl")) == list(univariate_kl)


def test_threshold_is_the_univariate_one_for_k1_and_grows_with_k():
    assert multivariate.threshold(60, 1, "kl") == pytest.approx(
        kl_divergence.threshold(60)
    )
    assert multivariate.threshold(60, 1, "ll") == pytest.approx(
        log_likelihood.threshold(60)
    )
    assert multivariate.threshold(60, 4, "ll") > multivariate.threshold(60, 2, "ll")


def test_joint_detection_finds_a_variance_break():
    x = variance_break()

    for method in ("kl", "ll"):
        breaks = multivariate.detect(x, 60, method)
        assert len(breaks) == 1
        assert abs(breaks[0] - 500) <= 10
    assert abs(multivariate.global_loglik(x).idxmax() - 500) <= 10
    assert abs(multivariate.global_divergence(x).idxmax() - 500) <= 10


def test_joint_detection_sees_a_change_of_correlation_that_single_series_miss():
    x = correlation_break()

    for method in ("kl", "ll"):
        breaks = multivariate.detect(x, 60, method)
        assert len(breaks) == 1
        assert abs(breaks[0] - 500) <= 10
    # Every column has unit variance on both sides: no univariate break
    for column in range(4):
        assert len(log_likelihood.detect(x[:, column], 60)) == 0


def test_no_break_in_stationary_noise():
    x = np.random.default_rng(4).normal(size=(1500, 4))

    assert len(multivariate.detect(x, 60, "ll")) == 0
    assert len(multivariate.detect(x, 60, "kl")) == 0


def test_window_must_be_larger_than_k():
    x = np.random.default_rng(0).normal(size=(200, 4))

    with pytest.raises(ValueError):
        multivariate.local_llr(x, 4)
    with pytest.raises(ValueError):
        multivariate.global_divergence(x, margin=0.01)  # blocks of 2 samples
    multivariate.local_llr(x, 5)  # r = K + 1 is the smallest allowed


def test_covariances_are_symmetric_and_regularised():
    # Two identical columns: the covariance is singular without epsilon
    col = np.random.default_rng(0).normal(size=(100, 1))
    values = np.hstack([col, col])
    stats = multivariate.block_stats(values)

    _, cov = stats(np.array([0]), np.array([50]))

    assert np.array_equal(cov[0], cov[0].T)
    assert np.linalg.eigvalsh(cov[0]).min() >= multivariate.EPS * 0.99
    assert np.isfinite(multivariate.local_llr(values, 10)).all()


def test_standardise():
    frame = pd.DataFrame(np.random.default_rng(0).normal(3, 5, (100, 2)))

    z = multivariate.standardise(frame)

    assert np.allclose(z.mean(), 0)
    assert np.allclose(z.std(), 1)


def test_fuse_dates_gives_the_mean_and_the_spread():
    d = pd.Timestamp
    mean, spread = multivariate.fuse_dates([d("2020-02-10"), d("2020-02-20")])

    assert mean == d("2020-02-15")
    assert spread == pytest.approx(5)


def test_fusion_groups_the_stocks():
    d = pd.Timestamp
    by_stock = {
        "A": [d("2020-02-10"), d("2022-01-01")],
        "B": [d("2020-02-20")],
        "C": [d("2020-03-01")],
    }

    groups = multivariate.fusion(by_stock)

    assert len(groups) == 2
    assert groups[0][0] == d("2020-02-20")
    assert groups[0][2] == 3
    assert groups[1][2] == 1


def test_offset_ignores_far_breaks():
    d = pd.Timestamp
    event = (d("2023-03-19"), d("2023-03-19"))

    assert multivariate.offset([d("2023-03-02")], event) == -17
    assert multivariate.offset([d("2022-01-01")], event) is None
