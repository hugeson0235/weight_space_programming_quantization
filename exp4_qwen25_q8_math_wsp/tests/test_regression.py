import math

import numpy as np

from wsp_quant.regression import mean_token_kl, perplexity


def test_identical_distributions_have_zero_kl() -> None:
    values = np.log(np.array([[0.25, 0.75], [0.5, 0.5]]))
    assert abs(mean_token_kl(values, values)) < 1e-12


def test_perplexity() -> None:
    assert math.isclose(perplexity([math.log(0.5), math.log(0.5)]), 2.0)
