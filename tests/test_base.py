import pytest

from pymlkit import Estimator


@pytest.mark.parametrize("method", ["fit", "predict", "score"])
def test_base_requires_implementation(method):
    with pytest.raises(NotImplementedError, match=method):
        getattr(Estimator(), method)([[1.0]])
