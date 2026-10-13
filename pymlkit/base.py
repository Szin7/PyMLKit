class Estimator:
    """Shared interface; concrete models choose their own score."""

    def fit(self, X, y=None):
        raise NotImplementedError("Implement fit in the concrete estimator.")

    def predict(self, X):
        raise NotImplementedError("Implement predict in the concrete estimator.")

    def score(self, X, y=None):
        raise NotImplementedError("Implement score in the concrete estimator.")
