from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Algorithm = Literal[
    "linear_regression",
    "logistic_regression",
    "knn",
    "decision_tree",
    "random_forest",
    "kmeans",
    "pca",
]
Dataset = Literal["moons", "blobs", "linear", "iris", "breast_cancer"]


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: Algorithm = "logistic_regression"
    dataset: Dataset = "moons"
    seed: int = Field(default=42, ge=0, le=2147483647)
    n_samples: int = Field(default=240, ge=40, le=600)
    n_iters: int = Field(default=200, ge=1, le=800)
    lr: float = Field(default=0.05, gt=0, le=0.5, allow_inf_nan=False)
    optimizer: Literal["gd", "momentum"] = "gd"
    n_neighbors: int = Field(default=5, ge=1, le=30)
    max_depth: int = Field(default=5, ge=1, le=12)
    n_estimators: int = Field(default=12, ge=1, le=30)
    n_clusters: int = Field(default=3, ge=2, le=8)
    n_components: int = Field(default=2, ge=1, le=2)
    race: bool = False

    @model_validator(mode="after")
    def compatible_task(self):
        if self.algorithm == "linear_regression" and self.dataset != "linear":
            raise ValueError("Linear regression uses the linear regression dataset.")
        if self.dataset == "linear" and self.algorithm not in {
            "linear_regression",
            "pca",
        }:
            raise ValueError("Continuous regression targets cannot train a classifier.")
        if self.algorithm == "logistic_regression" and self.dataset not in {
            "moons",
            "breast_cancer",
        }:
            raise ValueError(
                "Binary logistic regression requires moons or breast_cancer."
            )
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    X: list[list[float]] = Field(min_length=1, max_length=1000)
