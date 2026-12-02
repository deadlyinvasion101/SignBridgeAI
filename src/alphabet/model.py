"""Model architectures for Phase 2 Static Alphanumeric Recognition.

Implements:
1. AlphabetMLP: Lightweight regularized Multilayer Perceptron with presence-mask gating,
   LayerNorm, and Dropout specifically sized for low-sample regime (232 train samples).
2. LinearBaselineClassifier: Scikit-learn Logistic Regression / Linear SVM baseline for benchmark comparison.
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import StaticModelConfig
from .labels import STATIC_CLASSES, NUM_STATIC_CLASSES, static_index_to_label


class AlphabetMLP(nn.Module):
    """Lightweight Regularized Multilayer Perceptron for 34-Class Static ISL Recognition.

    Capacity: ~19k parameters, specifically designed to avoid severe overfitting
    on small-sample fingerspelling datasets while maintaining expressive representation.
    """

    def __init__(self, config: Optional[StaticModelConfig] = None):
        super().__init__()
        self.config = config if config is not None else StaticModelConfig()

        in_dim = self.config.total_input_dim
        h1, h2 = self.config.hidden_dims
        num_classes = self.config.num_classes

        # First dense block
        self.fc1 = nn.Linear(in_dim, h1)
        self.ln1 = nn.LayerNorm(h1) if self.config.use_layer_norm else nn.Identity()
        self.drop1 = nn.Dropout(self.config.dropout_rate)

        # Second dense block
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2) if self.config.use_layer_norm else nn.Identity()
        self.drop2 = nn.Dropout(self.config.dropout_rate * 0.8)

        # Classification head
        self.classifier = nn.Linear(h2, num_classes)

        # Initialize weights with Xavier uniform
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch_size, total_input_dim) where total_input_dim is 128
               (126 normalized coordinates + 2 presence mask values).

        Returns:
            Logits of shape (batch_size, num_classes).
        """
        out = self.fc1(x)
        out = self.ln1(out)
        out = F.relu(out)
        out = self.drop1(out)

        out = self.fc2(out)
        out = self.ln2(out)
        out = F.relu(out)
        out = self.drop2(out)

        logits = self.classifier(out)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Compute softmax probabilities."""
        self.eval()
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def predict_top_k(
        self, x: torch.Tensor, k: int = 3
    ) -> List[List[Tuple[str, float]]]:
        """Return Top-K predicted labels and confidence scores for a batch."""
        probs = self.predict_proba(x)
        top_probs, top_indices = torch.topk(probs, k=min(k, probs.size(-1)), dim=-1)

        results = []
        for b in range(top_indices.size(0)):
            batch_res = []
            for rank in range(top_indices.size(1)):
                idx = top_indices[b, rank].item()
                conf = float(top_probs[b, rank].item())
                label = static_index_to_label(idx)
                batch_res.append((label, conf))
            results.append(batch_res)
        return results

    @property
    def total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LinearBaselineClassifier:
    """Scikit-Learn Statistical Baseline (Logistic Regression / Linear SVM) for comparison."""

    def __init__(self, model_type: str = "logistic_regression", C: float = 1.0, seed: int = 42):
        self.model_type = model_type.lower()
        self.C = C
        self.seed = seed
        self.model = None
        self._init_model()

    def _init_model(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.calibration import CalibratedClassifierCV

        if self.model_type == "logistic_regression":
            self.model = LogisticRegression(
                C=self.C,
                max_iter=1000,
                random_state=self.seed,
                solver="lbfgs",
            )
        elif self.model_type in ["svm", "linear_svm"]:
            base_svc = LinearSVC(C=self.C, max_iter=2000, random_state=self.seed)
            self.model = CalibratedClassifierCV(base_svc)
        else:
            raise ValueError(f"Unknown linear model type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit model on training features (N, 128) and integer labels (N,)."""
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(self.model.score(X, y))


def build_static_model(config: Optional[StaticModelConfig] = None) -> AlphabetMLP:
    """Factory creating an instance of AlphabetMLP."""
    return AlphabetMLP(config=config)
