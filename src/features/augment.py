"""SignBridge AI — Skeleton Coordinate Sequence Augmentation.

Provides spatial and temporal augmentations specifically designed for
normalized (T, 108) landmark coordinate sequences:
1. Coordinate Jitter: Adds small zero-mean Gaussian noise to simulate sensor noise.
2. Spatial Scaling: Scales coordinate amplitudes to simulate signer distance.
3. Spatial Shift: Applies small uniform translations across X/Y axes.
4. Temporal Dropout: Randomly zeros out 1-3 frames to simulate dropped tracking.
5. Temporal Stretch/Speed: Resamples sequence to a perturbed length then back to fixed T.
"""

from typing import Optional
import numpy as np


class CoordinateAugmentor:
    """Configurable data augmentor for normalized landmark sequences (T, D)."""

    def __init__(
        self,
        jitter_std: float = 0.015,
        scale_range: tuple = (0.92, 1.08),
        shift_range: tuple = (-0.03, 0.03),
        dropout_prob: float = 0.05,
        time_stretch_range: tuple = (0.85, 1.15),
        random_state: Optional[int] = None,
    ):
        self.jitter_std = jitter_std
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.dropout_prob = dropout_prob
        self.time_stretch_range = time_stretch_range
        self.rng = np.random.default_rng(random_state)

    def jitter(self, seq: np.ndarray) -> np.ndarray:
        """Add subtle Gaussian noise only to non-zero landmarks."""
        mask = seq != 0.0
        noise = self.rng.normal(0.0, self.jitter_std, size=seq.shape).astype(np.float32)
        out = seq + noise * mask
        return np.clip(out, -1.0, 1.0)

    def scale(self, seq: np.ndarray) -> np.ndarray:
        """Uniformly scale coordinates by a random factor in scale_range."""
        factor = float(self.rng.uniform(*self.scale_range))
        return np.clip(seq * factor, -1.0, 1.0)

    def shift(self, seq: np.ndarray) -> np.ndarray:
        """Shift (x, y) coordinates slightly while preserving zero-padding for undetected parts."""
        shift_x = float(self.rng.uniform(*self.shift_range))
        shift_y = float(self.rng.uniform(*self.shift_range))

        out = seq.copy()
        T, D = out.shape
        # Even indices are X, odd are Y
        x_indices = np.arange(0, D, 2)
        y_indices = np.arange(1, D, 2)

        x_mask = out[:, x_indices] != 0.0
        y_mask = out[:, y_indices] != 0.0

        out[:, x_indices] = np.where(x_mask, np.clip(out[:, x_indices] + shift_x, -1.0, 1.0), 0.0)
        out[:, y_indices] = np.where(y_mask, np.clip(out[:, y_indices] + shift_y, -1.0, 1.0), 0.0)
        return out

    def temporal_dropout(self, seq: np.ndarray) -> np.ndarray:
        """Randomly drop entire frames with probability dropout_prob."""
        out = seq.copy()
        T = out.shape[0]
        drop_mask = self.rng.uniform(0.0, 1.0, size=T) < self.dropout_prob
        out[drop_mask] = 0.0
        return out

    def time_stretch(self, seq: np.ndarray) -> np.ndarray:
        """Simulate signing speed changes by temporal interpolation."""
        T, D = seq.shape
        factor = float(self.rng.uniform(*self.time_stretch_range))
        new_len = max(8, int(round(T * factor)))

        src_indices = np.linspace(0, T - 1, num=new_len)
        stretched = np.empty((new_len, D), dtype=np.float32)
        for d in range(D):
            stretched[:, d] = np.interp(src_indices, np.arange(T), seq[:, d])

        # Resample back to original T length
        out = np.empty((T, D), dtype=np.float32)
        final_indices = np.linspace(0, new_len - 1, num=T)
        for d in range(D):
            out[:, d] = np.interp(final_indices, np.arange(new_len), stretched[:, d])

        return out

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        """Apply random pipeline of augmentations."""
        out = seq.copy().astype(np.float32)

        # 80% chance of jitter
        if self.rng.random() < 0.8:
            out = self.jitter(out)

        # 70% chance of scaling
        if self.rng.random() < 0.7:
            out = self.scale(out)

        # 50% chance of shift
        if self.rng.random() < 0.5:
            out = self.shift(out)

        # 40% chance of temporal stretch
        if self.rng.random() < 0.4:
            out = self.time_stretch(out)

        # 30% chance of temporal frame dropout
        if self.rng.random() < 0.3:
            out = self.temporal_dropout(out)

        return out.astype(np.float32)
