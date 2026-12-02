"""SignBridge AI Phase 2 ISL Alphanumeric Recognition Package."""

from .config import (
    StaticModelConfig,
    StaticTrainConfig,
    AugmentationConfig,
    DynamicDTWConfig,
)
from .labels import (
    STATIC_CLASSES,
    DYNAMIC_CLASSES,
    ALL_PHASE2_CLASSES,
    NUM_STATIC_CLASSES,
    NUM_DYNAMIC_CLASSES,
    label_to_static_index,
    static_index_to_label,
    label_to_dynamic_index,
    dynamic_index_to_label,
    is_static_class,
    is_dynamic_class,
    canonicalize_label,
)
from .dataset import (
    AlphabetStaticDataset,
    create_alphabet_dataloaders,
    apply_training_augmentation,
)
from .model import (
    AlphabetMLP,
    LinearBaselineClassifier,
    build_static_model,
)
from .dynamic_baseline import (
    DynamicTrajectoryClassifier,
    dynamic_time_warping_distance,
)
from .predict import AlphabetPredictor
from .session import (
    DEFAULT_FINGERSPELLING_LEXICON,
    FingerspellingSessionManager,
    suggest_word_corrections,
)

__all__ = [
    "StaticModelConfig",
    "StaticTrainConfig",
    "AugmentationConfig",
    "DynamicDTWConfig",
    "STATIC_CLASSES",
    "DYNAMIC_CLASSES",
    "ALL_PHASE2_CLASSES",
    "NUM_STATIC_CLASSES",
    "NUM_DYNAMIC_CLASSES",
    "label_to_static_index",
    "static_index_to_label",
    "label_to_dynamic_index",
    "dynamic_index_to_label",
    "is_static_class",
    "is_dynamic_class",
    "canonicalize_label",
    "AlphabetStaticDataset",
    "create_alphabet_dataloaders",
    "apply_training_augmentation",
    "AlphabetMLP",
    "LinearBaselineClassifier",
    "build_static_model",
    "DynamicTrajectoryClassifier",
    "dynamic_time_warping_distance",
    "AlphabetPredictor",
    "DEFAULT_FINGERSPELLING_LEXICON",
    "FingerspellingSessionManager",
    "suggest_word_corrections",
]
