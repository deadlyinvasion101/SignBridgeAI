"""SignBridge AI — Continuous Translation Predictor.

High-level inference interface translating continuous ISL landmark streams,
video frames, or .pose files directly into natural English text.
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
import torch

from SignBridgeAI.src.continuous_translation.config import ContinuousTranslationConfig
from SignBridgeAI.src.continuous_translation.dataset import WordTokenizer
from SignBridgeAI.src.continuous_translation.feature_extractor import ContinuousFeatureExtractor
from SignBridgeAI.src.continuous_translation.model import ContinuousSignToEnglishModel


class ContinuousSignTranslator:
    """End-to-end continuous ISL-to-English translation predictor."""

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        vocab_path: Optional[Union[str, Path]] = None,
        config: Optional[ContinuousTranslationConfig] = None,
        device: Optional[str] = None,
    ):
        self.config = config or ContinuousTranslationConfig()
        self.device = torch.device(device or self.config.device)

        ckpt_path = Path(checkpoint_path or self.config.best_checkpoint_path)
        vc_path = Path(vocab_path or (self.config.checkpoint_dir / "continuous_translation_vocab.json"))

        self.is_loaded = False
        self.model: Optional[ContinuousSignToEnglishModel] = None
        self.tokenizer: Optional[WordTokenizer] = None
        self.extractor = ContinuousFeatureExtractor(self.config)

        if ckpt_path.exists() and vc_path.exists():
            self._load(ckpt_path, vc_path)
        else:
            print(f"[ContinuousSignTranslator] Checkpoint or vocab not found. Ready for initialization after training.")

    def _load(self, checkpoint_path: Path, vocab_path: Path) -> None:
        """Load tokenizer and model weights from disk."""
        self.tokenizer = WordTokenizer.load(vocab_path)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        vocab_size = ckpt.get("vocab_size", len(self.tokenizer))
        self.model = ContinuousSignToEnglishModel(vocab_size=vocab_size, config=self.config)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.is_loaded = True
        print(f"[ContinuousSignTranslator] Successfully loaded model from {checkpoint_path} ({self.device})")

    def translate_feature_sequence(self, features: np.ndarray) -> str:
        """Translate pre-extracted continuous feature sequence [T, 306] to English string."""
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return "Continuous translation model not initialized."

        if features is None or len(features) == 0:
            return ""

        # Limit to max frames
        if len(features) > self.config.max_frames:
            features = features[: self.config.max_frames]

        feat_tensor = torch.tensor(features, dtype=torch.float32, device=self.device)

        pred_ids = self.model.translate(
            feat_tensor,
            max_length=self.config.max_target_tokens,
            sos_id=WordTokenizer.SOS_ID,
            eos_id=WordTokenizer.EOS_ID,
        )

        english_text = self.tokenizer.decode(pred_ids, remove_special_tokens=True)
        return english_text

    def translate_pose_file(self, pose_file_path: Union[str, Path]) -> str:
        """Translate a .pose file to English text."""
        feats = self.extractor.extract_from_pose_file(pose_file_path)
        if feats is None or len(feats) == 0:
            return ""
        return self.translate_feature_sequence(feats)

    def translate_landmarks_stream(self, frame_landmarks_list: List[Dict]) -> str:
        """Translate a list of runtime landmark dictionaries (each with pose, left_hand, right_hand)."""
        if not frame_landmarks_list:
            return ""

        feature_frames = []
        prev_spatial = None

        for frame in frame_landmarks_list:
            combined, spatial = self.extractor.extract_from_live_landmarks(
                pose_landmarks=frame.get("pose"),
                left_hand_landmarks=frame.get("left_hand"),
                right_hand_landmarks=frame.get("right_hand"),
                prev_spatial=prev_spatial,
            )
            feature_frames.append(combined)
            prev_spatial = spatial

        feats = np.array(feature_frames, dtype=np.float32)
        return self.translate_feature_sequence(feats)
