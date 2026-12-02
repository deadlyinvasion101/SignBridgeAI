"""SignBridge AI — Data ingestion and dataset management package."""

from .download import (
    fetch_zenodo_file_catalog,
    load_target_classes,
    run_pipeline as run_download_pipeline,
)
from .splits import (
    generate_manifest,
    load_official_splits,
    scan_raw_videos,
)
from .verify_dataset import inspect_video_file, verify_from_manifest

__all__ = [
    "fetch_zenodo_file_catalog",
    "load_target_classes",
    "run_download_pipeline",
    "generate_manifest",
    "load_official_splits",
    "scan_raw_videos",
    "inspect_video_file",
    "verify_from_manifest",
]
