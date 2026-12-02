"""SignBridge AI — View Modules.

Provides dedicated, modular view renderers for each workspace.
"""

from .overview import render_overview_page
from .live_translate import (
    render_live_translate_page,
    ThreadSafeLiveConfig,
    ThreadSafeAlphabetState,
    LiveTranslateVideoProcessor,
)
from .upload_video import (
    render_upload_video_page,
    validate_video_file,
    MAX_UPLOAD_SIZE_MB,
    BUILTIN_SAMPLE_CLIPS,
    reset_upload_workspace,
)
from .history import render_history_page, get_aggregated_history
from .model_evaluation import render_model_evaluation_page, load_test_evaluation_report
from .settings import render_settings_page

__all__ = [
    "render_overview_page",
    "render_live_translate_page",
    "render_upload_video_page",
    "validate_video_file",
    "MAX_UPLOAD_SIZE_MB",
    "BUILTIN_SAMPLE_CLIPS",
    "reset_upload_workspace",
    "render_history_page",
    "get_aggregated_history",
    "render_model_evaluation_page",
    "load_test_evaluation_report",
    "render_settings_page",
    "ThreadSafeLiveConfig",
    "ThreadSafeAlphabetState",
    "LiveTranslateVideoProcessor",
]
