"""SignBridge AI — Pytest Global Configuration & Path Setup."""

import sys
from pathlib import Path

# Ensure the parent workspace root (which contains the SignBridgeAI package) is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
