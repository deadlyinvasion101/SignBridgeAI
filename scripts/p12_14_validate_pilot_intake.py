"""CLI for Offline Native-Signer Pilot Data-Intake Validation (P12.14).

Example:
    python SignBridgeAI/scripts/p12_14_validate_pilot_intake.py \
        --manifest path/to/pilot_manifest.csv \
        --protocol protocol_a_unseen_signer \
        --video-root path/to/encrypted_videos \
        --out-json SignBridgeAI/logs/p12_14_intake_report.json \
        --out-md SignBridgeAI/logs/p12_14_intake_summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.pilot_intake import (
    NativePilotIntakeValidator,
    render_human_readable_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SignBridge AI — Offline Native ISL Pilot Data-Intake Validator (P12.14)"
    )
    parser.add_argument("--manifest", required=True, help="Path to pilot intake manifest CSV.")
    parser.add_argument(
        "--protocol",
        default="protocol_a_unseen_signer",
        choices=["protocol_a_unseen_signer", "protocol_b_unseen_sentence", "both"],
        help="Evaluation split protocol to enforce.",
    )
    parser.add_argument(
        "--video-root",
        default=None,
        help="Root directory used to resolve relative video_path values.",
    )
    parser.add_argument(
        "--register",
        default=None,
        help="Optional override path to authoritative governance register CSV (must be P12.12.1 v2+).",
    )
    parser.add_argument(
        "--out-json",
        default="SignBridgeAI/logs/p12_14_pilot_intake_report.json",
        help="Output path for machine-readable JSON validation report.",
    )
    parser.add_argument(
        "--out-md",
        default="SignBridgeAI/logs/p12_14_pilot_intake_summary.md",
        help="Output path for human-readable Markdown validation summary.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero (raise GovernanceViolationError) if any sample is quarantined.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validator = NativePilotIntakeValidator(
        video_root=args.video_root,
        governance_register_path=args.register,
    )
    eligible, quarantined, report = validator.validate_manifest_file(
        args.manifest,
        protocol_mode=args.protocol,
        strict=args.strict,
    )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_human_readable_summary(report), encoding="utf-8")

    print(
        f"Validated {report.total_samples} samples | "
        f"training_eligible={report.eligible_training_count} | "
        f"quarantined={report.quarantined_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
