"""
PDF screening report generator — PENDING IMPLEMENTATION (Stage 7).

Intended public interface:

    generate_pdf_report(prediction_result: dict, config: dict, out_path: Path) -> Path
        Builds the downloadable PDF described in Section 27 of the master
        spec: project name, timestamp, sample identifier, audio info,
        transcript, feature summary, predicted class + probability, model
        used, top SHAP contributors, plain-language explanation, and the
        medical disclaimer (get_disclaimer() from config_loader — always
        included, never omitted or reworded to sound more clinical).

`prediction_result` is expected to be the structured object produced by
predict.py's inference pipeline (see predict.py's module docstring) — this
generator must not reformat or reinterpret model output, only render it.

Raises:
    NotImplementedError: always, until Stage 7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def generate_pdf_report(prediction_result: Dict[str, Any], config: dict, out_path: Path) -> Path:
    """PENDING (Stage 7). See module docstring."""
    raise NotImplementedError(
        "report_generator.generate_pdf_report() is pending implementation."
    )
