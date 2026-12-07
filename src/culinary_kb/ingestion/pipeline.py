"""End-to-end batch pipeline: raw text file -> structured JSON knowledge base."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from ..config import Settings
from ..llm import ChatLLM
from ..storage import write_json_atomic
from .extraction import ExtractionError, extract_restaurant
from .parsing import assign_item_id, load_text, split_restaurant_paragraphs

logger = logging.getLogger(__name__)

PROGRESS_EVERY = 20


@dataclass
class PipelineReport:
    total: int = 0
    succeeded: int = 0
    failed: List[dict] = field(default_factory=list)


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    llm: ChatLLM,
    settings: Settings,
    limit: int | None = None,
) -> PipelineReport:
    """Extract every restaurant in ``input_path`` and write the results to ``output_path``.

    A single bad paragraph does not stop the run: failures are collected and written
    to ``<output>.failures.json`` so they can be reviewed and re-run.
    """
    paragraphs = split_restaurant_paragraphs(load_text(input_path))
    if limit is not None:
        paragraphs = paragraphs[:limit]

    report = PipelineReport(total=len(paragraphs))
    results: List[dict] = []

    for index, paragraph in enumerate(paragraphs):
        item_id = assign_item_id(index)
        try:
            restaurant = extract_restaurant(paragraph, llm, settings.max_repair_attempts)
            record = restaurant.model_dump(exclude_none=False)
            record["item_id"] = item_id
            results.append(record)
            report.succeeded += 1
        except ExtractionError as exc:
            logger.error("Item %d failed: %s", item_id, exc)
            report.failed.append({"item_id": item_id, "paragraph": paragraph, "error": str(exc)})

        if (index + 1) % PROGRESS_EVERY == 0:
            logger.info("%d / %d processed", index + 1, report.total)

    output = Path(output_path)
    write_json_atomic(output, results)
    if report.failed:
        write_json_atomic(output.with_suffix(".failures.json"), report.failed)

    logger.info("Done: %d succeeded, %d failed, written to %s", report.succeeded, len(report.failed), output)
    return report
