"""Result serialization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .schemas import PredictionResult


def write_predictions_csv(results: Iterable[PredictionResult], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [res.to_dict() for res in results]
    pd.DataFrame(rows).to_csv(path, index=False)
