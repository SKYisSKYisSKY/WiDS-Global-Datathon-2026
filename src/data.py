from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIRNAME = "WiDSWorldWide_GlobalDathon26"
TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"
SAMPLE_SUBMISSION_FILENAME = "sample_submission.csv"
METADATA_FILENAME = "metaData.csv"


def _is_valid_data_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / TRAIN_FILENAME).exists()
        and (path / TEST_FILENAME).exists()
        and (path / SAMPLE_SUBMISSION_FILENAME).exists()
    )


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(Path(data_dir))

    env_data_dir = os.getenv("WIDS_DATA_DIR")
    if env_data_dir:
        candidates.append(Path(env_data_dir))

    candidates.extend(
        [
            PROJECT_ROOT / DEFAULT_DATA_DIRNAME,
            Path.cwd() / DEFAULT_DATA_DIRNAME,
            PROJECT_ROOT,
            Path.cwd(),
        ]
    )

    for candidate in candidates:
        candidate = candidate.resolve()
        if _is_valid_data_dir(candidate):
            return candidate

    checked = "\n".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Could not locate competition data directory. Checked:\n"
        f"{checked}"
    )


def load_train_test(data_dir: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    resolved_dir = resolve_data_dir(data_dir)
    train_df = pd.read_csv(resolved_dir / TRAIN_FILENAME)
    test_df = pd.read_csv(resolved_dir / TEST_FILENAME)
    return train_df, test_df


def load_sample_submission(data_dir: str | Path | None = None) -> pd.DataFrame:
    resolved_dir = resolve_data_dir(data_dir)
    return pd.read_csv(resolved_dir / SAMPLE_SUBMISSION_FILENAME)


def load_metadata(data_dir: str | Path | None = None) -> pd.DataFrame:
    resolved_dir = resolve_data_dir(data_dir)
    return pd.read_csv(resolved_dir / METADATA_FILENAME)


def build_submission_frame(event_ids: pd.Series, predictions) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": event_ids,
            "prob_12h": predictions[:, 0],
            "prob_24h": predictions[:, 1],
            "prob_48h": predictions[:, 2],
            "prob_72h": predictions[:, 3],
        }
    )


def ensure_directory(path: str | Path) -> Path:
    resolved_path = Path(path).resolve()
    resolved_path.mkdir(parents=True, exist_ok=True)
    return resolved_path


def save_json(payload: dict[str, Any], path: str | Path) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, sort_keys=True)


def save_dataframe(frame: pd.DataFrame, path: str | Path) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
