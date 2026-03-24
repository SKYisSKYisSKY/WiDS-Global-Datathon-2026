from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import build_submission_frame, ensure_directory, load_train_test, save_dataframe, save_json
from src.features import HORIZONS_PRED, split_model_frames
from src.metrics import compute_metric_report
from src.postprocess import enforce_monotonicity


@dataclass
class HazardConfig:
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.15
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 400
    patience: int = 50
    n_splits: int = 5
    seeds: list[int] = field(default_factory=lambda: [2024, 2025, 2026, 2033, 2034])
    device: str = "cuda"

    def to_dict(self) -> dict[str, object]:
        return {
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "n_splits": self.n_splits,
            "seeds": self.seeds,
            "device": self.device,
        }


@dataclass
class HazardArtifacts:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    config: HazardConfig
    oof_predictions: np.ndarray
    test_predictions: np.ndarray
    metric_report: dict[str, float]
    device_used: str


class HazardNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(current_dim, len(HORIZONS_PRED))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_discrete_targets(
    time_values: np.ndarray, event_values: np.ndarray, horizons: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    survival_mask = np.zeros((len(time_values), len(horizons)), dtype=np.float32)
    event_mask = np.zeros((len(time_values), len(horizons)), dtype=np.float32)

    for row_index, (time_value, event_value) in enumerate(zip(time_values, event_values)):
        if event_value == 1:
            event_bin = int(np.searchsorted(horizons, time_value, side="left"))
            event_bin = min(event_bin, len(horizons) - 1)
            survival_mask[row_index, :event_bin] = 1.0
            event_mask[row_index, event_bin] = 1.0
        else:
            survival_mask[row_index, horizons <= time_value] = 1.0

    return survival_mask, event_mask


def discrete_time_nll(
    logits: torch.Tensor, survival_mask: torch.Tensor, event_mask: torch.Tensor
) -> torch.Tensor:
    hazards = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    survival_loss = -(survival_mask * torch.log1p(-hazards)).sum(dim=1)
    event_loss = -(event_mask * torch.log(hazards)).sum(dim=1)
    return (survival_loss + event_loss).mean()


def logits_to_cumulative_predictions(logits: torch.Tensor) -> torch.Tensor:
    hazards = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    survival = torch.cumprod(1.0 - hazards, dim=1)
    return 1.0 - survival


def predict_cumulative_probabilities(model: HazardNet, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(features, dtype=torch.float32, device=device)
        logits = model(inputs)
        predictions = logits_to_cumulative_predictions(logits).cpu().numpy()
    return enforce_monotonicity(predictions)


def train_hazard_cv_bag(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: HazardConfig,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, str]:
    feature_bundle = split_model_frames(
        train_df=train_df,
        test_df=test_df,
        use_engineered_surv_features=True,
    )
    X_train = feature_bundle.X_tree_train.to_numpy(dtype=np.float32)
    X_test = feature_bundle.X_tree_test.to_numpy(dtype=np.float32)
    event_values = train_df["event"].to_numpy(dtype=int)
    time_values = train_df["time_to_hit_hours"].to_numpy(dtype=float)

    device = resolve_device(config.device)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    oof_sum = np.zeros((len(train_df), len(HORIZONS_PRED)), dtype=np.float32)
    oof_count = np.zeros(len(train_df), dtype=np.float32)
    test_sum = np.zeros((len(test_df), len(HORIZONS_PRED)), dtype=np.float32)

    total_models = len(config.seeds) * config.n_splits
    model_count = 0
    start = perf_counter()

    for seed in config.seeds:
        set_seed(seed)
        cv = StratifiedKFold(
            n_splits=config.n_splits,
            shuffle=True,
            random_state=seed,
        )

        for fold_index, (train_index, valid_index) in enumerate(cv.split(X_train, event_values), start=1):
            scaler = StandardScaler()
            X_train_fold = scaler.fit_transform(X_train[train_index])
            X_valid_fold = scaler.transform(X_train[valid_index])
            X_test_fold = scaler.transform(X_test)

            train_survival_mask, train_event_mask = build_discrete_targets(
                time_values=time_values[train_index],
                event_values=event_values[train_index],
                horizons=HORIZONS_PRED,
            )

            train_dataset = TensorDataset(
                torch.tensor(X_train_fold, dtype=torch.float32),
                torch.tensor(train_survival_mask, dtype=torch.float32),
                torch.tensor(train_event_mask, dtype=torch.float32),
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=min(config.batch_size, len(train_dataset)),
                shuffle=True,
            )

            model = HazardNet(
                input_dim=X_train_fold.shape[1],
                hidden_dims=config.hidden_dims,
                dropout=config.dropout,
            ).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )

            best_score = -np.inf
            best_state: dict[str, torch.Tensor] | None = None
            wait = 0

            for _ in range(config.max_epochs):
                model.train()
                for batch_features, batch_survival_mask, batch_event_mask in train_loader:
                    batch_features = batch_features.to(device)
                    batch_survival_mask = batch_survival_mask.to(device)
                    batch_event_mask = batch_event_mask.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    batch_logits = model(batch_features)
                    loss = discrete_time_nll(
                        logits=batch_logits,
                        survival_mask=batch_survival_mask,
                        event_mask=batch_event_mask,
                    )
                    loss.backward()
                    optimizer.step()

                valid_predictions = predict_cumulative_probabilities(
                    model=model,
                    features=X_valid_fold,
                    device=device,
                )
                fold_metric = compute_metric_report(
                    time_values=time_values[valid_index],
                    event_values=event_values[valid_index],
                    prediction_matrix=valid_predictions,
                ).hybrid_score

                if fold_metric > best_score:
                    best_score = float(fold_metric)
                    best_state = {
                        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                    }
                    wait = 0
                else:
                    wait += 1
                    if wait >= config.patience:
                        break

            if best_state is None:
                raise RuntimeError("Hazard model failed to produce a checkpoint.")

            model.load_state_dict(best_state)
            valid_predictions = predict_cumulative_probabilities(
                model=model,
                features=X_valid_fold,
                device=device,
            )
            test_predictions = predict_cumulative_probabilities(
                model=model,
                features=X_test_fold,
                device=device,
            )

            oof_sum[valid_index] += valid_predictions
            oof_count[valid_index] += 1
            test_sum += test_predictions
            model_count += 1

            if verbose:
                elapsed_minutes = (perf_counter() - start) / 60.0
                print(
                    f"Hazard seed {seed} fold {fold_index}/{config.n_splits} complete "
                    f"[{model_count}/{total_models}, {elapsed_minutes:.1f}m, best={best_score:.5f}]"
                )

    oof_predictions = oof_sum / np.clip(oof_count[:, None], 1.0, None)
    test_predictions = test_sum / float(total_models)
    return enforce_monotonicity(oof_predictions), enforce_monotonicity(test_predictions), str(device)


def run_hazard_pipeline(
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    config: HazardConfig | None = None,
    verbose: bool = True,
) -> HazardArtifacts:
    hazard_config = config or HazardConfig()
    train_df, test_df = load_train_test(data_dir)
    oof_predictions, test_predictions, device_used = train_hazard_cv_bag(
        train_df=train_df,
        test_df=test_df,
        config=hazard_config,
        verbose=verbose,
    )

    metric_report = compute_metric_report(
        time_values=train_df["time_to_hit_hours"].to_numpy(dtype=float),
        event_values=train_df["event"].to_numpy(dtype=int),
        prediction_matrix=oof_predictions,
    ).to_dict()

    artifacts = HazardArtifacts(
        train_df=train_df,
        test_df=test_df,
        config=hazard_config,
        oof_predictions=oof_predictions,
        test_predictions=test_predictions,
        metric_report=metric_report,
        device_used=device_used,
    )

    if output_dir is not None:
        save_hazard_artifacts(artifacts, output_dir)

    return artifacts


def save_hazard_artifacts(artifacts: HazardArtifacts, output_dir: str | Path) -> None:
    resolved_dir = ensure_directory(output_dir)

    oof_frame = build_submission_frame(
        event_ids=artifacts.train_df["event_id"],
        predictions=artifacts.oof_predictions,
    )
    oof_frame.insert(1, "time_to_hit_hours", artifacts.train_df["time_to_hit_hours"])
    oof_frame.insert(2, "event", artifacts.train_df["event"])
    submission = build_submission_frame(
        event_ids=artifacts.test_df["event_id"],
        predictions=artifacts.test_predictions,
    )

    save_dataframe(oof_frame, resolved_dir / "oof_predictions.csv")
    save_dataframe(submission, resolved_dir / "submission.csv")
    save_json(artifacts.metric_report | {"device_used": artifacts.device_used}, resolved_dir / "metrics.json")
    save_json(artifacts.config.to_dict(), resolved_dir / "config.json")

    np.savez_compressed(
        resolved_dir / "predictions.npz",
        oof_predictions=artifacts.oof_predictions,
        test_predictions=artifacts.test_predictions,
    )
