"""Train and score pre-play sequence models on archived football folds."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from satlab.core import zoo
from satlab.core.store import canonical_json
from satlab.domains.cfb import in_game, research
from satlab.domains.cfb.batch2_features import (
    EVALUATION,
    HISTORY_COLUMNS,
    KEY,
    PLAY_CLASSES,
    PLAY_KEY,
    STATE_COLUMNS,
)
from satlab.models.sequence import SequenceModel, restore

WINDOW = 12
SEED = 42
BATCH = 1024
ARCHITECTURES = {
    "state_mlp": ("mlp", False),
    "play_lstm": ("lstm", True),
    "win_transformer": ("transformer", False),
    "multitask_transformer": ("transformer", True),
}
TARGETS = ["target", "play_type", "yards_target", "turnover_target"]


class Examples:
    def __init__(self, rows, state, device):
        self.rows = rows.sort(PLAY_KEY)
        self.window = state["window"]
        values = self.rows.select(state["columns"]).to_numpy().astype(np.float32)
        values = (values - state["means"]) / state["scales"]
        self.values = torch.as_tensor(values, dtype=torch.float32, device=device)
        self.position = torch.as_tensor(
            self.rows.select(pl.int_range(pl.len()).over(KEY))
            .to_series()
            .to_numpy()
            .copy(),
            device=device,
        )
        self.targets = torch.as_tensor(
            self.rows.select(TARGETS)
            .cast({key: pl.Float32 for key in TARGETS})
            .to_numpy(),
            device=device,
        )
        self.weights = torch.as_tensor(
            self.rows["weight"].to_numpy().copy(), device=device
        )
        self.offsets = torch.arange(1 - self.window, 1, device=device)

    def inputs(self, rows):
        indices = rows[:, None] + self.offsets
        visible = self.position[rows, None] + self.offsets >= 0
        tokens = self.values[indices.clamp_min(0)] * visible[..., None]
        return torch.cat((tokens, visible[..., None]), dim=-1)


def _loss(output, target, weights, multitask):
    win = F.binary_cross_entropy_with_logits(
        output[:, 0], target[:, 0], reduction="none"
    )
    loss = (win * weights).sum() / weights.sum()
    if multitask:
        action = F.cross_entropy(output[:, 1:6], target[:, 1].long(), reduction="none")
        yards = F.smooth_l1_loss(
            output[:, 6], target[:, 2].nan_to_num() / 10, reduction="none"
        )
        turnover = F.binary_cross_entropy_with_logits(
            output[:, 7], target[:, 3].nan_to_num(), reduction="none"
        )
        for coefficient, errors, valid in (
            (0.35, action, torch.ones_like(weights)),
            (0.15, yards, target[:, 2].isfinite()),
            (0.35, turnover, target[:, 3].isfinite()),
        ):
            scale = weights * valid
            loss = loss + coefficient * (errors * scale).sum() / scale.sum().clamp_min(
                1e-9
            )
    return loss


@torch.inference_mode()
def predict(state, rows, device="cpu"):
    if state["algorithm"] == "forward_blend":
        probabilities = np.column_stack(
            [
                predict(member, rows, device)["probability"]
                for member in state["members"]
            ]
        )
        blend = probabilities @ state["blend"]
        logit = np.log(np.clip(blend, 1e-6, 1 - 1e-6) / np.clip(1 - blend, 1e-6, 1))
        return {
            "probability": 1
            / (1 + np.exp(-(logit * state["slope"] + state["intercept"])))
        }
    examples = Examples(rows, state, device)
    model = restore(state, device)
    scores = torch.cat(
        [
            model(examples.inputs(indices)).cpu()
            for indices in torch.arange(rows.height, device=device).split(BATCH)
        ]
    )
    result = {"probability": scores[:, 0].sigmoid().numpy()}
    if state["multitask"]:
        result["action_probabilities"] = scores[:, 1:6].softmax(dim=1).numpy()
        result["predicted_yards"] = scores[:, 6].numpy() * 10
        result["turnover_probability"] = scores[:, 7].sigmoid().numpy()
    return result


def fit(rows, architecture, multitask, device, epochs, samples):
    torch.manual_seed(SEED)
    columns = (
        STATE_COLUMNS if architecture == "mlp" else [*STATE_COLUMNS, *HISTORY_COLUMNS]
    )
    window = 1 if architecture == "mlp" else WINDOW
    stats = rows.select(columns).to_numpy()
    state = {
        "algorithm": "torch_sequence",
        "architecture": architecture,
        "columns": columns,
        "multitask": multitask,
        "window": window,
        "hidden": 32,
        "means": stats.mean(axis=0).tolist(),
        "scales": np.maximum(stats.std(axis=0), 1e-6).tolist(),
        "parameters": {"epochs": epochs, "sample_cap_per_epoch": samples, "seed": SEED},
    }
    del stats
    examples = Examples(rows, state, device)
    model = SequenceModel(architecture, len(columns) + 1, window).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(epochs):
        order = torch.randperm(rows.height, device=device)[:samples]
        for indices in order.split(BATCH):
            output = model(examples.inputs(indices))
            loss = _loss(
                output,
                examples.targets[indices],
                examples.weights[indices].float(),
                multitask,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    state["weights"] = {
        key: value.detach().cpu().tolist() for key, value in model.state_dict().items()
    }
    return state


def blend(members, probabilities, rows):
    y, weights = rows["target"].to_numpy(), rows["weight"].to_numpy()
    weights = weights / weights.sum()

    def logit(probability):
        p = np.clip(probability, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def chance(parameters):
        mix = probabilities @ parameters[:-2]
        return 1 / (1 + np.exp(-(logit(mix) * parameters[-2] + parameters[-1])))

    def loss(parameters):
        p = np.clip(chance(parameters), 1e-7, 1 - 1e-7)
        return -np.dot(weights, y * np.log(p) + (1 - y) * np.log1p(-p))

    n = len(members)
    initial = np.r_[np.full(n, 1 / n), 1.0, 0.0]
    fitted = minimize(
        loss,
        initial,
        method="SLSQP",
        bounds=[(0, 1)] * n + [(0.2, 5), (-2, 2)],
        constraints={"type": "eq", "fun": lambda x: x[:-2].sum() - 1},
    )
    if not fitted.success:
        raise ValueError(f"Blend calibration failed: {fitted.message}")
    return {
        "algorithm": "forward_blend",
        "members": members,
        "blend": fitted.x[:-2].tolist(),
        "slope": float(fitted.x[-2]),
        "intercept": float(fitted.x[-1]),
        "columns": sorted(
            {column for member in members for column in member["columns"]}
        ),
        "parameters": {
            "calibration_season": rows["season"][0],
            "weights": fitted.x[:-2].tolist(),
            "slope": float(fitted.x[-2]),
            "intercept": float(fitted.x[-1]),
        },
    }


def score(rows, result):
    y, w = rows["target"].to_numpy(), rows["weight"].to_numpy()
    p = result["probability"].astype(float)
    metrics = in_game._measure(y, p, w)
    metrics["accuracy"] = float(np.average((p >= 0.5) == y, weights=w))
    bins = []
    for i in range(10):
        mask = np.minimum((p * 10).astype(int), 9) == i
        if mask.any():
            bins.append(
                {
                    "bin": i,
                    "count": int(mask.sum()),
                    "weight": float(w[mask].sum()),
                    "estimated": float(np.average(p[mask], weights=w[mask])),
                    "actual": float(np.average(y[mask], weights=w[mask])),
                }
            )
    metrics["ece"] = (
        sum(b["weight"] * abs(b["estimated"] - b["actual"]) for b in bins) / w.sum()
    )
    if "action_probabilities" in result:
        action, p_action = rows["play_type"].to_numpy(), result["action_probabilities"]
        metrics["play_type_log_loss"] = float(
            np.average(-np.log(p_action[np.arange(len(action)), action]), weights=w)
        )
        metrics["play_type_accuracy"] = float(
            np.average(p_action.argmax(axis=1) == action, weights=w)
        )
        yards = rows["yards_target"].cast(pl.Float32).to_numpy()
        mask = np.isfinite(yards)
        metrics["yards_mae"] = float(
            np.average(
                np.abs(yards[mask] - result["predicted_yards"][mask]), weights=w[mask]
            )
        )
        turns = rows["turnover_target"].cast(pl.Float32).to_numpy()
        mask = np.isfinite(turns)
        metrics["turnover_average_precision"] = float(
            average_precision_score(
                turns[mask], result["turnover_probability"][mask], sample_weight=w[mask]
            )
        )
    return metrics, bins


def run(home, output, device, epochs, samples, seasons):
    tables = research.verified_tables(home)
    source = home / "batch2/presnap.parquet"
    data = pl.read_parquet(source)
    folds = pl.read_parquet(tables / "football/folds.parquet")
    prior = home / "batch1/zoo/in_game"
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    runs, states = [], {}
    for season in seasons:
        fold = folds.filter(pl.col("evaluation_season") == season)
        train = data.join(fold.filter(pl.col("role") == "train"), on=KEY, how="semi")
        test = data.join(
            fold.filter(pl.col("role") != "train"), on=KEY, how="semi"
        ).sort(PLAY_KEY)
        last = train["season"].max()
        fit_rows = train.filter(pl.col("season") < last)
        calibration = train.filter(pl.col("season") == last).sort(PLAY_KEY)
        if not (
            fit_rows.height and calibration.height and test.height and last < season
        ):
            raise ValueError("Invalid chronological fold")
        started = perf_counter()
        fitted = {
            name: fit(fit_rows, architecture, multi, device, epochs, samples)
            for name, (architecture, multi) in ARCHITECTURES.items()
        }
        members = list(fitted.values())
        validation = np.column_stack(
            [predict(state, calibration, device)["probability"] for state in members]
        )
        fitted["calibrated_ensemble"] = blend(members, validation, calibration)
        fitted["prior_logistic"] = zoo.load(prior, f"in_game/{season}")
        empirical = (
            fit_rows.group_by("start_down")
            .agg(
                *[
                    (pl.col("play_type") == code).mean().alias(f"type_{code}")
                    for code in range(len(PLAY_CLASSES))
                ],
                pl.col("yards_target").median().alias("yards"),
                pl.col("turnover_target").mean().alias("turnover"),
            )
            .sort("start_down")
        )
        fitted["historical_play_rates"] = {
            "algorithm": "historical_play_rates",
            "columns": ["start_down", *in_game.FEATURES],
            "parameters": {},
            "rates": empirical.to_dicts(),
            "win": fitted["prior_logistic"],
        }
        for name, state in fitted.items():
            result = forecast(state, test, device)
            metrics, bins = score(test, result)
            key = f"batch2_{name}_{season}"
            relative = f"predictions/{key}.parquet"
            columns = {}
            for field, values in result.items():
                columns[field] = pl.Series(values)
            test.select(*PLAY_KEY, *TARGETS).with_columns(**columns).write_parquet(
                output / relative
            )
            fit_seasons = sorted(fit_rows["season"].unique().to_list())
            train_rows = fit_rows
            if name == "calibrated_ensemble" or name == "prior_logistic":
                train_rows = train
                fit_seasons = sorted(train["season"].unique().to_list())
            runs.append(
                {
                    "id": key,
                    "task": "in_game",
                    "model": name,
                    "algorithm": state["algorithm"],
                    "features": state["columns"],
                    "parameters": state.get("parameters", {}),
                    "pool": "full",
                    "season": season,
                    "stress": season == research.STRESS,
                    "train_seasons": fit_seasons,
                    "train_rows": train_rows.height,
                    "train_games": train_rows.n_unique(KEY),
                    "eval_rows": test.height,
                    "eval_games": test.n_unique(KEY),
                    "metrics": metrics,
                    "calibration": bins,
                    "predictions": relative,
                    "device": device
                    if name in ARCHITECTURES or name == "calibrated_ensemble"
                    else "cpu",
                }
            )
            states[key] = state
            print(key, metrics, flush=True)
        (output / "catalog.json").write_text(
            canonical_json({"runs": runs}), encoding="utf-8"
        )
        (output / "states.json").write_text(canonical_json(states), encoding="utf-8")
        print(f"Finished {season} in {perf_counter() - started:.1f}s", flush=True)


def forecast(state, rows, device="cpu"):
    if state["algorithm"] == "pre_snap_logistic":
        return {
            "probability": in_game._predict(
                state, rows.select(in_game.FEATURES).to_numpy()
            )
        }
    if state["algorithm"] == "historical_play_rates":
        index = rows["start_down"].to_numpy() - 1
        rates = pl.DataFrame(state["rates"])
        return forecast(state["win"], rows) | {
            "action_probabilities": rates.select(
                [f"type_{i}" for i in range(len(PLAY_CLASSES))]
            ).to_numpy()[index],
            "predicted_yards": rates["yards"].to_numpy()[index],
            "turnover_probability": rates["turnover"].to_numpy()[index],
        }
    return predict(state, rows, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path(".local"))
    parser.add_argument("--output", type=Path, default=Path(".local/batch2/sequence"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seasons", nargs="+", type=int, default=EVALUATION)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.samples < BATCH
        or not set(args.seasons) <= set(EVALUATION)
    ):
        parser.error("Invalid Batch 2 sequence configuration")
    torch.set_num_threads(2)
    run(args.home, args.output, args.device, args.epochs, args.samples, args.seasons)


if __name__ == "__main__":
    main()
