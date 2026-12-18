import numpy as np
import polars as pl


# All categorical vocabularies, continuous scaling and network parameters are
# fitted inside the supplied training partition. Inference needs only NumPy.
def _inputs(frame, state):
    values = frame.select(state["numeric_columns"]).to_numpy().astype(np.float32)
    values = (values - np.asarray(state["means"], dtype=np.float32)) / np.asarray(
        state["scales"], dtype=np.float32
    )
    if not np.isfinite(values).all():
        raise ValueError("nonfinite player model inputs")
    indices = []
    for column in state["category_columns"]:
        vocabulary = state["vocabularies"][column]
        mapping = {value: i + 1 for i, value in enumerate(vocabulary)}
        indices.append(
            np.array([mapping.get(int(v), 0) for v in frame[column]], dtype=np.int64)
        )
    return values, indices


def fit(frame, numeric_columns, category_columns, *, seed=42, epochs=12):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    values = frame.select(numeric_columns).to_numpy().astype(np.float32)
    state = {
        "algorithm": "player_embedding",
        "columns": [*numeric_columns, *category_columns],
        "classes": 2,
        "numeric_columns": numeric_columns,
        "category_columns": category_columns,
        "vocabularies": {
            c: sorted(set(frame[c].to_list()) - {0}) for c in category_columns
        },
        "means": values.mean(axis=0).tolist(),
        "scales": np.maximum(values.std(axis=0), 1e-5).tolist(),
        "group_by": ["game_id", "team_id"],
        "parameters": {
            "epochs": epochs,
            "hidden": 32,
            "embedding_dim": 6,
            "batch_groups": 384,
            "learning_rate": 0.003,
            "weight_decay": 0.01,
            "device": "cpu",
            "normalization": "group softmax",
            "seed": seed,
        },
    }
    work = frame.sort(*state["group_by"])
    numeric, categorical = _inputs(work, state)
    keys = work.select(state["group_by"]).to_numpy()
    starts = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1]
    sizes = np.diff(np.r_[starts, len(keys)])
    positions = starts[:, None] + np.arange(sizes.max())
    valid = np.arange(sizes.max())[None, :] < sizes[:, None]
    positions = np.where(valid, positions, 0)
    labels = work["target"].to_numpy()[positions] * valid
    if (labels.sum(axis=1) != 1).any():
        raise ValueError("each group requires one positive candidate")
    y = torch.from_numpy(labels.argmax(axis=1))
    x = torch.from_numpy(numeric[positions])
    cats = [torch.from_numpy(code[positions]) for code in categorical]
    mask = torch.from_numpy(valid)
    embeddings = nn.ModuleList(
        nn.Embedding(len(v) + 1, 6, padding_idx=0)
        for v in state["vocabularies"].values()
    )
    net = nn.Sequential(
        nn.Linear(x.shape[-1] + 6 * len(cats), 32), nn.ReLU(), nn.Linear(32, 1)
    )
    optimizer = torch.optim.AdamW(
        [*net.parameters(), *embeddings.parameters()], lr=0.003, weight_decay=0.01
    )
    for _ in range(epochs):
        for batch in torch.randperm(len(sizes)).split(384):
            features = [
                x[batch],
                *(
                    layer(code[batch])
                    for layer, code in zip(embeddings, cats, strict=True)
                ),
            ]
            logits = (
                net(torch.cat(features, dim=-1))
                .squeeze(-1)
                .masked_fill(~mask[batch], -torch.inf)
            )
            loss = nn.functional.cross_entropy(logits, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    state["embeddings"] = [
        layer.weight.detach().numpy().tolist() for layer in embeddings
    ]
    state["layers"] = [
        {
            "weight": layer.weight.detach().numpy().tolist(),
            "bias": layer.bias.detach().numpy().tolist(),
        }
        for layer in (net[0], net[2])
    ]
    return state


def predict(state, frame):
    """Return positive choice weights for portable group normalization."""
    x, codes = _inputs(frame, state)
    embeddings = [
        np.asarray(table, dtype=np.float64)[code]
        for table, code in zip(state["embeddings"], codes, strict=True)
    ]
    x = np.column_stack([x, *embeddings])
    for index, layer in enumerate(state["layers"]):
        x = x @ np.asarray(layer["weight"]).T + layer["bias"]
        if index == 0:
            x = np.maximum(x, 0)
    logits = x[:, 0]
    # Shift by the group maximum before exponentiation for numerical stability.
    shift = (
        frame.select(state["group_by"])
        .with_columns(pl.Series("_logit", logits))
        .select(pl.col("_logit").max().over(state["group_by"]))
        .to_series()
        .to_numpy()
    )
    return np.exp(logits - shift)
