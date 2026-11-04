"""Small Matplotlib helpers for inspecting WaX results."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _axes(ax=None):
    if ax is None:
        figure, axes = plt.subplots()
    else:
        axes = ax
        figure = ax.figure
    return figure, axes


def plot_feature_relevance(result, *, ax=None, top_k: int | None = None, **kwargs: Any):
    figure, axes = _axes(ax)
    values = result.feature_relevance.sort_values(ascending=False)
    if top_k is not None:
        values = values.head(top_k)
    axes.barh(values.index.astype(str), values.to_numpy(), **kwargs)
    axes.invert_yaxis()
    axes.set_xlabel("WaX relevance")
    axes.set_title("Feature contribution to Wasserstein distance")
    figure.tight_layout()
    return figure, axes


def plot_sample_relevance(
    result,
    *,
    side: str = "source",
    ax=None,
    top_k: int | None = 20,
    **kwargs: Any,
):
    if side not in {"source", "target"}:
        raise ValueError("side must be source or target")
    figure, axes = _axes(ax)
    values = (result.source_relevance if side == "source" else result.target_relevance).sort_values(
        ascending=False
    )
    if top_k is not None:
        values = values.head(top_k)
    axes.barh(values.index.astype(str), values.to_numpy(), **kwargs)
    axes.invert_yaxis()
    axes.set_xlabel("WaX relevance")
    axes.set_title(f"{side.capitalize()} sample contribution")
    figure.tight_layout()
    return figure, axes


def plot_pair_relevance(result, *, ax=None, **kwargs: Any):
    figure, axes = _axes(ax)
    image = axes.imshow(result.pair_relevance, aspect="auto", **kwargs)
    axes.set_xlabel("Target sample")
    axes.set_ylabel("Source sample")
    axes.set_title("Sample-pair WaX relevance")
    figure.colorbar(image, ax=axes, label="relevance")
    figure.tight_layout()
    return figure, axes


def plot_subspace_relevance(result, *, ax=None, **kwargs: Any):
    figure, axes = _axes(ax)
    values = result.subspace_relevance.sort_values(ascending=False)
    axes.bar(values.index.astype(str), values.to_numpy(), **kwargs)
    axes.set_ylabel("WaX relevance")
    axes.set_title("U-WaX subspace contribution")
    figure.tight_layout()
    return figure, axes


def plot_subspace_projection(result, subspace: str, *, ax=None, **kwargs: Any):
    if subspace not in result.components:
        raise KeyError(f"unknown subspace {subspace!r}")
    figure, axes = _axes(ax)
    source = np.asarray(result.source_projection[subspace])
    target = np.asarray(result.target_projection[subspace])
    if source.shape[1] == 1:
        axes.scatter(source[:, 0], np.zeros(len(source)), label="source", **kwargs)
        axes.scatter(target[:, 0], np.zeros(len(target)), marker="x", label="target", **kwargs)
        axes.set_ylabel("0")
    else:
        axes.scatter(source[:, 0], source[:, 1], label="source", **kwargs)
        axes.scatter(target[:, 0], target[:, 1], marker="x", label="target", **kwargs)
        axes.set_ylabel("projection 2")
    axes.set_xlabel("projection 1")
    axes.set_title(f"U-WaX projection: {subspace}")
    axes.legend()
    figure.tight_layout()
    return figure, axes
