"""Neuron vector construction and clustering utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans

from .config import ClusteringConfig
from .model_hooks import ActivationDataset


@dataclass
class TokenExample:
    token: str
    token_id: int
    score: float
    abs_score: float
    text: str
    position: int


@dataclass
class NeuronSummary:
    neuron_index: int
    cluster_id: int
    mean_abs_activation: float
    max_abs_activation: float
    top_examples: List[TokenExample]


@dataclass
class ClusterInfo:
    cluster_id: int
    neurons: List[NeuronSummary]


@dataclass
class ClusteringResult:
    clusters: List[ClusterInfo]
    inertia: float
    feature_shape: Tuple[int, int]  # (num_neurons, num_tokens)


def _trim_text(text: str, max_len: int = 160) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _build_token_examples(
    neuron_vector: np.ndarray,
    token_indices: Sequence[int],
    dataset: ActivationDataset,
    top_k: int,
) -> List[TokenExample]:
    if top_k <= 0:
        return []

    abs_values = np.abs(neuron_vector)
    if abs_values.size == 0:
        return []

    top_indices = np.argsort(abs_values)[-top_k:][::-1]
    examples: List[TokenExample] = []
    for idx in top_indices:
        token_idx = token_indices[idx]
        examples.append(
            TokenExample(
                token=dataset.tokens[token_idx],
                token_id=dataset.token_ids[token_idx],
                score=float(neuron_vector[idx]),
                abs_score=float(abs_values[idx]),
                text=_trim_text(dataset.texts[dataset.source_indices[token_idx]]),
                position=int(dataset.token_positions[token_idx]),
            )
        )
    return examples


def cluster_neurons(
    dataset: ActivationDataset,
    clustering_cfg: ClusteringConfig,
    top_tokens_per_neuron: int,
) -> ClusteringResult:
    """Cluster neurons by their activation patterns across tokens."""

    if dataset.activations.numel() == 0:
        raise ValueError("Activation dataset is empty.")

    activations = dataset.activations.cpu()
    neuron_matrix = activations.transpose(0, 1).numpy()  # shape: (num_neurons, num_tokens)

    num_neurons, num_tokens = neuron_matrix.shape
    if num_neurons == 0 or num_tokens == 0:
        raise ValueError("Insufficient data to cluster neurons.")

    n_clusters = max(1, min(clustering_cfg.num_clusters, num_neurons))

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=clustering_cfg.random_state,
        max_iter=clustering_cfg.max_iter,
        n_init=clustering_cfg.n_init,
    )
    labels = kmeans.fit_predict(neuron_matrix)

    # Precompute token indices for referencing dataset-level information.
    token_indices = np.arange(num_tokens, dtype=int)

    cluster_map: Dict[int, List[NeuronSummary]] = defaultdict(list)
    for neuron_idx in range(num_neurons):
        cluster_id = int(labels[neuron_idx])
        neuron_vector = neuron_matrix[neuron_idx]
        mean_abs = float(np.mean(np.abs(neuron_vector)))
        max_abs = float(np.max(np.abs(neuron_vector)))
        top_examples = _build_token_examples(neuron_vector, token_indices, dataset, top_tokens_per_neuron)

        summary = NeuronSummary(
            neuron_index=neuron_idx,
            cluster_id=cluster_id,
            mean_abs_activation=mean_abs,
            max_abs_activation=max_abs,
            top_examples=top_examples,
        )
        cluster_map[cluster_id].append(summary)

    clusters: List[ClusterInfo] = []
    for cluster_id, neurons in sorted(cluster_map.items()):
        sorted_neurons = sorted(neurons, key=lambda n: n.max_abs_activation, reverse=True)
        clusters.append(ClusterInfo(cluster_id=cluster_id, neurons=sorted_neurons))

    return ClusteringResult(
        clusters=clusters,
        inertia=float(kmeans.inertia_),
        feature_shape=(num_neurons, num_tokens),
    )


__all__ = [
    "TokenExample",
    "NeuronSummary",
    "ClusterInfo",
    "ClusteringResult",
    "cluster_neurons",
]

