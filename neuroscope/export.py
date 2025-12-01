"""Feature map export utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .cluster import ClusterInfo, ClusteringResult, NeuronSummary, TokenExample
from .config import ClusteringConfig, ExportConfig, ModelConfig
from .model_hooks import ActivationDataset


def _serialize_example(example: TokenExample) -> Dict[str, Any]:
    return {
        "token": example.token,
        "token_id": example.token_id,
        "score": example.score,
        "abs_score": example.abs_score,
        "text": example.text,
        "position": example.position,
    }


def _serialize_neuron(neuron: NeuronSummary) -> Dict[str, Any]:
    return {
        "neuron_index": neuron.neuron_index,
        "cluster_id": neuron.cluster_id,
        "mean_abs_activation": neuron.mean_abs_activation,
        "max_abs_activation": neuron.max_abs_activation,
        "top_examples": [_serialize_example(example) for example in neuron.top_examples],
    }


def _serialize_cluster(cluster: ClusterInfo, export_cfg: ExportConfig) -> Dict[str, Any]:
    neurons = cluster.neurons[: export_cfg.example_neurons_per_cluster]
    return {
        "cluster_id": cluster.cluster_id,
        "total_neurons": len(cluster.neurons),
        "neurons": [_serialize_neuron(neuron) for neuron in neurons],
    }


def export_feature_map(
    output_path: str,
    dataset: ActivationDataset,
    clustering_result: ClusteringResult,
    model_cfg: ModelConfig,
    clustering_cfg: ClusteringConfig,
    export_cfg: ExportConfig,
) -> Path:
    """Write the feature map JSON to disk."""

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": model_cfg.model_name,
            "layer_index": model_cfg.layer_index,
            "max_seq_len": model_cfg.max_seq_len,
            "max_tokens_total": model_cfg.max_tokens_total,
            "hidden_size": dataset.num_neurons,
        },
        "corpus": {
            "num_lines": len(dataset.texts),
            "num_tokens": dataset.num_tokens,
        },
        "clustering": {
            "num_clusters_requested": clustering_cfg.num_clusters,
            "num_clusters_actual": len(clustering_result.clusters),
            "random_state": clustering_cfg.random_state,
            "max_iter": clustering_cfg.max_iter,
            "n_init": clustering_cfg.n_init,
            "inertia": clustering_result.inertia,
            "feature_shape": clustering_result.feature_shape,
        },
        "export": {
            "example_neurons_per_cluster": export_cfg.example_neurons_per_cluster,
            "top_tokens_per_neuron": export_cfg.top_tokens_per_neuron,
        },
    }

    clusters_payload = [_serialize_cluster(cluster, export_cfg) for cluster in clustering_result.clusters]

    payload = {"meta": meta, "clusters": clusters_payload}

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return output


__all__ = ["export_feature_map"]

