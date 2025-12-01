"""Streamlit app for exploring Neuroscope feature maps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st


st.set_page_config(page_title="Neuroscope Viewer", layout="wide")


@st.cache_data(show_spinner=False)
def _load_json_bytes(raw: bytes) -> Dict[str, Any]:
    return json.loads(raw.decode("utf-8"))


@st.cache_data(show_spinner=False)
def _load_json_path(path: str) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _select_feature_map() -> Optional[Dict[str, Any]]:
    st.sidebar.header("Feature Map Source")
    uploaded = st.sidebar.file_uploader("Upload feature_map.json", type="json")
    path_input = st.sidebar.text_input("Or load from path", value="")

    if uploaded is not None:
        return _load_json_bytes(uploaded.getvalue())
    if path_input:
        path = Path(path_input)
        if path.exists():
            return _load_json_path(str(path))
        st.sidebar.error(f"File not found: {path}")
    return None


def _render_meta(meta: Dict[str, Any]) -> None:
    st.subheader("Metadata")
    cols = st.columns(3)
    cols[0].metric("Model", meta.get("model", {}).get("name", "unknown"))
    cols[1].metric("Layer", str(meta.get("model", {}).get("layer_index", "?")))
    cols[2].metric("Tokens", str(meta.get("corpus", {}).get("num_tokens", "?")))
    st.write(meta)


def _render_clusters(data: Dict[str, Any]) -> None:
    clusters = data.get("clusters", [])
    if not clusters:
        st.warning("No clusters available in this feature map.")
        return

    cluster_labels = [
        f"Cluster {cluster['cluster_id']} ({cluster.get('total_neurons', 0)} neurons)" for cluster in clusters
    ]
    selected_idx = st.sidebar.selectbox("Choose cluster", range(len(clusters)), format_func=lambda i: cluster_labels[i])
    cluster = clusters[selected_idx]

    st.subheader(cluster_labels[selected_idx])
    neurons = cluster.get("neurons", [])
    if not neurons:
        st.info("This cluster does not contain exported neurons.")
        return

    neuron_label = st.selectbox(
        "Neuron",
        range(len(neurons)),
        format_func=lambda i: f"Neuron {neurons[i]['neuron_index']} (max={neurons[i]['max_abs_activation']:.3f})",
    )
    neuron = neurons[neuron_label]

    st.markdown(f"**Mean abs activation:** {neuron['mean_abs_activation']:.4f}")
    st.markdown(f"**Max abs activation:** {neuron['max_abs_activation']:.4f}")

    examples = neuron.get("top_examples", [])
    st.subheader("Top activating tokens")
    for example in examples:
        st.markdown(
            f"- `{example['token']}` (|score|={example['abs_score']:.3f}) "
            f"in context: {example['text']} [token #{example['position']}]"
        )


def main() -> None:
    st.title("Neuroscope Viewer")
    st.write("Load a feature map JSON to explore clusters, neurons, and example tokens.")

    feature_map = _select_feature_map()
    if feature_map is None:
        st.info("Upload a feature map JSON file or provide a path to get started.")
        return

    meta = feature_map.get("meta", {})
    _render_meta(meta)
    _render_clusters(feature_map)


if __name__ == "__main__":
    main()

