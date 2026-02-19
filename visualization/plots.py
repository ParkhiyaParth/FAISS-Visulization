import plotly.express as px
import plotly.graph_objects as go
import numpy as np


def plot_vectors(
    reduced_vectors, sentences, cluster_ids=None, distances=None, retrieved_ids=None
):

    hover_text = []

    for i, sentence in enumerate(sentences):

        cluster = cluster_ids[i] if cluster_ids is not None else "N/A"

        retrieved = "Yes" if retrieved_ids is not None and i in retrieved_ids else "No"

        dist = round(distances[i], 4) if distances is not None else "N/A"

        text = f"""
Sentence: {sentence}
Cluster: {cluster}
Distance: {dist}
Retrieved: {retrieved}
"""
        hover_text.append(text)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=reduced_vectors[:, 0],
            y=reduced_vectors[:, 1],
            mode="markers",
            text=hover_text,
            hoverinfo="text",
            marker=dict(size=8),
        )
    )

    return fig


def add_query_and_neighbors(fig, reduced_query, reduced_neighbors):
    fig.add_trace(
        go.Scatter(
            x=[reduced_query[0]],
            y=[reduced_query[1]],
            mode="markers",
            marker=dict(size=14, symbol="x"),
            name="Query",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=reduced_neighbors[:, 0],
            y=reduced_neighbors[:, 1],
            mode="markers",
            marker=dict(size=10),
            name="Neighbors",
        )
    )

    return fig
