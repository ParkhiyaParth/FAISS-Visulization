"""
Visualization Plots for FAISS Benchmarking

Professional Plotly visualizations for benchmark results and parameter sweeps.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Optional, List
import numpy as np


def plot_recall_vs_nprobe(
    results_df: pd.DataFrame, title: str = "Recall vs nprobe"
) -> go.Figure:
    """
    Plot recall as a function of nprobe.

    Shows how search quality improves with more clusters searched.

    Parameters
    ----------
    results_df : pd.DataFrame
        Sweep results with columns: nprobe, recall
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=results_df["nprobe"],
            y=results_df["recall"],
            mode="lines+markers",
            name="Recall@K",
            line=dict(color="#2E86DE", width=3),
            marker=dict(size=8),
        )
    )

    # Add target lines
    fig.add_hline(
        y=0.9, line_dash="dash", line_color="green", annotation_text="90% Recall Target"
    )
    fig.add_hline(
        y=0.95,
        line_dash="dash",
        line_color="orange",
        annotation_text="95% Recall Target",
    )

    fig.update_layout(
        title=title,
        xaxis_title="nprobe (clusters searched)",
        yaxis_title="Recall@K",
        yaxis=dict(range=[0, 1.05]),
        template="plotly_white",
        hovermode="x unified",
        height=500,
    )

    return fig


def plot_latency_vs_nprobe(
    results_df: pd.DataFrame, show_p95: bool = True, title: str = "Latency vs nprobe"
) -> go.Figure:
    """
    Plot latency as a function of nprobe.

    Shows how search time increases with more clusters searched.

    Parameters
    ----------
    results_df : pd.DataFrame
        Sweep results with columns: nprobe, latency_mean, latency_p95
    show_p95 : bool, default=True
        Whether to show P95 latency in addition to mean
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    fig = go.Figure()

    # Mean latency
    fig.add_trace(
        go.Scatter(
            x=results_df["nprobe"],
            y=results_df["latency_mean"] * 1000,  # Convert to ms
            mode="lines+markers",
            name="Mean Latency",
            line=dict(color="#EE5A6F", width=3),
            marker=dict(size=8),
        )
    )

    # P95 latency
    if show_p95 and "latency_p95" in results_df.columns:
        fig.add_trace(
            go.Scatter(
                x=results_df["nprobe"],
                y=results_df["latency_p95"] * 1000,  # Convert to ms
                mode="lines+markers",
                name="P95 Latency",
                line=dict(color="#FFA502", width=2, dash="dot"),
                marker=dict(size=6),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="nprobe (clusters searched)",
        yaxis_title="Latency (ms)",
        template="plotly_white",
        hovermode="x unified",
        height=500,
    )

    return fig


def plot_recall_vs_latency(
    results_df: pd.DataFrame,
    color_by: Optional[str] = None,
    title: str = "Recall vs Latency Tradeoff",
) -> go.Figure:
    """
    Plot recall-latency tradeoff curve.

    The "Pareto frontier" - shows configurations dominating in both metrics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Sweep results with columns: recall, latency_mean, and optional color_by column
    color_by : str, optional
        Column name to color points by (e.g., 'nprobe', 'm')
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    if color_by and color_by in results_df.columns:
        fig = px.scatter(
            results_df,
            x="latency_mean",
            y="recall",
            color=color_by,
            size_max=15,
            title=title,
            labels={"latency_mean": "Mean Latency (seconds)", "recall": "Recall@K"},
            hover_data=results_df.columns,
        )
    else:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=results_df["latency_mean"] * 1000,  # Convert to ms
                y=results_df["recall"],
                mode="markers",
                marker=dict(
                    size=10,
                    color=results_df["recall"],
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Recall"),
                ),
                text=[f"Config {i}" for i in range(len(results_df))],
                hovertemplate="<b>Latency:</b> %{x:.3f} ms<br>"
                + "<b>Recall:</b> %{y:.3f}<br>%{text}",
            )
        )

        fig.update_layout(
            title=title, xaxis_title="Mean Latency (ms)", yaxis_title="Recall@K"
        )

    fig.update_layout(template="plotly_white", height=500, showlegend=True)

    # Add ideal region annotation
    fig.add_annotation(
        x=results_df["latency_mean"].min() * 1000,
        y=results_df["recall"].max(),
        text="Ideal Region",
        showarrow=True,
        arrowhead=2,
        arrowcolor="green",
        ax=40,
        ay=-40,
    )

    return fig


def plot_memory_vs_recall(
    results_df: pd.DataFrame, title: str = "Memory vs Recall"
) -> go.Figure:
    """
    Plot memory usage vs recall.

    Shows compression-accuracy tradeoff for PQ indices.

    Parameters
    ----------
    results_df : pd.DataFrame
        Sweep results with columns: memory_mb, recall
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=results_df["memory_mb"],
            y=results_df["recall"],
            mode="markers",
            marker=dict(
                size=12,
                color=results_df["recall"],
                colorscale="RdYlGn",
                showscale=True,
                colorbar=dict(title="Recall"),
            ),
            text=[f"Config {i}" for i in range(len(results_df))],
            hovertemplate="<b>Memory:</b> %{x:.2f} MB<br>"
            + "<b>Recall:</b> %{y:.3f}<br>%{text}",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Memory Usage (MB)",
        yaxis_title="Recall@K",
        template="plotly_white",
        height=500,
    )

    return fig


def plot_qps_comparison(
    results_df: pd.DataFrame,
    group_by: str = "index_type",
    title: str = "QPS Comparison",
) -> go.Figure:
    """
    Compare QPS across different configurations.

    Parameters
    ----------
    results_df : pd.DataFrame
        Sweep results with columns: qps, and group_by column
    group_by : str, default='index_type'
        Column to group by
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    fig = px.bar(
        results_df,
        x=results_df.index,
        y="qps",
        color=group_by if group_by in results_df.columns else None,
        title=title,
        labels={"qps": "Queries Per Second", "index": "Configuration"},
        hover_data=results_df.columns,
    )

    fig.update_layout(
        template="plotly_white",
        height=500,
        xaxis_title="Configuration",
        yaxis_title="QPS (higher is better)",
    )

    return fig


def plot_latency_distribution(
    latencies: List[float], title: str = "Query Latency Distribution"
) -> go.Figure:
    """
    Plot histogram of query latencies.

    Shows latency distribution and identifies outliers.

    Parameters
    ----------
    latencies : List[float]
        List of query latencies in seconds
    title : str
        Plot title

    Returns
    -------
    fig : go.Figure
        Plotly figure
    """
    latencies_ms = np.array(latencies) * 1000  # Convert to ms

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=latencies_ms, nbinsx=30, name="Latency", marker=dict(color="#4834DF")
        )
    )

    # Add mean and percentile lines
    mean_latency = np.mean(latencies_ms)
    p95_latency = np.percentile(latencies_ms, 95)
    p99_latency = np.percentile(latencies_ms, 99)

    fig.add_vline(
        x=mean_latency,
        line_dash="dash",
        line_color="green",
        annotation_text=f"Mean: {mean_latency:.2f}ms",
    )
    fig.add_vline(
        x=p95_latency,
        line_dash="dash",
        line_color="orange",
        annotation_text=f"P95: {p95_latency:.2f}ms",
    )
    fig.add_vline(
        x=p99_latency,
        line_dash="dash",
        line_color="red",
        annotation_text=f"P99: {p99_latency:.2f}ms",
    )

    fig.update_layout(
        title=title,
        xaxis_title="Latency (ms)",
        yaxis_title="Frequency",
        template="plotly_white",
        height=500,
        showlegend=True,
    )

    return fig


def plot_comprehensive_dashboard(results_df: pd.DataFrame) -> List[go.Figure]:
    """
    Create comprehensive benchmark dashboard with multiple plots.

    Parameters
    ----------
    results_df : pd.DataFrame
        Complete benchmark results

    Returns
    -------
    figures : List[go.Figure]
        List of figures for dashboard
    """
    figures = []

    # 1. Recall vs nprobe (if available)
    if "nprobe" in results_df.columns:
        figures.append(plot_recall_vs_nprobe(results_df))
        figures.append(plot_latency_vs_nprobe(results_df))

    # 2. Recall-Latency tradeoff
    figures.append(plot_recall_vs_latency(results_df))

    # 3. Memory vs Recall
    if "memory_mb" in results_df.columns:
        figures.append(plot_memory_vs_recall(results_df))

    # 4. QPS comparison
    if "qps" in results_df.columns:
        figures.append(plot_qps_comparison(results_df))

    return figures


def create_results_table(
    results_df: pd.DataFrame, columns_to_show: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Format results table for display.

    Parameters
    ----------
    results_df : pd.DataFrame
        Raw results dataframe
    columns_to_show : List[str], optional
        Specific columns to include. If None, shows all.

    Returns
    -------
    formatted_df : pd.DataFrame
        Formatted dataframe ready for display
    """
    df = results_df.copy()

    # Round numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].round(4)

    # Convert latencies to milliseconds
    if "latency_mean" in df.columns:
        df["latency_mean_ms"] = (df["latency_mean"] * 1000).round(2)
        df = df.drop("latency_mean", axis=1)

    if "latency_p95" in df.columns:
        df["latency_p95_ms"] = (df["latency_p95"] * 1000).round(2)
        df = df.drop("latency_p95", axis=1)

    # Select columns if specified
    if columns_to_show:
        df = df[[col for col in columns_to_show if col in df.columns]]

    return df
