"""Chart Component Module"""
import plotly.graph_objects as go
import pandas as pd
from typing import List, Dict


def create_candlestick_chart(data: pd.DataFrame, title: str = "Price Trend") -> go.Figure:
    """
    Create candlestick chart

    Args:
        data: DataFrame containing OHLCV data
        title: chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure(data=[go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close'],
        name="Candlestick"
    )])

    fig.update_layout(
        title=title,
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        height=500
    )

    return fig


def create_line_chart(
    data: pd.Series,
    title: str = "Trend",
    color: str = "blue"
) -> go.Figure:
    """
    Create line chart

    Args:
        data: data series
        title: chart title
        color: line color

    Returns:
        Plotly Figure object
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data.values,
        mode='lines',
        name=title,
        line=dict(color=color)
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        height=400
    )

    return fig


def create_pie_chart(labels: List[str], values: List[float], title: str = "Distribution") -> go.Figure:
    """
    Create pie chart

    Args:
        labels: list of labels
        values: list of values
        title: chart title

    Returns:
        Plotly Figure object
    """
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.3
    )])

    fig.update_layout(
        title=title,
        height=400
    )

    return fig


def create_bar_chart(
    categories: List[str],
    values: List[float],
    title: str = "Bar Chart",
    color: str = "blue"
) -> go.Figure:
    """
    Create bar chart

    Args:
        categories: list of categories
        values: list of values
        title: chart title
        color: bar color

    Returns:
        Plotly Figure object
    """
    fig = go.Figure(data=[go.Bar(
        x=categories,
        y=values,
        marker_color=color
    )])

    fig.update_layout(
        title=title,
        xaxis_title="Category",
        yaxis_title="Value",
        height=400
    )

    return fig
