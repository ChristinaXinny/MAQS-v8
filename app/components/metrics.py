"""Metrics Display Component Module"""
import streamlit as st
from typing import Dict, Any


def display_metric_card(title: str, value: str, delta: str = None, help_text: str = None):
    """
    Display metric card

    Args:
        title: metric title
        value: metric value
        delta: change value
        help_text: help text
    """
    st.markdown(f"""
    <div style="background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; text-align: center;">
        <h3 style="margin: 0; color: #666;">{title}</h3>
        <p style="font-size: 1.5rem; font-weight: bold; margin: 0.5rem 0;">{value}</p>
        {f'<p style="color: {"green" if delta and float(delta) > 0 else "red"}; margin: 0;">{delta}</p>' if delta else ''}
    </div>
    """, unsafe_allow_html=True)

    if help_text:
        st.caption(help_text)


def display_signal_gauge(score: float, title: str = "Signal Strength"):
    """
    Display signal strength gauge

    Args:
        score: signal score (-1 to 1)
        title: title
    """
    # normalize score to 0-100 range
    normalized_score = (score + 1) / 2 * 100

    # determine color and status
    if score > 0.3:
        color = "🟢"
        status = "Bullish"
    elif score < -0.3:
        color = "🔴"
        status = "Bearish"
    else:
        color = "🟡"
        status = "Neutral"

    st.markdown(f"""
    <div style="text-align: center;">
        <h3>{title}</h3>
        <div style="font-size: 3rem; margin: 1rem 0;">{color}</div>
        <p style="font-size: 1.5rem;">{status}</p>
        <p>Score: {score:.4f}</p>
    </div>
    """, unsafe_allow_html=True)


def display_recommendation_card(recommendation: Dict[str, Any]):
    """
    Display investment recommendation card

    Args:
        recommendation: recommendation dict containing action, confidence, reason, risk
    """
    action = recommendation.get('action', 'HOLD')
    confidence = recommendation.get('confidence', 0)
    reason = recommendation.get('reason', '')
    risk = recommendation.get('risk', '')

    action_emojis = {
        'BUY': '🟢 BUY',
        'SELL': '🔴 SELL',
        'HOLD': '🟡 HOLD'
    }

    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 0.5rem; color: white;">
        <h2 style="margin: 0; font-size: 2rem;">{action_emojis.get(action, action)}</h2>
        <p style="font-size: 1.2rem; margin: 0.5rem 0;">Confidence: {confidence:.0f}%</p>
    </div>
    """, unsafe_allow_html=True)

    if reason:
        st.info(f"💡 {reason}")

    if risk:
        st.warning(f"⚠️ {risk}")


def display_key_metrics(metrics: Dict[str, float]):
    """
    Display key metrics

    Args:
        metrics: metrics dict
    """
    col1, col2, col3, col4 = st.columns(4)

    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())

    with col1:
        if len(metric_names) > 0:
            st.metric(metric_names[0], f"{metric_values[0]:.4f}")

    with col2:
        if len(metric_names) > 1:
            st.metric(metric_names[1], f"{metric_values[1]:.4f}")

    with col3:
        if len(metric_names) > 2:
            st.metric(metric_names[2], f"{metric_values[2]:.4f}")

    with col4:
        if len(metric_names) > 3:
            st.metric(metric_names[3], f"{metric_values[3]:.4f}")
