"""Design tokens and unified static Plotly styling for CareerShield AI."""

from __future__ import annotations

import plotly.graph_objects as go

PALETTE: dict[str, str] = {
    "sidebar_bg": "#0F172A",
    "brand_blue": "#2563EB",
    "brand_blue_soft": "#EFF6FF",
    "bg_canvas": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "bg_secondary": "#F1F5F9",
    "text_primary": "#0F172A",
    "text_secondary": "#64748B",
    "border": "#E2E8F0",
    "risk_low": "#059669",
    "risk_moderate": "#D97706",
    "risk_high": "#DC2626",
    "amber": "#D97706",
}

RISK_TIER_COLORS: dict[str, str] = {
    "Low Risk": PALETTE["risk_low"],
    "Moderate Risk": PALETTE["risk_moderate"],
    "High Risk": PALETTE["risk_high"],
}


def apply_plotly_theme(
    fig: go.Figure,
    *,
    title: str | None = None,
    height: int = 360,
    show_legend: bool = True,
    show_xgrid: bool = False,
    show_ygrid: bool = True,
) -> go.Figure:
    """Apply the Precision Trust Intelligence visual language to a Plotly figure.

    Disables animations and enforces clean typography, subtle gridlines, and
    consistent margins.
    """
    layout_kwargs: dict[str, object] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": PALETTE["bg_card"],
        "font": {
            "family": "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif",
            "color": PALETTE["text_primary"],
            "size": 14,
        },
        "height": height,
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 13, "color": PALETTE["text_secondary"]},
        },
        "margin": {"l": 16, "r": 16, "t": 48 if title else 24, "b": 16},
        "hoverlabel": {
            "bgcolor": PALETTE["sidebar_bg"],
            "font_color": "#FFFFFF",
            "font_size": 14,
        },
        "transition": {"duration": 0},
    }
    if title:
        layout_kwargs["title"] = {
            "text": title,
            "font": {"size": 16, "color": PALETTE["text_primary"]},
            "x": 0.0,
            "xanchor": "left",
        }

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=show_xgrid,
        gridcolor=PALETTE["border"],
        linecolor=PALETTE["border"],
        zeroline=False,
        tickfont={"color": PALETTE["text_secondary"], "size": 13},
        title_font={"color": PALETTE["text_secondary"], "size": 14},
    )
    fig.update_yaxes(
        showgrid=show_ygrid,
        gridcolor=PALETTE["border"],
        linecolor=PALETTE["border"],
        zeroline=False,
        tickfont={"color": PALETTE["text_secondary"], "size": 13},
        title_font={"color": PALETTE["text_secondary"], "size": 14},
    )
    return fig
