"""Draws docs/images/timeline.png from a committed timeline (extra `figures`)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
LIVE, FIRST, NEUTRAL = "#257de0", "#f47230", "#9c9c9c"


def draw_timeline(timeline: pd.DataFrame, psi_alarm: float, out: Path) -> None:
    """Quality above, input drift below, on one time axis; promotions mark both."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    day = timeline["day"]
    fig, (quality, drift) = plt.subplots(
        2, 1, figsize=(9, 5.4), sharex=True, height_ratios=[3, 2], facecolor=SURFACE
    )
    for column, color, label in [
        ("first_model_auc", FIRST, "first model, never retrained"),
        ("auc", LIVE, "model in production"),
    ]:
        quality.plot(day, timeline[column], "o", ms=3, color=color, alpha=0.35)
        # Averaging across the start of the drift would draw the drop before it happened.
        for _, part in timeline.groupby("drift_active"):
            smooth = part[column].rolling(5, center=True, min_periods=2).mean()
            quality.plot(part["day"], smooth, color=color, lw=2, label=label)
            label = None
    quality.set_title(
        "ROC AUC of each day's clients (dots) and 5-day mean (lines)",
        loc="left",
        fontsize=10.5,
        color=INK,
    )
    quality.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)

    drift.plot(day, timeline["psi"], color=NEUTRAL, lw=2)
    drift.axhline(psi_alarm, color=MUTED, lw=1, ls=(0, (4, 3)))
    drift.text(1, psi_alarm + 0.04, f"alarm at {psi_alarm:g}", fontsize=8.5, color=MUTED)
    drift.set_title("Largest PSI over the input features", loc="left", fontsize=10.5, color=INK)
    drift.set_ylim(bottom=0)
    drift.set_xlabel("day", color=MUTED)

    promoted = timeline[timeline["action"].fillna("").str.endswith("promoted")]
    top = quality.get_ylim()[1]
    if timeline["drift_active"].any():
        start = day[timeline["drift_active"]].iloc[0] - 0.5
        for ax in (quality, drift):
            ax.axvspan(start, day.iloc[-1] + 0.5, color=GRID, alpha=0.35, lw=0, zorder=0)
        quality.text(start + 0.4, top, "drift", fontsize=8.5, color=MUTED, va="top")
    for row in promoted.itertuples():
        for ax in (quality, drift):
            ax.axvline(row.day + 0.5, color=NEUTRAL, lw=0.8, zorder=1)
        quality.text(row.day + 0.7, top, row.action.split()[0], fontsize=8.5, color=INK, va="top")

    for ax in (quality, drift):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.margins(x=0.01)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
