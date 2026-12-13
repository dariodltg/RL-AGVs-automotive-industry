"""
Export figures for the TFM evaluation chapter.

Generates four PNG figures at 300 DPI from experiments.db and TensorBoard:

    F1  exp2_scaling_reward.png         Mean reward per (agent, n_agvs)
    F2  exp2_scaling_collisions.png     Mean collisions per n_agvs (PPO blow-up)
    F3  exp3_robustness_reward.png      Mean reward per (agent, load_level)
    F4  exp1_training_curve.png         ep_rew_mean vs timestep for the winner

Output directory: resources/imgs/figures/

Statistical convention
----------------------
For each combination (agent x condition), the reward / collisions are first
averaged within each seed (5 seeds per combination, 20 episodes per seed),
then mean and std across seeds are reported. This separates within-seed
noise from across-seed variability, which is the meaningful one for a
robustness claim about the policy.

Usage
-----
    python scripts/export_figures.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DB_PATH    = Path(r"C:\agv-experiments\experiments.db")
TB_BASE    = Path("logs/tensorboard")
WINNING_TB = TB_BASE / "ppo_ent0.01_lr0.001_ns1024" / "PPO_1"
OUT_DIR    = Path("resources/imgs/figures")

AGENT_ORDER  = ["astar", "ppo", "random"]
AGENT_LABELS = {"ppo": "PPO", "astar": "A* + greedy", "random": "Aleatorio"}
AGENT_COLORS = {
    "ppo":    "#0072B2",  # blue   (colour-blind friendly)
    "astar":  "#009E73",  # green
    "random": "#999999",  # grey
}


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

def _apply_style() -> None:
    plt.rcParams.update({
        "font.family":       "serif",
        "font.size":         11,
        "axes.labelsize":    12,
        "axes.titlesize":    13,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.25,
        "grid.linestyle":    "--",
        "legend.fontsize":   10,
        "legend.frameon":    False,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "figure.dpi":        100,    # screen preview
        "savefig.dpi":       300,    # publication quality
        "savefig.bbox":      "tight",
        "savefig.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def _per_seed(
    conn: sqlite3.Connection,
    where_extra: str,
    group_col: str,
    metric: str,
) -> Dict[Tuple, Dict[str, List[float]]]:
    """
    Aggregate `metric` per seed, then index by (group_value, agent).

    Returns a nested dict: { group_value : { agent : [mean_per_seed, ...] } }
    where each list has one value per seed for that (group, agent).
    """
    rows = conn.execute(f"""
        SELECT
            {group_col} AS grp,
            e.agent     AS agent,
            e.seed      AS seed,
            AVG(ep.{metric}) AS run_mean
        FROM   experiments e
        JOIN   episodes    ep USING (run_id)
        WHERE  e.status = 'completed'
          AND  {where_extra}
        GROUP  BY {group_col}, e.agent, e.seed
        ORDER  BY {group_col}, e.agent, e.seed
    """).fetchall()

    out: Dict[Tuple, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for grp, agent, _seed, run_mean in rows:
        out[grp][agent].append(float(run_mean))
    return out


def _read_tensorboard_scalars(event_dir: Path, tag: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read scalar values for a single tag from a TensorBoard event dir."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise ImportError("tensorboard is required to read training curves") from exc

    acc = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        available = acc.Tags()["scalars"]
        raise KeyError(f"Tag '{tag}' not found. Available: {available}")
    events = acc.Scalars(tag)
    steps  = np.array([e.step  for e in events])
    values = np.array([e.value for e in events])
    return steps, values


def _ema(values: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    smoothed = np.empty_like(values, dtype=float)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = alpha * values[i] + (1.0 - alpha) * smoothed[i - 1]
    return smoothed


# ---------------------------------------------------------------------------
# Figure: grouped bar chart helper
# ---------------------------------------------------------------------------

def _grouped_bars(
    ax,
    groups:    List,
    data:      Dict,
    ylabel:    str,
    xlabel:    str,
    group_fmt: str = "{}",
) -> None:
    """
    Generic grouped bar chart for (group x agent) data.

    `data[group][agent]` is a list of per-seed means; bar = mean across seeds,
    error bar = standard deviation across seeds.
    """
    n_groups = len(groups)
    n_agents = len(AGENT_ORDER)
    x = np.arange(n_groups)
    width = 0.8 / n_agents

    for i, agent in enumerate(AGENT_ORDER):
        means = []
        stds  = []
        for g in groups:
            vals = data.get(g, {}).get(agent, [])
            means.append(np.mean(vals) if vals else 0.0)
            stds.append (np.std (vals) if len(vals) > 1 else 0.0)
        offset = (i - (n_agents - 1) / 2) * width
        ax.bar(
            x + offset, means, width,
            yerr=stds,
            label=AGENT_LABELS[agent],
            color=AGENT_COLORS[agent],
            edgecolor="black", linewidth=0.4,
            error_kw={"ecolor": "black", "lw": 0.8, "capsize": 3},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([group_fmt.format(g) for g in groups])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(loc="best")


def _save(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.png"
    fig.savefig(out)
    print(f"  wrote {out}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# F1 — Scaling reward
# ---------------------------------------------------------------------------

def fig_scaling_reward(conn: sqlite3.Connection) -> None:
    data = _per_seed(
        conn,
        where_extra="json_extract(e.hyperparameters, '$.experiment') = 'scaling'",
        group_col="e.n_agvs",
        metric="total_reward",
    )
    groups = sorted(data.keys())

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _grouped_bars(
        ax, groups, data,
        ylabel="Recompensa media por episodio",
        xlabel="Tamaño de flota (n_agvs)",
    )
    ax.set_title("Escalabilidad — Recompensa media por agente y tamaño de flota")
    _save(fig, "exp2_scaling_reward")


# ---------------------------------------------------------------------------
# F2 — Scaling collisions
# ---------------------------------------------------------------------------

def fig_scaling_collisions(conn: sqlite3.Connection) -> None:
    data = _per_seed(
        conn,
        where_extra="json_extract(e.hyperparameters, '$.experiment') = 'scaling'",
        group_col="e.n_agvs",
        metric="collisions",
    )
    groups = sorted(data.keys())

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for agent in AGENT_ORDER:
        means = [np.mean(data.get(g, {}).get(agent, [0.0])) for g in groups]
        stds  = [np.std (data.get(g, {}).get(agent, [0.0])) if len(data.get(g, {}).get(agent, [])) > 1 else 0.0
                 for g in groups]
        ax.errorbar(
            groups, means, yerr=stds,
            label=AGENT_LABELS[agent],
            color=AGENT_COLORS[agent],
            marker="o", lw=1.8, markersize=6, capsize=3,
        )
    ax.set_xlabel("Tamaño de flota (n_agvs)")
    ax.set_ylabel("Colisiones medias por episodio")
    ax.set_title("Escalabilidad — Colisiones medias por agente")
    ax.set_xticks(groups)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    _save(fig, "exp2_scaling_collisions")


# ---------------------------------------------------------------------------
# F3 — Robustness reward
# ---------------------------------------------------------------------------

def fig_robustness_reward(conn: sqlite3.Connection) -> None:
    data = _per_seed(
        conn,
        where_extra="json_extract(e.hyperparameters, '$.experiment') = 'robustness'",
        group_col="json_extract(e.hyperparameters, '$.eval_load_level')",
        metric="total_reward",
    )
    # Canonical order rather than alphabetical
    groups = [g for g in ["low", "medium", "high"] if g in data]
    group_labels_es = {"low": "Baja", "medium": "Media (train)", "high": "Alta"}

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    _grouped_bars(
        ax, groups, data,
        ylabel="Recompensa media por episodio",
        xlabel="Nivel de carga (task_arrival_rate)",
        group_fmt="{}",
    )
    ax.set_xticklabels([group_labels_es[g] for g in groups])
    ax.set_title("Robustez zero-shot — Recompensa media por agente y carga")
    _save(fig, "exp3_robustness_reward")


# ---------------------------------------------------------------------------
# F4 — Training curve of the winning combo
# ---------------------------------------------------------------------------

def fig_training_curve() -> None:
    if not WINNING_TB.exists():
        print(f"  [skip] TB dir not found: {WINNING_TB}")
        return

    try:
        steps, values = _read_tensorboard_scalars(WINNING_TB, "rollout/ep_rew_mean")
    except KeyError as exc:
        print(f"  [skip] {exc}")
        return

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(steps, values, color=AGENT_COLORS["ppo"], alpha=0.25, lw=1.0,
            label="Episodio (sin suavizar)")
    ax.plot(steps, _ema(values, alpha=0.1), color=AGENT_COLORS["ppo"], lw=2.0,
            label="Media móvil exponencial (α=0.1)")
    ax.set_xlabel("Pasos de entrenamiento (timesteps)")
    ax.set_ylabel("Recompensa media por episodio (rollout)")
    ax.set_title("Curva de entrenamiento — combo ganador "
                 "(lr=1e-3, ent_coef=0.01, n_steps=1024)")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.legend(loc="lower right")
    _save(fig, "exp1_training_curve")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    _apply_style()

    if not DB_PATH.exists():
        print(f"DB not found: {DB_PATH}")
        sys.exit(1)

    conn = sqlite3.connect(str(DB_PATH))
    try:
        print("Generating scaling reward figure...")
        fig_scaling_reward(conn)
        print("Generating scaling collisions figure...")
        fig_scaling_collisions(conn)
        print("Generating robustness reward figure...")
        fig_robustness_reward(conn)
    finally:
        conn.close()

    print("Generating training curve figure...")
    fig_training_curve()
    print("Done.")


if __name__ == "__main__":
    main()
