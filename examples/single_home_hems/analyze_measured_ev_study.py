"""Plot the measured EV MVP study and compile controller metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASES = {
    "Baseline": "study_earlylife_baseline",
    "Charge heuristic": "study_earlylife_charge_heuristic",
    "V2H heuristic": "study_earlylife_v2h_heuristic",
    "Deterministic MILP": "study_earlylife_deterministic_milp",
    "Scenario MILP": "study_earlylife_scenario_milp",
    "Deterministic CVX": "study_earlylife_deterministic_cvx",
    "Scenario CVX": "study_earlylife_scenario_cvx",
    "Oracle MILP": "study_earlylife_oracle_milp",
    "Oracle CVX": "study_earlylife_oracle_cvx",
}
COLORS = {
    "Baseline": "#4C78A8",
    "Charge heuristic": "#F58518",
    "V2H heuristic": "#54A24B",
    "Oracle MILP": "#B279A2",
    "Deterministic MILP": "#E45756",
    "Scenario MILP": "#72B7B2",
    "Deterministic CVX": "#FF9DA6",
    "Scenario CVX": "#9D755D",
    "Oracle CVX": "#BAB0AC",
}
EV = "EV_01A"
PRICE = "electricity_price_usd_per_kwh"


def parser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-root", type=Path, default=here / "outputs")
    p.add_argument("--output-directory", type=Path,
                   default=here / "outputs" / "study_comparison")
    p.add_argument("--dpi", type=int, default=180)
    p.add_argument("--case-prefix", default="study_earlylife")
    p.add_argument("--exclude-cvx", action="store_true")
    return p


def load_case(folder: Path) -> tuple[pd.DataFrame, dict]:
    result_file, metric_file = folder / "minute_results.csv", folder / "scored_metrics.json"
    if not result_file.exists() or not metric_file.exists():
        raise FileNotFoundError(f"Incomplete study output: {folder}")
    frame = pd.read_csv(result_file, parse_dates=["timestamp"])
    frame = frame.loc[frame["phase"].eq("evaluation")].set_index("timestamp").sort_index()
    with metric_file.open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    if not metrics.get("complete_scored_week") or len(frame) != 7 * 24 * 60:
        raise ValueError(f"{folder.name} does not contain a complete scored week")
    return frame, metrics


def format_time_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%m/%d"))
    ax.grid(True, alpha=0.25)


def shade_modes(ax, frame: pd.DataFrame) -> None:
    power = frame[f"{EV} Electric Power (kW)"].to_numpy()
    state = np.where(power > 1e-6, 1, np.where(power < -1e-6, -1, 0))
    edges = np.flatnonzero(np.r_[True, state[1:] != state[:-1], True])
    step = pd.Timedelta(minutes=1)
    labels_used: set[int] = set()
    for left, right in zip(edges[:-1], edges[1:]):
        mode = state[left]
        if mode == 0:
            continue
        label = ("Charging mode" if mode == 1 else "Discharging mode") if mode not in labels_used else None
        color = "#4C78A8" if mode == 1 else "#E45756"
        ax.axvspan(frame.index[left], frame.index[right - 1] + step,
                   color=color, alpha=0.12, linewidth=0, label=label)
        labels_used.add(mode)


def controller_figure(name: str, frame: pd.DataFrame, destination: Path, dpi: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2, 1]})

    price_ax = axes[0]
    price_ax.step(frame.index, frame[PRICE], where="post", color="#222222", label="Price")
    price_ax.set_ylabel("Price ($/kWh)")
    available_ax = price_ax.twinx()
    available = frame[f"{EV} Parked"].astype(float)
    available_ax.fill_between(frame.index, 0, available, step="post", color="#72B7B2", alpha=0.25)
    available_ax.set_ylabel("Available")
    available_ax.set_ylim(-0.05, 1.05)
    available_ax.set_yticks([0, 1], ["Away", "Home"])
    price_ax.set_title(f"{name}: scored week")
    price_ax.grid(True, alpha=0.25)

    load_ax = axes[1]
    shade_modes(load_ax, frame)
    load_ax.plot(frame.index, frame["grid_power_kw"], color="#222222", lw=0.8,
                 label="Whole-home grid power")
    load_ax.plot(frame.index, frame["hub_non_ev_kw"], color="#F2CF5B", lw=0.8,
                 label="Backed-up non-EV load")
    load_ax.plot(frame.index, frame[f"{EV} Electric Power (kW)"], color="#4C78A8", lw=0.8,
                 label="Simulated EV power")
    load_ax.axhline(0, color="0.4", lw=0.6)
    load_ax.set_ylabel("Power (kW)")
    load_ax.legend(loc="upper right", ncol=2, fontsize=8)
    load_ax.grid(True, alpha=0.25)

    soc_ax = axes[2]
    soc_ax.plot(frame.index, 100 * frame[f"{EV} End SOC (-)"], color=COLORS[name], lw=1.0)
    soc_ax.axhline(35, color="#E45756", ls="--", lw=0.8, label="35% lower threshold")
    soc_ax.axhline(80, color="#54A24B", ls="--", lw=0.8, label="80% upper threshold")
    soc_ax.set_ylabel("SOC (%)")
    soc_ax.set_ylim(0, 100)
    soc_ax.legend(loc="upper right", fontsize=8)
    format_time_axis(soc_ax)
    fig.tight_layout()
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def comparison_figure(data: dict[str, pd.DataFrame], destination: Path, dpi: int) -> None:
    reference = next(iter(data.values()))
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2]})
    axes[0].step(reference.index, reference[PRICE], where="post", color="#222222", label="Price")
    axes[0].set_ylabel("Price ($/kWh)")
    availability_ax = axes[0].twinx()
    availability_ax.fill_between(reference.index, 0, reference[f"{EV} Parked"].astype(float),
                                 step="post", color="#72B7B2", alpha=0.25)
    availability_ax.set_ylim(-0.05, 1.05)
    availability_ax.set_yticks([0, 1], ["Away", "Home"])
    availability_ax.set_ylabel("Available")
    axes[0].set_title("Common price, realized availability, and controller SOC trajectories")
    axes[0].grid(True, alpha=0.25)
    for name, frame in data.items():
        axes[1].plot(frame.index, 100 * frame[f"{EV} End SOC (-)"],
                     color=COLORS[name], lw=1.0, label=name)
    axes[1].axhline(35, color="0.35", ls="--", lw=0.7)
    axes[1].axhline(80, color="0.35", ls="--", lw=0.7)
    axes[1].set_ylabel("SOC (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="upper right", ncol=2)
    format_time_axis(axes[1])
    fig.tight_layout()
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def add_comparative_metrics(name: str, folder: Path, frame: pd.DataFrame, metrics: dict) -> dict:
    result = dict(metrics)
    with (folder / "settings.json").open(encoding="utf-8") as stream:
        settings = json.load(stream)
    interval = frame["grid_power_kw"].resample("15min").mean()
    on_peak = ((interval.index.hour >= 6) & (interval.index.hour < 8)) | \
              ((interval.index.hour >= 17) & (interval.index.hour < 21))
    daily_any = interval.groupby(interval.index.date).max()
    daily_peak = interval.loc[on_peak].groupby(interval.loc[on_peak].index.date).max()
    mean_price = float(frame[PRICE].mean())
    terminal_adjustment = -float(result["chemical_energy_change_kwh"]) * mean_price
    degradation = float(result["reference_degradation_cost_usd"])
    result.update(
        controller=name,
        terminal_energy_value_adjustment_usd=terminal_adjustment,
        net_adjusted_cost_usd=float(result["electricity_cost_usd"]) + terminal_adjustment + degradation,
        average_daily_on_peak_max_kw=float(daily_peak.mean()),
        maximum_daily_on_peak_max_kw=float(daily_peak.max()),
        average_daily_anytime_max_kw=float(daily_any.mean()),
        maximum_daily_anytime_max_kw=float(daily_any.max()),
        minimum_preceding_history_days_required=settings["minimum_preceding_history_days_required"],
        preceding_history_days_used=settings["preceding_history_days_used"],
    )
    history = folder / "solve_history.csv"
    if history.exists():
        solves = pd.read_csv(history)
        result["average_solve_seconds"] = float(solves["solve_seconds"].mean())
        timestamps = pd.to_datetime(solves["timestamp"])
        scored = solves.loc[
            (timestamps >= pd.Timestamp(metrics["evaluation_start"]))
            & (timestamps < pd.Timestamp(metrics["evaluation_end_exclusive"]))
        ].copy()
    else:
        result["average_solve_seconds"] = 0.0
        scored = pd.DataFrame()
    seconds = (pd.to_numeric(scored["solve_seconds"], errors="raise")
               if "solve_seconds" in scored else pd.Series(dtype=float))
    iterations = (pd.to_numeric(scored["rainflow_iterations"], errors="coerce").fillna(0)
                  if "rainflow_iterations" in scored else pd.Series(0., index=scored.index))
    result.update(
        scored_optimization_solve_count=int(len(scored)),
        scored_total_solve_seconds=float(seconds.sum()),
        scored_average_solve_seconds=float(seconds.mean()) if len(seconds) else 0.0,
        scored_median_solve_seconds=float(seconds.median()) if len(seconds) else 0.0,
        scored_p95_solve_seconds=float(seconds.quantile(.95)) if len(seconds) else 0.0,
        scored_maximum_solve_seconds=float(seconds.max()) if len(seconds) else 0.0,
        scored_total_degradation_loop_iterations=int(iterations.sum()),
        scored_average_degradation_loop_iterations=(
            float(iterations.mean()) if len(iterations) else 0.0),
        scored_maximum_degradation_loop_iterations=(
            int(iterations.max()) if len(iterations) else 0),
        scored_degradation_loop_solve_count=int(iterations.gt(0).sum()),
    )
    if "successful" in scored:
        successful = scored["successful"].astype(str).str.lower().eq("true")
        result["scored_successful_solve_count"] = int(successful.sum())
    else:
        result["scored_successful_solve_count"] = 0
    if "fallback" in scored:
        fallback = scored["fallback"].astype(str).str.lower().eq("true")
        result["scored_fallback_solve_count"] = int(fallback.sum())
    else:
        result["scored_fallback_solve_count"] = 0
    return result


def main() -> None:
    args = parser().parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    data, rows = {}, []
    cases = {name: directory.replace("study_earlylife", args.case_prefix, 1)
             for name, directory in CASES.items()
             if not (args.exclude_cvx and directory.endswith("_cvx"))}
    for name, directory in cases.items():
        folder = args.study_root / directory
        frame, metrics = load_case(folder)
        data[name] = frame
        controller_figure(name, frame,
                          args.output_directory / f"{directory}_trajectories.png", args.dpi)
        rows.append(add_comparative_metrics(name, folder, frame, metrics))

    reference = next(iter(data.values()))
    for name, frame in data.items():
        if not reference.index.equals(frame.index) or not np.allclose(reference[PRICE], frame[PRICE]) or \
                not np.array_equal(reference[f"{EV} Parked"], frame[f"{EV} Parked"]):
            raise ValueError(f"Price or realized availability differs for {name}")
    comparison_figure(data, args.output_directory / "all_controllers_soc_comparison.png", args.dpi)

    table = pd.DataFrame(rows).set_index("controller")
    table.to_csv(args.output_directory / "comparative_metrics_all.csv")
    selected = [
        "average_solve_seconds", "scored_optimization_solve_count",
        "scored_total_solve_seconds", "scored_average_solve_seconds",
        "scored_p95_solve_seconds", "scored_maximum_solve_seconds",
        "scored_total_degradation_loop_iterations",
        "scored_average_degradation_loop_iterations",
        "scored_maximum_degradation_loop_iterations",
        "scored_successful_solve_count", "scored_fallback_solve_count",
        "minimum_preceding_history_days_required",
        "preceding_history_days_used", "electricity_cost_usd", "terminal_energy_value_adjustment_usd",
        "reference_degradation_cost_usd", "net_adjusted_cost_usd",
        "average_daily_on_peak_max_kw", "maximum_daily_on_peak_max_kw",
        "average_daily_anytime_max_kw", "maximum_daily_anytime_max_kw",
        "charging_sessions_per_day", "discharging_sessions_per_day",
        "grid_effective_full_cycles_per_day", "total_effective_full_cycles_per_day",
        "soh_loss_fraction", "departure_energy_shortfall_kwh",
        "comfort_below_min_hours_end_state",
        "comfort_low_soc_fraction_hours_end_state",
        "comfort_energy_shortfall_kwh_hours_end_state",
        "maximum_comfort_energy_shortfall_kwh_end_state",
    ]
    table[selected].to_csv(args.output_directory / "comparative_metrics_summary.csv")
    print(f"Wrote figures and metrics to {args.output_directory}")


if __name__ == "__main__":
    main()
