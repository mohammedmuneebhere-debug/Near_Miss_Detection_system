from __future__ import annotations

from typing import Any


def compute_cycles(timeline: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute simple signal-cycle metrics from timeline transitions.
    """
    transitions: list[dict[str, Any]] = []
    if not timeline:
        return {
            "total_cycles": 0,
            "avg_cycle_duration_sec": 0.0,
            "min_cycle_duration_sec": 0.0,
            "max_cycle_duration_sec": 0.0,
            "transitions": transitions,
        }

    current_state = timeline[0]["state"]
    state_start = float(timeline[0]["time_sec"])
    cycle_durations: list[float] = []

    for point in timeline[1:]:
        next_state = point["state"]
        t = float(point["time_sec"])
        if next_state != current_state:
            duration = max(t - state_start, 0.0)
            transitions.append(
                {
                    "from_state": current_state,
                    "to_state": next_state,
                    "at_sec": round(t, 3),
                    "duration_sec": round(duration, 3),
                }
            )
            # A cycle boundary is interpreted as red->green.
            if current_state == "red" and next_state == "green":
                cycle_durations.append(duration)
            current_state = next_state
            state_start = t

    if not cycle_durations:
        return {
            "total_cycles": 0,
            "avg_cycle_duration_sec": 0.0,
            "min_cycle_duration_sec": 0.0,
            "max_cycle_duration_sec": 0.0,
            "transitions": transitions,
        }

    return {
        "total_cycles": len(cycle_durations),
        "avg_cycle_duration_sec": round(sum(cycle_durations) / len(cycle_durations), 3),
        "min_cycle_duration_sec": round(min(cycle_durations), 3),
        "max_cycle_duration_sec": round(max(cycle_durations), 3),
        "transitions": transitions,
    }
