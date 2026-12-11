"""Shared adapters for the repaired steady-state team models."""

from collections.abc import Mapping

import numpy as np


def select_heat_load(entry, case):
    """Select a legacy extremum from a series or accept a preselected scalar W."""
    if case not in {"hot", "cold"}:
        raise ValueError("case must be 'hot' or 'cold'")
    values = np.asarray(entry["net"] if isinstance(entry, Mapping) else entry, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Absorbed environmental loads must be finite, nonnegative watts.")
    return float(values.max() if case == "hot" else values.min())


def build_coupled_conductance_matrix(
    all_surfaces: dict[str, dict],
) -> tuple[list[str], np.ndarray]:
    """Build a symmetric conductance matrix from explicit and mounted links."""
    names = list(all_surfaces)
    index = {name: i for i, name in enumerate(names)}
    conductance = np.zeros((len(names), len(names)), dtype=float)
    seen_pairs: set[tuple[str, str]] = set()

    def add_link(a: str, b: str, value: float) -> None:
        if a not in index or b not in index:
            raise KeyError(f"Unresolved thermal connection: {a!r} to {b!r}")
        if not np.isfinite(value) or value < 0.0 or a == b:
            raise ValueError(f"Invalid thermal connection: {a!r} to {b!r}, {value} W/K")
        if value == 0.0:
            return
        i, j = index[a], index[b]
        conductance[i, j] += value
        conductance[j, i] += value

    for name, props in all_surfaces.items():
        for target, value in props.get("connections", {}).items():
            pair = tuple(sorted((name, target)))
            if pair not in seen_pairs:
                add_link(name, target, float(value))
                seen_pairs.add(pair)

        mounted_to = props.get("mounted_to")
        if mounted_to:
            pair = tuple(sorted((name, mounted_to)))
            if pair not in seen_pairs:
                add_link(
                    name,
                    mounted_to,
                    float(props.get("hc", 0.0)) * float(props["area"]),
                )
                seen_pairs.add(pair)

    return names, conductance
