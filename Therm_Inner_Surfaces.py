"""Thermal-network solvers for the spacecraft inner surfaces.

The original conductance-only solver is retained as
``solve_spacecraft_network``. Use ``solve_spacecraft_network_with_radiosity``
for the all-surface radiosity balance.
"""

from __future__ import annotations

import numpy as np

from Radiative_Heat_Transfer import solve_steady_state_with_radiosity
from surfaces import inner_surfaces  # compatibility export for older imports


def build_coupled_conductance_matrix(
    all_surfaces: dict[str, dict],
) -> tuple[list[str], np.ndarray]:
    """Build a symmetric conductance matrix from explicit and mounted links."""
    names = list(all_surfaces)
    index = {name: i for i, name in enumerate(names)}
    conductance = np.zeros((len(names), len(names)), dtype=float)
    seen_pairs: set[tuple[str, str]] = set()

    def add_link(a: str, b: str, value: float) -> None:
        if a not in index or b not in index or value <= 0.0:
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
            if pair not in seen_pairs and mounted_to in index:
                add_link(
                    name,
                    mounted_to,
                    float(props.get("hc", 0.0)) * float(props["area"]),
                )
                seen_pairs.add(pair)

    return names, conductance


def solve_spacecraft_network(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    results: dict,
    case: str = "hot",
    t_inf: float = 3.0,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Solve the original conductance plus outer-to-space radiation model."""
    sigma = 5.670374419e-8
    all_surfaces = {**outer_surfaces, **inner_surfaces}
    names, conductance = build_coupled_conductance_matrix(all_surfaces)
    n = len(names)

    radiative_coeff = np.zeros(n, dtype=float)
    heat_input = np.zeros(n, dtype=float)
    for i, name in enumerate(names):
        props = all_surfaces[name]
        if name in outer_surfaces:
            radiative_coeff[i] = float(props["epsilon"]) * float(props["area"]) * sigma
            series = np.asarray(results[name]["net"], dtype=float)
            heat_input[i] += float(series.max() if case == "hot" else series.min())
        heat_input[i] += float(props.get("q_internal", 0.0))

    laplacian = np.diag(conductance.sum(axis=1)) - conductance
    temperatures = np.full(n, 290.0, dtype=float)
    for _ in range(max_iter):
        matrix = laplacian + np.diag(4.0 * radiative_coeff * temperatures**3)
        rhs = heat_input + radiative_coeff * (
            3.0 * temperatures**4 + t_inf**4
        )
        new_temperatures = np.linalg.solve(matrix, rhs)
        if np.max(np.abs(new_temperatures - temperatures)) < tol:
            temperatures = new_temperatures
            break
        temperatures = new_temperatures

    return dict(zip(names, temperatures))


def solve_spacecraft_network_with_radiosity(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    results: dict,
    **kwargs,
) -> dict:
    """Solve the all-surface gray-diffuse radiosity model.

    Returned balance fields include ``surface_balance_W``,
    ``max_abs_balance_W``, and ``total_balance_W``. Values near zero mean the
    surface or whole-spacecraft heat balance closes.
    """
    return solve_steady_state_with_radiosity(
        outer_surfaces,
        inner_surfaces,
        results,
        **kwargs,
    )


if __name__ == "__main__":
    print(
        "Import solve_spacecraft_network_with_radiosity and call it with "
        "outer_surfaces, inner_surfaces, and orbital results."
    )

