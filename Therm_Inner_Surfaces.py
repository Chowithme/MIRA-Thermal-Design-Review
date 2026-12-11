"""Thermal-network solvers for the spacecraft inner surfaces.

The original conductance-only solver is retained as
``solve_spacecraft_network``. Use ``solve_spacecraft_network_with_radiosity``
for the all-surface radiosity balance.
"""

from __future__ import annotations

import numpy as np

from Radiative_Heat_Transfer import solve_steady_state_with_radiosity
from surfaces import inner_surfaces  # compatibility export for older imports
from thermal_inputs import build_coupled_conductance_matrix, select_heat_load


def back_side_coupling(outer_surfaces, inner_surfaces, temperatures):
    """Return total connected conductance and weighted host K for each outer node."""
    names, links = build_coupled_conductance_matrix({**outer_surfaces, **inner_surfaces})
    values = np.array([temperatures[name] for name in names])
    result = {}
    for index, name in enumerate(names):
        if name in outer_surfaces:
            row = links[index]
            total = float(row.sum())
            result[name] = (total, float(row @ values / total) if total else None)
    return result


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
            heat_input[i] += select_heat_load(results[name], case)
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
    else:
        raise RuntimeError(f"Steady thermal network did not converge after {max_iter} iterations.")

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

