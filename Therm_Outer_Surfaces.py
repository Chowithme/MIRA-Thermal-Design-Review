"""
Therm_Outer_Surfaces.py
-----------------------
2D steady-state temperature distribution across each outer surface.

Data flow (this is the end of the chain)
----------------------------------------
    Orbit_Therm_Env.design_loads(case)      -> absorbed W per surface  -> q_env = W / area
    Therm_Inner_Surfaces.solve_...network   -> temperatures of everything behind the skin
    Therm_Inner_Surfaces.back_side_coupling -> (G, T_back) for each outer surface
    this file                               -> 2D grid per outer surface, hot and cold case

Run this file directly (python Therm_Outer_Surfaces.py) to execute the whole pipeline.
"""
import warnings

import numpy as np

from surfaces import surfaces
from Orbit_Therm_Env import design_loads
from Therm_Inner_Surfaces import solve_spacecraft_network, back_side_coupling, inner_surfaces


def _to_flat_array(val, Ny: int, Nx: int, name: str) -> np.ndarray:
    """Convert a scalar, 1D vector (Nx*Ny,), or 2D matrix (Ny, Nx) to a 1D array."""
    arr = np.asarray(val, dtype=float)
    N = Nx * Ny
    if arr.ndim == 0:
        return np.full(N, float(arr))
    if arr.shape == (N,):
        return arr.copy()
    if arr.shape == (Ny, Nx):
        return arr.ravel()
    raise ValueError(
        f"'{name}' must be a scalar, shape ({N},), or shape ({Ny}, {Nx}); got {arr.shape}."
    )


def solve_surface_temperature(
    surface_name: str,
    surfaces: dict,
    Q_env,
    T_back=None,
    Nx: int = 14,
    Ny: int = 13,
    T_inf: float = 3.0,
    T_init: float = 300.0,
    q_env_is_absorbed: bool = False,
    radiating_edges: tuple = ("left", "right"),
    max_iter: int = 100,
    tol: float = 1e-6,
    hc: float | None = None,
) -> np.ndarray:
    """
    Solve steady-state 2D temperature distribution on a spacecraft surface.

    Parameters
    ----------
    surface_name : str
        Key in `surfaces` dictionary.
    surfaces : dict
        Mapping of surface names to property dicts. Expected keys:
        - 'k': thermal conductivity (W/m*K)
        - 'thickness' (or 'L'): plate thickness (m)
        - 'alpha' (or 'alpha_s'): solar/environmental absorptivity
        - 'epsilon' (or 'eps_1'): front IR emissivity
        - 'Lx', 'Ly': dimensions (m), OR 'area' (m^2, assumes square if Lx/Ly omitted)
        Optional keys:
        - 'eps_edge': edge IR emissivity (defaults to 'epsilon')
        - 'hc': back-face contact conductance (W/m^2*K, defaults to 0.0)
    Q_env : float or array-like
        Environmental heat flux (W/m^2) as a scalar, 1D vector (Nx*Ny,), or 2D (Ny, Nx).
    T_back : float, array-like, or None
        Temperature (K) of the surface behind this plate (scalar, 1D, or 2D).
        If None or hc == 0, back-face conduction is disabled.
    Nx, Ny : int
        Number of grid nodes in x and y.
    T_inf : float
        Deep-space sink temperature (K).
    T_init : float
        Initial temperature guess (K).
    q_env_is_absorbed : bool
        If False (default), multiplies `Q_env` by `alpha`. Set True if `Q_env`
        already represents absorbed heat flux (as design_loads()/area does).
    radiating_edges : tuple of str
        Subset of ("left", "right", "bottom", "top") that radiate to space.
        Remaining edges are treated as adiabatic.
    max_iter : int
        Maximum Newton/Picard iterations.
    tol : float
        Convergence tolerance on max nodal temperature change (K).
    hc : float or None
        Back-face conductance override (W/m^2*K). None -> use surfaces[...]['hc'].

    Returns
    -------
    np.ndarray
        2D temperature grid of shape (Ny, Nx) in Kelvin.
    """
    props = surfaces[surface_name]
    sigma = 5.670374e-8

    # Extract properties with common key fallbacks
    k = props["k"]
    thickness = props.get("thickness", props.get("L"))
    alpha = props.get("alpha", props.get("alpha_s"))
    eps_front = props.get("epsilon", props.get("eps_1"))
    eps_edge = props.get("eps_edge", eps_front)
    if T_back is None:
        hc = 0.0
    elif hc is None:
        hc = props.get("hc", 0.0)

    # Resolve dimensions from Lx/Ly or area
    if "Lx" in props and "Ly" in props:
        Lx, Ly = props["Lx"], props["Ly"]
    elif "area" in props:
        side = np.sqrt(props["area"])
        Lx, Ly = side, side
    else:
        raise KeyError("Surface dict must contain ('Lx', 'Ly') or 'area'.")

    dx = Lx / (Nx - 1) if Nx > 1 else Lx
    dy = Ly / (Ny - 1) if Ny > 1 else Ly
    Cx = (k * thickness) / (dx**2) if Nx > 1 else 0.0
    Cy = (k * thickness) / (dy**2) if Ny > 1 else 0.0

    N = Nx * Ny
    q_env_flat = _to_flat_array(Q_env, Ny, Nx, "Q_env")
    q_absorbed = q_env_flat if q_env_is_absorbed else alpha * q_env_flat
    t_back_flat = (
        _to_flat_array(T_back, Ny, Nx, "T_back")
        if T_back is not None
        else np.zeros(N)
    )

    T = np.full(N, T_init, dtype=float)

    converged = False
    for _ in range(max_iter):
        A = np.zeros((N, N))
        b = np.zeros(N)

        for j in range(Ny):
            for i in range(Nx):
                p = j * Nx + i

                # Effective emissivity including any radiating boundary edges
                eps_eff = eps_front
                if i == 0 and "left" in radiating_edges:
                    eps_eff += (2.0 * thickness / dx) * eps_edge
                if i == Nx - 1 and "right" in radiating_edges:
                    eps_eff += (2.0 * thickness / dx) * eps_edge
                if j == 0 and "bottom" in radiating_edges:
                    eps_eff += (2.0 * thickness / dy) * eps_edge
                if j == Ny - 1 and "top" in radiating_edges:
                    eps_eff += (2.0 * thickness / dy) * eps_edge

                A[p, p] = (
                    2.0 * Cx
                    + 2.0 * Cy
                    + hc
                    + 4.0 * eps_eff * sigma * (T[p] ** 3)
                )
                b[p] = (
                    q_absorbed[p]
                    + hc * t_back_flat[p]
                    + eps_eff * sigma * (3.0 * (T[p] ** 4) + T_inf**4)
                )

                # X-neighbors
                if i > 0:
                    w_left = 2.0 if i == Nx - 1 else 1.0
                    A[p, p - 1] = -w_left * Cx
                if i < Nx - 1:
                    w_right = 2.0 if i == 0 else 1.0
                    A[p, p + 1] = -w_right * Cx

                # Y-neighbors
                if j > 0:
                    w_down = 2.0 if j == Ny - 1 else 1.0
                    A[p, p - Nx] = -w_down * Cy
                if j < Ny - 1:
                    w_up = 2.0 if j == 0 else 1.0
                    A[p, p + Nx] = -w_up * Cy

        T_new = np.linalg.solve(A, b)
        max_diff = np.max(np.abs(T_new - T))
        T = T_new
        if max_diff < tol:
            converged = True
            break
    if not converged:
        warnings.warn(f"2D solve for '{surface_name}' did not converge in {max_iter} iterations")

    return T.reshape((Ny, Nx))


# =====================================================================
# THE HAND-OFF: environment loads + network temperatures -> 2D grids
# =====================================================================
def solve_all_outer_surfaces(case: str, day=None, Nx: int = 14, Ny: int = 13, **env_kwargs):
    """
    Run the whole chain for one design case ("hot" or "cold").

    1. design_loads(case)            absorbed W per surface (already includes alpha)
    2. solve_spacecraft_network      lumped temperatures of every node
    3. back_side_coupling            conductance and temperature behind each outer surface
    4. solve_surface_temperature     2D grid for each outer surface

    Back-face coupling is taken from the network so the 2D plate and the lumped node lose
    the same heat through their back side:  hc_eff = (sum of linked G, W/K) / area, and
    T_back = conductance-weighted mean of the linked nodes. A surface with no links gets an
    adiabatic back face. The 'hc' values in surfaces.py are therefore NOT used here.

    Returns (grids, T_network, loads):
        grids     {outer_name: (Ny, Nx) array, K}
        T_network {node_name: K} for outer and inner nodes
        loads     {outer_name: W}
    """
    loads = design_loads(case, day=day, **env_kwargs)
    T_net = solve_spacecraft_network(surfaces, inner_surfaces, loads, case=case)
    coupling = back_side_coupling(surfaces, inner_surfaces, T_net)

    grids = {}
    for name, props in surfaces.items():
        area = props["area"]
        g_back, t_back = coupling[name]
        grids[name] = solve_surface_temperature(
            name,
            surfaces,
            Q_env=loads[name] / area,   # absorbed flux, W/m^2
            T_back=t_back,
            hc=g_back / area if t_back is not None else 0.0,
            Nx=Nx,
            Ny=Ny,
            q_env_is_absorbed=True,     # loads already include absorptivity
        )
    return grids, T_net, loads


def plot_surface_temperature(
    T_grid: np.ndarray,
    surface_name: str,
    surfaces: dict,
    cmap: str = "autumn",
    fontsize: int = 6,
    annotate: bool = True,
    title: str | None = None,
    show: bool = True,
):
    """
    Plot a 2D temperature distribution scaled to the physical area of the surface
    with each temperature value centered in its grid cell.
    """
    props = surfaces[surface_name]
    if "Lx" in props and "Ly" in props:
        Lx, Ly = props["Lx"], props["Ly"]
    elif "area" in props:
        side = np.sqrt(props["area"])
        Lx, Ly = side, side
    else:
        raise KeyError("Surface dict must contain ('Lx', 'Ly') or 'area'.")

    Ny, Nx = T_grid.shape
    dx_cell = Lx / Nx
    dy_cell = Ly / Ny

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    im = ax.imshow(
        T_grid,
        cmap=cmap,
        origin="lower",
        extent=[0, Lx, 0, Ly],
        aspect="equal",
    )

    if annotate:
        for i in range(Ny):
            for j in range(Nx):
                x_center = (j + 0.5) * dx_cell
                y_center = (i + 0.5) * dy_cell
                ax.annotate(
                    f"{T_grid[i, j]:.2f}",
                    xy=(x_center, y_center),
                    ha="center",
                    va="center",
                    color="black",
                    fontweight="bold",
                    fontsize=fontsize,
                )

    fig.colorbar(im, ax=ax, label="Temperature (K)")
    ax.set_xlabel("Length (m)")
    ax.set_ylabel("Width (m)")
    ax.set_title(
        title or f"{surface_name} Temperature Distribution (Area: {Lx * Ly:.2f} m²)"
    )
    plt.tight_layout()
    if show:
        plt.show()
    return fig


if __name__ == "__main__":
    PLOT_SURFACE = "MLI +X"   # any key of surfaces.py
    PLOT_CASE = "hot"         # "hot" or "cold"
    DAY = None                # None = full-year extreme loads, or an int day of year

    all_grids = {}
    for case in ("hot", "cold"):
        grids, T_net, loads = solve_all_outer_surfaces(case, day=DAY)
        all_grids[case] = grids
        print(f"\n=== {case.upper()} case ===")
        print(f"{'Surface':45s} {'Load W':>8s} | {'Lumped K':>8s} | {'2D min':>7s} {'2D mean':>8s} {'2D max':>7s}")
        for name, grid in grids.items():
            print(
                f"{name:45s} {loads[name]:8.1f} | {T_net[name]:8.1f} | "
                f"{grid.min():7.1f} {grid.mean():8.1f} {grid.max():7.1f}"
            )

    plot_surface_temperature(
        all_grids[PLOT_CASE][PLOT_SURFACE],
        PLOT_SURFACE,
        surfaces,
        title=f"{PLOT_SURFACE} - {PLOT_CASE} case",
    )
