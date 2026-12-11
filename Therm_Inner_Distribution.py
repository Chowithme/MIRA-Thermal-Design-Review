"""
Therm_Inner_Distribution.py
---------------------------
2D steady-state temperature distribution across every INNER node (honeycomb walls and
components in Therm_Inner_Surfaces.inner_surfaces).

Everything is solved together as one coupled system:

  * In-plane conduction in each plate           (k * thickness)
  * Internal power ('q_internal') spread uniformly over each plate
  * Contact conduction to whatever it is mounted on ('mounted_to', or the explicit
    'connections' value in W/K if one is given - same rule as the lumped network)
        - mounted on an OUTER surface -> that surface's 2D grid from
          Therm_Outer_Surfaces is used as a fixed boundary temperature field
        - mounted on another inner node -> coupled to that node's 2D grid
  * Other explicit 'connections' (thermal straps, wall-to-wall joints):
        - wall-to-wall joints in EDGE_LINKS are applied along the shared edge
        - everything else is a lumped link between the two plates' mean temperatures
  * Radiation from each plate to the interior cavity (spacecraft interior) temperature

Link conductances (W/K) come from the same matrix the lumped network uses, so the two
models agree on the conduction paths.

Data flow
---------
    Therm_Outer_Surfaces.solve_all_outer_surfaces(case) -> outer 2D grids, lumped network T
    this file: solve_inner_distributions(outer_grids, T_cavity, ...) -> inner 2D grids
    this file: check_limits(...)                                      -> pass / fail vs T_min, T_max

Importing this module has no side effects.
"""
import warnings

import numpy as np

from surfaces import surfaces
from Therm_Inner_Surfaces import inner_surfaces, build_coupled_conductance_matrix
from Therm_Outer_Surfaces import solve_all_outer_surfaces, plot_surface_temperature

SIGMA = 5.670374e-8

# ---------------------------------------------------------------------
# Geometry assumptions you may want to edit
# ---------------------------------------------------------------------
# Wall-to-wall joints, applied along the shared edge instead of lumped.
#   (node_a, node_b): (edge_of_a, edge_of_b)   edge in {"left","right","bottom","top"}
# Assumes each wall's local x axis increases along its positive body axis and local y is the
# shared (body X) direction. Delete an entry to fall back to a lumped mean-to-mean link.
EDGE_LINKS = {
    ("Honeycomb +Y", "Honeycomb +Z (Front)"): ("right", "right"),
    ("Honeycomb +Y", "Honeycomb -Z (Back)"): ("left", "right"),
    ("Honeycomb -Y", "Honeycomb +Z (Front)"): ("right", "left"),
    ("Honeycomb -Y", "Honeycomb -Z (Back)"): ("left", "left"),
}

# Where a mounted component sits on its host: {(component, host): (x0, y0)} = lower-left
# corner of the footprint in the host's own (Lx, Ly) coordinates (m).
# Anything not listed is centred on the host (components are not given positions anywhere).
MOUNT_XY = {}


# =====================================================================
# Small geometry helpers
# =====================================================================
def _dims(props):
    if "Lx" in props and "Ly" in props:
        return props["Lx"], props["Ly"]
    side = np.sqrt(props["area"])
    return side, side


def _trap(n):
    w = np.ones(n)
    w[[0, -1]] = 0.5
    return w


def _area_fractions(Nx, Ny):
    """Fraction of a plate's area belonging to each node (trapezoid weights, sums to 1)."""
    return (np.outer(_trap(Ny), _trap(Nx)) / ((Nx - 1) * (Ny - 1))).ravel()


def _bilinear(Lx, Ly, Nx, Ny, x, y):
    """Bilinear interpolation weights [(local_index, weight), ...] at physical point (x, y)."""
    fx = np.clip(x / Lx, 0.0, 1.0) * (Nx - 1)
    fy = np.clip(y / Ly, 0.0, 1.0) * (Ny - 1)
    i0 = min(int(np.floor(fx)), Nx - 2)
    j0 = min(int(np.floor(fy)), Ny - 2)
    tx, ty = fx - i0, fy - j0
    return [
        (j0 * Nx + i0, (1 - tx) * (1 - ty)),
        (j0 * Nx + i0 + 1, tx * (1 - ty)),
        ((j0 + 1) * Nx + i0, (1 - tx) * ty),
        ((j0 + 1) * Nx + i0 + 1, tx * ty),
    ]


def _edge_nodes(edge, Nx, Ny):
    """Local node indices along an edge, position s in [0,1] along it, and line weights (sum 1)."""
    if edge in ("left", "right"):
        i = 0 if edge == "left" else Nx - 1
        idx, M = np.arange(Ny) * Nx + i, Ny
    elif edge in ("bottom", "top"):
        j = 0 if edge == "bottom" else Ny - 1
        idx, M = j * Nx + np.arange(Nx), Nx
    else:
        raise ValueError(f"edge must be left/right/bottom/top, got '{edge}'")
    return idx, np.arange(M) / (M - 1), _trap(M) / (M - 1)


def _edge_point(edge, s, Lx, Ly):
    return {"left": (0.0, s * Ly), "right": (Lx, s * Ly),
            "bottom": (s * Lx, 0.0), "top": (s * Lx, Ly)}[edge]


# =====================================================================
# The solver
# =====================================================================
def solve_inner_distributions(
    outer_grids: dict,
    T_cavity="auto",
    inner: dict | None = None,
    outer: dict | None = None,
    Nx: int = 11,
    Ny: int = 11,
    T_init: dict | None = None,
    edge_links: dict | None = None,
    mount_xy: dict | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
):
    """
    Solve the 2D temperature distribution of every inner node.

    Parameters
    ----------
    outer_grids : {outer_surface_name: (Ny, Nx) array in K}
        2D temperatures from Therm_Outer_Surfaces.solve_all_outer_surfaces (boundary field).
    T_cavity : float or "auto"
        Temperature (K) of the spacecraft interior that every plate radiates to.
        float  -> fixed interior temperature (net radiation to/from it is reported)
        "auto" -> self-consistent: the interior is a closed enclosure, so its temperature is
                  the emissivity*area-weighted T^4 mean of everything inside (zero net radiation).
    inner, outer : node dictionaries (default: inner_surfaces, surfaces)
        Optional per-node key 'rad_faces' (default 1) multiplies the radiating area
        (a box that radiates from several faces).
    Nx, Ny : grid nodes per inner plate (same for every plate).
    T_init : {node_name: K} starting guess (e.g. the lumped network result).
    edge_links, mount_xy : override EDGE_LINKS / MOUNT_XY.

    Returns
    -------
    dict with
        grids          {inner_name: (Ny, Nx) K}
        T_cavity       K (the value used, or the converged value for "auto")
        heat_to_outer  {outer_name: W}  heat flowing from the inner nodes into that outer surface
        q_internal     total internal power (W)
        q_rad_net      net radiation from inner nodes to the cavity (W; ~0 for "auto")
        residual       q_internal - sum(heat_to_outer) - q_rad_net  (should be ~0)
        iterations     Newton iterations used
    """
    inner = inner_surfaces if inner is None else inner
    outer = surfaces if outer is None else outer
    edge_links = EDGE_LINKS if edge_links is None else edge_links
    mount_xy = MOUNT_XY if mount_xy is None else mount_xy
    if Nx < 3 or Ny < 3:
        raise ValueError("Nx and Ny must be at least 3")

    names = list(inner)
    N1 = Nx * Ny
    off = {n: k * N1 for k, n in enumerate(names)}
    Ntot = N1 * len(names)

    K = np.zeros((Ntot, Ntot))   # conductance matrix (W/K)
    q_src = np.zeros(Ntot)       # internal power (W)
    q_bnd = np.zeros(Ntot)       # g * T_boundary terms (W)
    r = np.zeros(Ntot)           # sigma * eps * radiating area per node (W/K^4)
    frac = _area_fractions(Nx, Ny)

    geo = {}
    for n in names:
        p = inner[n]
        Lx, Ly = _dims(p)
        dx, dy = Lx / (Nx - 1), Ly / (Ny - 1)
        geo[n] = {"Lx": Lx, "Ly": Ly, "dx": dx, "dy": dy, "o": off[n]}
        o = off[n]
        kt = p["k"] * p["thickness"]

        # in-plane conduction as a conductance network (boundary nodes own half a cell)
        for j in range(Ny):
            for i in range(Nx):
                a = o + j * Nx + i
                if i < Nx - 1:
                    g = kt * dy * (0.5 if j in (0, Ny - 1) else 1.0) / dx
                    K[a, a] += g; K[a + 1, a + 1] += g; K[a, a + 1] -= g; K[a + 1, a] -= g
                if j < Ny - 1:
                    g = kt * dx * (0.5 if i in (0, Nx - 1) else 1.0) / dy
                    b = a + Nx
                    K[a, a] += g; K[b, b] += g; K[a, b] -= g; K[b, a] -= g

        q_src[o:o + N1] = p.get("q_internal", 0.0) * frac
        r[o:o + N1] = SIGMA * p["epsilon"] * p.get("rad_faces", 1.0) * Lx * Ly * frac

    # ---- helpers that need the arrays above --------------------------------
    outer_flows = []  # (outer_name, g, [(global_idx, w)], T_boundary) for heat bookkeeping

    def add_term(g, A, B, outer_name=None):
        """Link energy 0.5*g*(sum_A w T - B)^2, B = list of (idx, w) or a fixed temperature."""
        if isinstance(B, (int, float, np.floating)):
            ia = np.array([i for i, _ in A])
            wa = np.array([w for _, w in A])
            K[np.ix_(ia, ia)] += g * np.outer(wa, wa)
            q_bnd[ia] += g * wa * float(B)
            if outer_name is not None:
                outer_flows.append((outer_name, g, A, float(B)))
        else:
            idx = np.array([i for i, _ in A] + [i for i, _ in B])
            c = np.array([w for _, w in A] + [-w for _, w in B])
            K[np.ix_(idx, idx)] += g * np.outer(c, c)

    def host_sample(host, x, y):
        """Value (outer host) or weights (inner host) of the host field at physical point."""
        if host in outer:
            if host not in outer_grids:
                raise KeyError(f"No 2D grid supplied for outer surface '{host}'")
            grid = np.asarray(outer_grids[host], dtype=float)
            Ny_o, Nx_o = grid.shape
            Lx_o, Ly_o = _dims(outer[host])
            return sum(w * grid.ravel()[i] for i, w in _bilinear(Lx_o, Ly_o, Nx_o, Ny_o, x, y))
        gh = geo[host]
        return [(gh["o"] + i, w) for i, w in _bilinear(gh["Lx"], gh["Ly"], Nx, Ny, x, y)]

    def host_dims(host):
        return _dims(outer[host]) if host in outer else (geo[host]["Lx"], geo[host]["Ly"])

    def mean_of(node):
        """Plate-mean weights (inner) or plate-mean temperature (outer)."""
        if node in outer:
            grid = np.asarray(outer_grids[node], dtype=float)
            return float((_area_fractions(grid.shape[1], grid.shape[0]) * grid.ravel()).sum())
        return [(geo[node]["o"] + p, frac[p]) for p in range(N1)]

    # ---- all conduction links between nodes (same G the lumped network uses) ----
    all_nodes = {**outer, **inner}
    gnames, G = build_coupled_conductance_matrix(all_nodes)
    gidx = {n: i for i, n in enumerate(gnames)}

    for ia, a in enumerate(gnames):
        for b in gnames[ia + 1:]:
            g = G[ia, gidx[b]]
            if g <= 0 or (a in outer and b in outer):
                continue

            if inner.get(a, {}).get("mounted_to") == b:
                guest, host = a, b
            elif inner.get(b, {}).get("mounted_to") == a:
                guest, host = b, a
            else:
                guest = host = None

            if guest is not None:
                # --- contact patch: footprint of the guest laid on the host, centred unless told otherwise
                gg = geo[guest]
                Lx_h, Ly_h = host_dims(host)
                x0, y0 = mount_xy.get((guest, host), ((Lx_h - gg["Lx"]) / 2, (Ly_h - gg["Ly"]) / 2))
                for p in range(N1):
                    xh, yh = x0 + (p % Nx) * gg["dx"], y0 + (p // Nx) * gg["dy"]
                    add_term(g * frac[p], [(gg["o"] + p, 1.0)], host_sample(host, xh, yh),
                             outer_name=host if host in outer else None)
                continue

            spec = edge_links.get((a, b)) or (edge_links.get((b, a)) and edge_links[(b, a)][::-1])
            if spec and a in inner and b in inner:
                # --- joint along a shared edge
                ea, eb = spec
                idx_a, s, w = _edge_nodes(ea, Nx, Ny)
                for k in range(len(idx_a)):
                    xb, yb = _edge_point(eb, s[k], geo[b]["Lx"], geo[b]["Ly"])
                    add_term(g * w[k], [(geo[a]["o"] + int(idx_a[k]), 1.0)], host_sample(b, xb, yb))
                continue

            # --- lumped mean-to-mean link
            inner_n, other = (a, b) if a in inner else (b, a)   # inner node is always the 'A' side
            add_term(g, mean_of(inner_n), mean_of(other),
                     outer_name=other if other in outer else None)

    # ---- Newton iteration for the radiation terms ----------------------
    T = np.full(Ntot, 290.0)
    if T_init:
        for n in names:
            if n in T_init:
                T[off[n]:off[n] + N1] = T_init[n]
    auto = isinstance(T_cavity, str)
    if auto and T_cavity != "auto":
        raise ValueError("T_cavity must be a number (K) or 'auto'")

    def cavity_T4(Tv):
        return (r @ Tv**4) / r.sum() if auto else float(T_cavity) ** 4

    converged = False
    for it in range(1, max_iter + 1):
        Tc4 = cavity_T4(T)
        A = K + np.diag(4.0 * r * T**3)
        b = q_src + q_bnd + r * (3.0 * T**4 + Tc4)
        T_new = np.linalg.solve(A, b)
        done = np.max(np.abs(T_new - T)) < tol
        T = T_new
        if done:
            converged = True
            break
    if not converged:
        warnings.warn(f"Inner 2D solve did not converge in {max_iter} iterations")

    Tc4 = cavity_T4(T)
    heat_to_outer = {}
    for oname, g, A_list, T_b in outer_flows:
        heat_to_outer[oname] = heat_to_outer.get(oname, 0.0) + g * (sum(w * T[i] for i, w in A_list) - T_b)
    q_rad_net = float(r @ (T**4 - Tc4))
    q_int = float(q_src.sum())

    return {
        "grids": {n: T[off[n]:off[n] + N1].reshape(Ny, Nx) for n in names},
        "T_cavity": Tc4 ** 0.25,
        "heat_to_outer": heat_to_outer,
        "q_internal": q_int,
        "q_rad_net": q_rad_net,
        "residual": q_int - sum(heat_to_outer.values()) - q_rad_net,
        "iterations": it,
    }


# =====================================================================
# Limits check
# =====================================================================
def check_limits(res_cold: dict, res_hot: dict, limits: dict | None = None, inner: dict | None = None):
    """
    Compare the coldest point of each node (cold case) with its T_min and the hottest point
    (hot case) with its T_max.

    limits : {node_name: (T_min, T_max)}  (either may be None). Anything not listed falls back
             to 'T_min' / 'T_max' keys in the node's own dict. No limit -> no check.

    Returns a list of rows: name, T_cold_min, T_hot_max, T_min, T_max, margin_cold, margin_hot, status
    (margins in K, positive = OK).
    """
    inner = inner_surfaces if inner is None else inner
    limits = limits or {}
    rows = []
    for n, props in inner.items():
        lo, hi = limits.get(n, (None, None))
        lo = props.get("T_min") if lo is None else lo
        hi = props.get("T_max") if hi is None else hi
        t_cold = float(res_cold["grids"][n].min())
        t_hot = float(res_hot["grids"][n].max())
        m_lo = None if lo is None else t_cold - lo
        m_hi = None if hi is None else hi - t_hot
        if lo is None and hi is None:
            status = "no limits set"
        else:
            bad = []
            if m_lo is not None and m_lo < 0:
                bad.append("BELOW T_min")
            if m_hi is not None and m_hi < 0:
                bad.append("ABOVE T_max")
            status = " & ".join(bad) if bad else "OK"
        rows.append({"name": n, "T_cold_min": t_cold, "T_hot_max": t_hot, "T_min": lo, "T_max": hi,
                     "margin_cold": m_lo, "margin_hot": m_hi, "status": status})
    return rows


# =====================================================================
# Full chain
# =====================================================================
def solve_all_inner_surfaces(
    case: str,
    day=None,
    T_cavity="auto",
    Nx: int = 11,
    Ny: int = 11,
    Nx_outer: int = 14,
    Ny_outer: int = 13,
    **env_kwargs,
):
    """
    Whole chain for one design case ("hot" or "cold"):
    environment loads -> lumped network -> outer 2D grids -> inner 2D grids.

    T_cavity : float, "auto", or {"hot": ..., "cold": ...} to use a different interior
               temperature per case.
    Returns the solve_inner_distributions result plus
        outer_grids, T_network (lumped, all nodes), loads (W per outer surface).
    """
    outer_grids, T_net, loads = solve_all_outer_surfaces(
        case, day=day, Nx=Nx_outer, Ny=Ny_outer, **env_kwargs
    )
    Tc = T_cavity[case] if isinstance(T_cavity, dict) else T_cavity
    res = solve_inner_distributions(outer_grids, Tc, Nx=Nx, Ny=Ny, T_init=T_net)
    res.update({"outer_grids": outer_grids, "T_network": T_net, "loads": loads})
    return res


def print_inner_report(res_cold, res_hot, limits=None):
    print(f"\nInterior cavity temperature: cold {res_cold['T_cavity']:.1f} K | hot {res_hot['T_cavity']:.1f} K")
    print(f"{'Node':36s} | {'Cold: min  mean  (lumped)':27s} | {'Hot: mean  max  (lumped)':27s} | Limits check")
    rows = {r["name"]: r for r in check_limits(res_cold, res_hot, limits)}
    for n in res_cold["grids"]:
        gc, gh = res_cold["grids"][n], res_hot["grids"][n]
        lc, lh = res_cold["T_network"][n], res_hot["T_network"][n]
        r = rows[n]
        extra = ""
        if r["margin_cold"] is not None:
            extra += f" cold margin {r['margin_cold']:+.1f} K"
        if r["margin_hot"] is not None:
            extra += f" hot margin {r['margin_hot']:+.1f} K"
        print(f"{n:36s} | {gc.min():6.1f} {gc.mean():6.1f} ({lc:6.1f})  | "
              f"{gh.mean():6.1f} {gh.max():6.1f} ({lh:6.1f})  | {r['status']}{extra}")
    for label, res in (("cold", res_cold), ("hot", res_hot)):
        print(f"[{label}] internal {res['q_internal']:.1f} W -> outer skin "
              f"{sum(res['heat_to_outer'].values()):.1f} W, radiation net {res['q_rad_net']:.2f} W, "
              f"balance residual {res['residual']:.1e} W")


if __name__ == "__main__":
    # Component limits in K: {node_name: (T_min, T_max)}. Fill these in from your datasheets, or
    # put 'T_min' / 'T_max' keys in the inner_surfaces entries. Example (not real values):
    #   "Electronics Box (-X)": (253.0, 323.0),
    LIMITS = {}
    T_CAVITY = "auto"        # K, or "auto", or {"hot": 300.0, "cold": 250.0}
    DAY = None               # None = full-year extreme loads, or an int day of year
    PLOT_NODE = "Honeycomb -Z (Back)"
    PLOT_CASE = "hot"

    cold = solve_all_inner_surfaces("cold", day=DAY, T_cavity=T_CAVITY)
    hot = solve_all_inner_surfaces("hot", day=DAY, T_cavity=T_CAVITY)
    print_inner_report(cold, hot, LIMITS)

    res = hot if PLOT_CASE == "hot" else cold
    plot_surface_temperature(
        res["grids"][PLOT_NODE], PLOT_NODE, inner_surfaces,
        title=f"{PLOT_NODE} - {PLOT_CASE} case",
    )
