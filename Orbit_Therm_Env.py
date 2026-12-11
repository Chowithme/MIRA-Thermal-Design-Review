"""
Orbit_Therm_Env.py
------------------
Environmental heat loads (direct solar, albedo, Earth IR) on every outer
surface in surfaces.py, for a GEO orbit.

Data this module hands to the other scripts
-------------------------------------------
    design_loads(case)        -> {surface_name: absorbed heat load in W}
                                 case = "hot"  : worst-case MAX over the year, EOL absorptivity
                                 case = "cold" : worst-case MIN over the year, BOL absorptivity
    compute_orbit_loads(day)  -> time history over one GEO orbit for one day of year
    scan_year()               -> yearly min/max (W) per surface with day / orbit position

Importing this module has no side effects (no printing, no plotting).
Run it directly (python Orbit_Therm_Env.py) to get the printout and plots.
"""
import math as m
from functools import lru_cache

import numpy as np

from surfaces import surfaces

# =====================================================================
# Orbit constants
# =====================================================================
Au = 149597870700.0  # (m)
r2 = 42166.5 * 10**3  # (m)  final (GEO) orbit radius
r1 = 18589.2 * 10**3  # (m)  initial orbit radius
MeG = 3.986 * 10**14  # (m^3/s^2)
mpwet = 350
mpdry = 300  # mpdry is mass of spacecraft + payload when fuel is out (kg)
Re = 6378 * 10**3  # radius of Earth (m)
dV1 = 825  # max del V is 850 (m/s) for Hohmann transfer
V1 = 4632.46
dV2 = -670.12
V2 = 3074.57
a = (r1 + r2) / 2
t = list(range(0, 365))  # time in days
days_per_year = 365.2422

deg2r = m.pi / 180
r2deg = 180 / m.pi
g = list(range(0, 390, 30))  # maybe add 360 data points for better accuracy
gamma = [float(i) * deg2r for i in g]
epsilon = 23.4  # obliquity of the ecliptic (deg)

T1 = m.sqrt((4 * m.pi**2 * r1**3) / MeG) * 0.5
T2 = m.sqrt((4 * m.pi**2 * r2**3) / MeG)  # period of the final (GEO) orbit (s)
Th = m.sqrt((4 * m.pi**2 * a**3) / MeG) / 2  # Hohmann transfer time (s)
Period = T1, T2, Th

def eclipse_duration(beta_rad, radius=r2, period=T2):
    """Seconds in cylindrical umbra for a circular orbit at beta in radians."""
    if radius <= Re or period <= 0 or abs(beta_rad) > m.pi / 2:
        raise ValueError("A circular orbit outside Earth and a physical beta are required.")
    if abs(m.sin(beta_rad)) >= Re / radius:
        return 0.0
    ratio = m.sqrt(1.0 - (Re / radius)**2) / m.cos(beta_rad)
    return period / m.pi * m.acos(min(1.0, ratio))


# =====================================================================
# Environmental heat-load constants
# =====================================================================
# (Areas / emissivities / absorptivities that used to be hard-coded here now
#  live only in surfaces.py, so there is a single source of truth.)
a_alb = 0.6  # solar albedo Earth factor
G_s = 1367  # Solar constant (W/m^2)
Eir = 237  # Earth IR flux (W/m^2)
earth_geometry = (Re / r2) ** 2

# ---- default analysis settings (override by passing arguments) -------
DEFAULT_DAY = 80  # 80 = vernal equinox (shows GEO eclipse)
DEFAULT_ATTITUDE = "nadir"  # "nadir" (bus rotates wrt Sun) or "sun_pointing"
DEFAULT_TRACKING = True  # solar panels track the Sun even in nadir mode


# =====================================================================
# Geometry helpers
# =====================================================================
def unit(v):
    return v / np.linalg.norm(v)


def sun_direction_eci(day):
    """
    Simplified geocentric inertial Sun direction.
    This treats the Sun's apparent annual motion as circular.
    For date-accurate work, replace with an ephemeris.
    """
    eps = np.deg2rad(epsilon)
    gam = 2 * np.pi * (day - 80.0) / days_per_year
    return unit(np.array([
        np.cos(gam),
        np.sin(gam) * np.cos(eps),
        np.sin(gam) * np.sin(eps),
    ]))


def sunlit_fraction_binary(r_sc_eci, sun_eci):
    """
    Cylindrical Earth-shadow test: returns 0 in umbra, 1 in sunlight.
    It does not model penumbra.
    """
    behind_earth = np.dot(r_sc_eci, sun_eci) < 0.0
    cross_track = np.linalg.norm(np.cross(r_sc_eci, sun_eci))
    inside_shadow = cross_track < Re
    return 0.0 if (behind_earth and inside_shadow) else 1.0


def body_frame_sun_pointing(sun_eci):
    """
    Body +X points at Sun. The reference direction sets the otherwise
    unconstrained roll angle about +X.
    Returns C_body_to_eci, whose columns are body axes in ECI coordinates.
    """
    body_x = unit(sun_eci)
    reference = np.array([0., 0., 1.])
    if abs(np.dot(reference, body_x)) > 0.99:
        reference = np.array([0., 1., 0.])
    body_y = unit(np.cross(reference, body_x))
    body_z = unit(np.cross(body_x, body_y))
    return np.column_stack((body_x, body_y, body_z))


def body_frame_nadir_pointing(r_sc_eci, th):
    """
    Nadir-pointing GEO frame:
      +Z points toward Earth (nadir),
      +X points along orbital velocity,
      +Y completes the right-handed triad (orbit anti-normal).
    """
    body_z = unit(-r_sc_eci)
    v_hat = np.array([-np.sin(th), np.cos(th), 0.0])
    body_y = unit(np.cross(body_z, v_hat))
    body_x = unit(np.cross(body_y, body_z))
    return np.column_stack((body_x, body_y, body_z))


# =====================================================================
# Surface property arrays (built once from surfaces.py)
# =====================================================================
SURFACE_NAMES = list(surfaces.keys())
_NORMALS = np.array([surfaces[n]["normal"] for n in SURFACE_NAMES], dtype=float)
_AREAS = np.array([surfaces[n]["area"] for n in SURFACE_NAMES], dtype=float)
_EPS = np.array([surfaces[n]["epsilon"] for n in SURFACE_NAMES], dtype=float)
_IS_PANEL = np.array(["Solar panel" in n for n in SURFACE_NAMES])
_IS_PANEL_BACK = np.array(["back side" in n for n in SURFACE_NAMES])
_ALPHA_BOL = np.array([surfaces[n]["alpha"] for n in SURFACE_NAMES], dtype=float)
# Surfaces without an 'alpha_eol' (e.g. solar panels) keep their BOL value at EOL.
_ALPHA_EOL = np.array(
    [surfaces[n].get("alpha_eol", surfaces[n]["alpha"]) for n in SURFACE_NAMES], dtype=float
)


def _alpha(use_eol):
    return _ALPHA_EOL if use_eol else _ALPHA_BOL


# =====================================================================
# Core physics: loads on every surface at one orbit position
# =====================================================================
def orbit_geometry(th, sun_day, attitude_mode):
    """Return body-frame Sun/Earth directions, shadow state and Lambert phase."""
    r_sc_eci = r2 * np.array([np.cos(th), np.sin(th), 0.0])
    sun_sc_eci = unit(Au * sun_day - r_sc_eci)
    earth_sc_eci = unit(-r_sc_eci)
    if attitude_mode == "nadir":
        frame = body_frame_nadir_pointing(r_sc_eci, th)
    elif attitude_mode == "sun_pointing":
        frame = body_frame_sun_pointing(sun_sc_eci)
    else:
        raise ValueError("attitude_mode must be 'nadir' or 'sun_pointing'")
    sun_fraction = sunlit_fraction_binary(r_sc_eci, sun_day)
    phi = np.arccos(np.clip(np.dot(sun_day, unit(r_sc_eci)), -1.0, 1.0))
    phase = max(0.0, (np.sin(phi) + (np.pi - phi) * np.cos(phi)) / np.pi)
    return frame.T @ sun_sc_eci, frame.T @ earth_sc_eci, sun_fraction, phase


def instantaneous_loads(th, sun_day, alpha, attitude_mode, sun_tracking_panels):
    """Solar, albedo and Earth IR absorbed by the legacy surfaces, in watts."""
    sun_body, earth_body, sun_fraction, phase = orbit_geometry(th, sun_day, attitude_mode)
    normals = _NORMALS.copy()
    if sun_tracking_panels:
        normals[_IS_PANEL] = sun_body
        normals[_IS_PANEL_BACK] = -sun_body
    solar = np.maximum(0.0, normals @ sun_body)
    earth = np.maximum(0.0, normals @ earth_body)
    direct = G_s * _AREAS * alpha * solar * sun_fraction
    albedo = G_s * a_alb * earth_geometry * phase * _AREAS * alpha * earth * sun_fraction
    earth_ir = Eir * earth_geometry * _AREAS * _EPS * earth
    return direct, albedo, earth_ir, sun_fraction


# =====================================================================
# One orbit on one day
# =====================================================================
def compute_orbit_loads(
    day=DEFAULT_DAY,
    attitude_mode=DEFAULT_ATTITUDE,
    use_eol=False,
    sun_tracking_panels=DEFAULT_TRACKING,
    n_points=721,
):
    """
    Heat loads over one GEO orbit.

    Returns dict with:
        theta, theta_deg, t_hours (one orbit = T2 = sidereal day), eclipse (bool array),
        results[name] = {direct, albedo, earth_ir, net (W), q_env (absorbed W/m^2)}
    """
    theta = np.linspace(0.0, 2 * np.pi, n_points)
    sun_day = sun_direction_eci(day)
    alpha = _alpha(use_eol)

    rows = np.zeros((3, n_points, len(SURFACE_NAMES)))
    eclipse = np.zeros(n_points, dtype=bool)
    for k, th in enumerate(theta):
        d, al, ir, frac = instantaneous_loads(th, sun_day, alpha, attitude_mode, sun_tracking_panels)
        rows[0, k], rows[1, k], rows[2, k] = d, al, ir
        eclipse[k] = frac == 0.0

    results = {}
    for j, name in enumerate(SURFACE_NAMES):
        direct, albedo, earth_ir = rows[0, :, j], rows[1, :, j], rows[2, :, j]
        net = direct + albedo + earth_ir
        results[name] = {
            "direct": direct,
            "albedo": albedo,
            "earth_ir": earth_ir,
            "net": net,
            "q_env": net / _AREAS[j],
        }

    return {
        "day": day,
        "attitude_mode": attitude_mode,
        "use_eol": use_eol,
        "theta": theta,
        "theta_deg": np.rad2deg(theta),
        # The spacecraft is on the r2 (GEO) orbit, so one revolution takes T2.
        "t_hours": (theta / (2 * np.pi)) * (T2 / 3600.0),
        "eclipse": eclipse,
        "results": results,
    }


# =====================================================================
# Full-year scan for min / max loads
# =====================================================================
def scan_year(
    attitude_mode=DEFAULT_ATTITUDE,
    use_eol=False,
    sun_tracking_panels=DEFAULT_TRACKING,
    n_theta=181,
):
    """
    Yearly extremes per surface.

    Returns {name: {"min": (W, day, theta_deg, t_hours), "max": (W, day, theta_deg, t_hours)}}
    """
    alpha = _alpha(use_eol)
    theta_scan = np.linspace(0.0, 2 * np.pi, n_theta)  # 2 deg steps for fast yearly scan
    n = len(SURFACE_NAMES)

    q_min = np.full(n, np.inf)
    q_max = np.full(n, -np.inf)
    where_min = [None] * n
    where_max = [None] * n

    for day in range(1, 366):
        sun_d = sun_direction_eci(day)
        for th in theta_scan:
            d, al, ir, _ = instantaneous_loads(th, sun_d, alpha, attitude_mode, sun_tracking_panels)
            net = d + al + ir
            lo = net < q_min
            hi = net > q_max
            if lo.any():
                q_min[lo] = net[lo]
                for j in np.flatnonzero(lo):
                    where_min[j] = (day, th)
            if hi.any():
                q_max[hi] = net[hi]
                for j in np.flatnonzero(hi):
                    where_max[j] = (day, th)

    def pack(q, w):
        day, th = w
        return (float(q), day, float(np.rad2deg(th)), float(th / (2 * np.pi) * T2 / 3600.0))

    return {
        name: {"min": pack(q_min[j], where_min[j]), "max": pack(q_max[j], where_max[j])}
        for j, name in enumerate(SURFACE_NAMES)
    }


# =====================================================================
# THE HAND-OFF: design loads for the thermal-network scripts
# =====================================================================
@lru_cache(maxsize=None)
def _year_extrema_cached(attitude_mode, use_eol, sun_tracking_panels):
    return scan_year(attitude_mode, use_eol, sun_tracking_panels)


def design_loads(
    case,
    day=None,
    attitude_mode=DEFAULT_ATTITUDE,
    sun_tracking_panels=DEFAULT_TRACKING,
    use_eol=None,
):
    """
    Absorbed environmental heat load (W) on each outer surface for a design case.

        case = "hot"  -> maximum load, end-of-life absorptivity (alpha_eol)
        case = "cold" -> minimum load, beginning-of-life absorptivity (alpha)

    day=None  : extreme over the full year (cached after first call)
    day=<int> : extreme over one orbit on that day of the year
    use_eol   : override the BOL/EOL choice implied by `case`

    NOTE: each surface takes its own extreme, so the peaks do not occur at the same
    instant. That is conservative for the hot case (and for the cold case).
    """
    if case not in ("hot", "cold"):
        raise ValueError("case must be 'hot' or 'cold'")
    if use_eol is None:
        use_eol = case == "hot"
    pick = "max" if case == "hot" else "min"

    if day is None:
        ext = _year_extrema_cached(attitude_mode, bool(use_eol), bool(sun_tracking_panels))
        return {name: ext[name][pick][0] for name in SURFACE_NAMES}

    orbit = compute_orbit_loads(day, attitude_mode, bool(use_eol), sun_tracking_panels)
    fn = np.max if case == "hot" else np.min
    return {name: float(fn(orbit["results"][name]["net"])) for name in SURFACE_NAMES}


# =====================================================================
# Reporting / plotting
# =====================================================================
def print_orbit_summary():
    print(f"1/2 of Period 1 in hours: {Period[0]/3600}")
    print(f"Hohmann Transfer Period in hours: {Period[2]/3600}")
    print(f"1 period of final orbit in min: {Period[1]/60}")
    print(f"Equatorial cylindrical eclipse at zero beta: {eclipse_duration(0.0)/60:.2f} min")


def print_peak_loads(orbit):
    res = orbit["results"]
    print(f"Environmental heat loads for day {orbit['day']} ({orbit['attitude_mode']} mode):")
    for name in SURFACE_NAMES:
        print(f"\n{name}")
        print(f"  Peak direct solar: {res[name]['direct'].max():.2f} W")
        print(f"  Peak albedo:       {res[name]['albedo'].max():.2f} W")
        print(f"  Peak Earth IR:     {res[name]['earth_ir'].max():.2f} W")
        print(f"  Peak net:          {res[name]['net'].max():.2f} W")


def plot_orbit_loads(orbit, show=True):
    import matplotlib.pyplot as plt

    res, t_hours = orbit["results"], orbit["t_hours"]
    plt.figure(figsize=(10, 5))
    for name in SURFACE_NAMES:
        plt.plot(t_hours, res[name]["net"], label=name)
    plt.xlabel("Time (hours)")
    plt.ylabel("Absorbed Environmental Heat Load (W)")
    plt.title(f"Orbital Environmental Heat Load (Day {orbit['day']}, {orbit['attitude_mode']})")
    plt.xlim(0, T2 / 3600.0)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    if show:
        plt.show()


def print_orbit_extrema(orbit):
    res, th_deg, t_hours = orbit["results"], orbit["theta_deg"], orbit["t_hours"]
    print(f"\nKey orbital spots on day {orbit['day']}:")
    for name in SURFACE_NAMES:
        net = res[name]["net"]
        i_min, i_max = np.argmin(net), np.argmax(net)
        print(
            f"  {name}: "
            f"Min = {net[i_min]:.2f} W @ {th_deg[i_min]:.1f}° ({t_hours[i_min]:.2f} hr) | "
            f"Max = {net[i_max]:.2f} W @ {th_deg[i_max]:.1f}° ({t_hours[i_max]:.2f} hr)"
        )


def print_year_extrema(extrema):
    print("\nYearly min/max heat load days & orbital spots:")
    for name, ex in extrema.items():
        q_min, d_min, th_min, t_min = ex["min"]
        q_max, d_max, th_max, t_max = ex["max"]
        print(f"  {name}:")
        print(f"    Global Min: {q_min:.2f} W on Day {d_min} @ {th_min:.1f}° ({t_min:.2f} hr)")
        print(f"    Global Max: {q_max:.2f} W on Day {d_max} @ {th_max:.1f}° ({t_max:.2f} hr)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=float, default=DEFAULT_DAY)
    parser.add_argument("--points", type=int, default=721)
    parser.add_argument("--year", action="store_true", help="Also scan legacy per-face yearly envelopes.")
    parser.add_argument("--plot", action="store_true", help="Open a Matplotlib plot.")
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points must be at least 2")
    print_orbit_summary()
    orbit = compute_orbit_loads(day=args.day, n_points=args.points)
    print_peak_loads(orbit)
    if args.year:
        print_year_extrema(scan_year())
    if args.plot:
        plot_orbit_loads(orbit)
