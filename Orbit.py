import math as m
import numpy as np

Au = 149597870700.0  #(m)
r2 =42166.5*10**3 #(m)
r1 = 18589.2*10**3
MeG = 3.986*10**14 #(m^3/s^2)
mpwet = 350 
mpdry = 300 #mpdry is mass of spacecraft +mass of payload when fuel is out (kg)
Re = 6378*10**3 #radius of Earth (m)
dV1 = 825 #max del V is 850 (m/s) for Hohmann transfer
V1 =4632.46
dV2 = -670.12
V2 = 3074.57
a = (r1+r2)/2
t = list(range(0,365)) #time in days
day_of_year = 3 #first Day in orbit
days_per_year = 365.2422

r = "idk yet"
deg2r = m.pi/180
r2deg = 180/m.pi
g = list(range(0,390,30)) #maybe add 360 data points for better accuracy
gamma = []
# Gamma = 2*m.pi/365.24 * (t-t0)
for i in g:
    gamma.append(float(i)*deg2r)
epsilon = 23.4

T1 = m.sqrt((4*m.pi**2*r1**3)/MeG)*.5
T2 = m.sqrt((4*m.pi**2*r2**3)/MeG)
Th = m.sqrt((4*m.pi**2*a**3)/MeG)/2
Period = T1, T2, Th
print(f"1/2 of Period 1 in hours: {Period[0]/3600}")
print(f"Hohmann Transfer Period in hours: {Period[2]/3600}")
print(f"1 period of final orbit in min: {Period[1]/60}")

R_umb = 6180*10**3 #R,E =r2*tan(.267deg)
# qsol = 1371/r**2
bta2 = []
Teclp = []
for i in gamma:
    bta2.append(m.asin(m.sin(i)*m.sin(epsilon*deg2r)*m.cos(0))*r2deg)
    
print(bta2)
Teclp21 = [(2*(R_umb**2-(r2*m.sin(i)**2))**.5)/(V2*m.cos(beta)) if abs(r2 * m.sin(beta)) <= R_umb else None
    for beta in bta2] #Less dire
Teclp22 = [(T2/m.pi)*m.acos(((r2**2-((6378*10**3)**2))**.5)/(r2*m.cos(beta))) if abs(r2 * m.sin(beta)) <= R_umb else None for beta in bta2]

print(Teclp22)

print("-----------------------------")
btacr1 = 8.6998
btacr2 = 20.066
print((4020)/86400)





#Environmental Heat Loads
'''This section is different based on the surface area, the emissivity and the absorptivity of the spacecraft.'''
A_sol = 2*(1.1684*1.524) #two solar panels (m^2)(w*l)
e_sol = 0.85 #emissivity of solar panels no EOL
a_sol = 0.75 #absorptivity of solar panels no EOL


A_top = 1.1684*1.27 #top surface area of spacecraft (m^2)(w*l) Bare Aluminum (VDA)
e_top = 0.8 #emissivity of top surface
a_top = 0.12 #absorptivity of top surface

A_rad = A_sol*2 + A_top #radiator surface area (m^2) OSR/SSM
e_rad = 0.8 #emissivity of radiator
a_radb = .08 #absorptivity of radiator BOL
a_rade = .15 #absorptivity of radiator EOL

A_mli = 2*(0.508*1.27)+2*(1.1684*.508) #MLI surface area (m^2)
e_mli = .67 #emissivity of MLI
a_mlib = 0.38 #absorptivity of MLI BOL
a_mlie = 0.45 #absorptivity of MLI EOL

a_alb = 0.6 #solar albedo Earth factor
G_s = 1367 #Solar constant (W/m^2)
Eir = 237 #Earth IR flux (W/m^2)

earth_geometry = (Re / r2) ** 2
sun_body = np.array([1.0, 0.0, 0.0])
surfaces = [
    {
        "name": "Body +X Bare Aluminum (VDA)",
        "normal": np.array([1.0, 0.0, 0.0]),
        "area": 1.1684*1.27,
        "alpha": 0.12,
        "epsilon": 0.8
    },
    {
        "name": "Body -X Radiator Surface (OSR/SSM coating)",
        "normal": np.array([-1.0, 0.0, 0.0]),
        "area": 1.1684*1.27,
        "alpha": 0.08,
        "alpha EOL": 0.15,
        "epsilon": 0.8
    },
    {
        "name": "Solar panel 1, sun-facing side",
        "normal": np.array([1.0, 0.0, 0.0]),
        "area": 1.1684*1.524,
        "alpha": 0.9,
        "epsilon": 0.85
    },
    {
        "name": "Solar panel 2, sun-facing side",
        "normal": np.array([1.0, 0.0, 0.0]),
        "area": 1.1684*1.524,
        "alpha": 0.9,
        "epsilon": 0.85
    },
    {
        "name": "Radiator 1, back side",
        "normal": np.array([-1.0, 0.0, 0.0]),
        "area": 1.1684*1.524,
        "alpha": 0.08,
        "alpha EOL": 0.15,
        "epsilon": 0.8
    },
    {
        "name": "Radiator 2, back side",
        "normal": np.array([-1.0, 0.0, 0.0]),
        "area": 1.1684*1.524,
        "alpha": 0.08,
        "alpha EOL": 0.15,
        "epsilon": 0.8
    },
    {
        "name": "MLI +Y",
        "normal": np.array([0.0, 1.0, 0.0]),
        "area": 0.508 * 1.27,
        "alpha": 0.38,
        "alpha_eol": 0.45,
        "epsilon": 0.67,
    },
    {
        "name": "MLI -Y",
        "normal": np.array([0.0, -1.0, 0.0]),
        "area": 0.508 * 1.27,
        "alpha": 0.38,
        "alpha_eol": 0.45,
        "epsilon": 0.67,
    },
    {
        "name": "MLI +Z",
        "normal": np.array([0.0, 0.0, 1.0]),
        "area": 1.1684 * 0.508,
        "alpha": 0.38,
        "alpha_eol": 0.45,
        "epsilon": 0.67,
   },
    {
        "name": "MLI -Z",
        "normal": np.array([0.0, 0.0, -1.0]),
        "area": 1.1684 * 0.508,
        "alpha": 0.38,
        "alpha_eol": 0.45,
        "epsilon": 0.67,
    }
]# Select beginning-of-life or end-of-life absorptivity.
# use_eol = False
# for s in surfaces:
#     s["alpha"] = s["alpha_eol"] if use_eol else s["alpha_bol"]

# ---------- Geometry helpers ----------
def unit(v):
    return v / np.linalg.norm(v)

def sun_direction_eci(day):
    """
    Simplified geocentric inertial Sun direction.
    This treats the Sun's apparent annual motion as circular.
    For date-accurate work, replace with an ephemeris.
    """
    eps = np.deg2rad(epsilon)
    gamma = 2 * np.pi * (day - 80.0) / days_per_year
    return unit(np.array([
        np.cos(gamma),
        np.sin(gamma) * np.cos(eps),
        np.sin(gamma) * np.sin(eps),
    ]))

def sunlit_fraction_binary(r_sc_eci, sun_eci):
    """
    Cylindrical Earth-shadow test: returns 0 in umbra, 1 in sunlight.
    It does not model penumbra.
    """
    # Spacecraft must be on the night side of Earth
    behind_earth = np.dot(r_sc_eci, sun_eci) < 0.0

    # Distance from spacecraft to the Sun-Earth axis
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

# ---------- One-orbit calculation ----------
theta = np.linspace(0.0, 2 * np.pi, 721)
theta_deg = np.rad2deg(theta)

sun_day = sun_direction_eci(day_of_year)
solar_flux = G_s * (Au / Au) ** 2  # Sun distance approximated as 1 AU

results = {
    s["name"]: {
        "direct": [], "albedo": [], "earth_ir": [],
        "emitted": []
    }
    for s in surfaces
}
eclipse = []

for th in theta:
    # Circular equatorial GEO position in an Earth-centered inertial frame
    r_sc_eci = r2 * np.array([np.cos(th), np.sin(th), 0.0])

    # Directions from spacecraft toward Sun and Earth
    sun_sc_eci = unit(Au * sun_day - r_sc_eci)
    earth_sc_eci = unit(-r_sc_eci)

    # Sun-pointing attitude; transform inertial directions into body axes
    C_body_to_eci = body_frame_sun_pointing(sun_sc_eci)
    sun_body = C_body_to_eci.T @ sun_sc_eci
    earth_body = C_body_to_eci.T @ earth_sc_eci

    sun_fraction = sunlit_fraction_binary(r_sc_eci, sun_day)
    eclipse.append(sun_fraction == 0.0)

    # Earth treated as a Lambertian disk, with a phase factor that depends on the angle between the Sun and spacecraft as seen from Earth
    # (angle at Earth between directions toward Sun and spacecraft)
    earth_to_sun = sun_day
    earth_to_sc = unit(r_sc_eci)
    phase_angle = np.arccos(np.clip(np.dot(earth_to_sun, earth_to_sc), -1.0, 1.0))
    lambert_phase = (
        np.sin(phase_angle)
        + (np.pi - phase_angle) * np.cos(phase_angle)
    ) / np.pi
    lambert_phase = max(0.0, lambert_phase)

    # Simplified Earth-disk geometric factor
    earth_geometry = (Re / r2) ** 2

    for s in surfaces:
        normal = s["normal"]
        area = s["area"]
        alpha = s["alpha"]
        eps = s["epsilon"]

        sun_incidence = max(0.0, np.dot(normal, sun_body))
        earth_incidence = max(0.0, np.dot(normal, earth_body))

        #Direct solar power absorbed by the surface
        direct = (
            solar_flux * area * alpha
            * sun_incidence * sun_fraction
        )

        # Earth-reflected solar power
        albedo = (
            solar_flux * a_alb * earth_geometry * lambert_phase
            * area * alpha * earth_incidence
        )

        # Earth IR absorbed by the surface
        earth_ir = (
            Eir * earth_geometry
            * area * eps * earth_incidence
        )
        results[s["name"]]["direct"].append(direct)
        results[s["name"]]["albedo"].append(albedo)
        results[s["name"]]["earth_ir"].append(earth_ir)

# ---------- Print peak loads ----------
        # Spacecraft thermal emission; included for a fixed-temperature estimate
        # emitted = eps * sigma * area * s["temperature_K"]**4

        net = direct + albedo + earth_ir 
print(f"Environmental heat loads for day {day_of_year} of the year:")
for s in surfaces:
    name = s["name"]
    print(f"\n{name}")
    print(f"  Peak direct solar: {max(results[name]['direct']):.2f} W")
    print(f"  Peak albedo:       {max(results[name]['albedo']):.2f} W")
    print(f"  Peak Earth IR:     {max(results[name]['earth_ir']):.2f} W")
    # print(f"  Peak net:          {max(results[name]['net']):.2f} W")





eclipse_list2 = [abs(i)<btacr2 != 0 for i in bta2]  #True means eclipse is geometrically possible, false means orbit is continuosly sunlit
#Make a function that returns time of eclipse for each beta angle, the beta angle. Consider day of launch and gamma function. Make sure to plot results for beta and eclipse period
#Research high altitude umbra and penumbra stuff