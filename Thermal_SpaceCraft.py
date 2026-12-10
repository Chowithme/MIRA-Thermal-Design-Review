# sq1 = pv.Quadrilateral([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
# sq1 = sq1.flip_faces()
#ccw positive normal, cw negative normal
# sq1 = pv.Quadrilateral([
#     [0.0, 0.0, 0.0],
#     [0.0, 0.0, 1.0],
#     [1.0, 0.0, 1.0],
#     [1.0, 0.0, 0.0],
# ])
# sq2 = pv.Quadrilateral([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
# sq3 = pv.Quadrilateral([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
# sq3 =sq3.rotate_y(-30)


import pyviewfactor as pvf
import pyvista as pv
import numpy as np



plotter = pv.Plotter()

sphere = pv.Sphere(radius = .03, center = [0.0, 0.0, 1.0], direction =[0.0, 0.0, 1.0], end_phi =180 )
# sphere = sphere.rotate_x(90)  # Ensure the normal points outward
rect = pv.Quadrilateral([[.75, -.5, 0.0], [-.75, -.5, 0.0], [-.75,.5, 0.0], [.75, .5, 0.0]])
rect = rect.flip_faces()  # Ensure the normal points in the +Z direction

# pointa = [1.0, 0.0, 0.0]
# pointb = [1.0, 2.0, 0.0]
# pointc = [0.0, 2.0, 0.0]
# rect1 = pv.Rectangle([pointa, pointb, pointc])
# rect2 = pv.Rectangle([ [0.0, 2.0, 1.0], [1.0, 2.0, 1.0], [1.0, 0.0, 1.0]])
# rect3 = pv.Rectangle([[0.0, 2.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0] ])
# rect4 = pv.Quadrilateral([[1.0, 0.0, 1.0], [1.0, 2.0, 1.0],[1.0, 2.0, 0.0],[1.0, 0.0, 0.0]])
# sq1 = pv.Rectangle([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
# sq2 = pv.Quadrilateral([[1.0, 2.0, 1.0],[0.0, 2.0, 1.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
# faces = [rect1, rect2, rect3, rect4, sq1, sq2]


# rectp = pv.merge(faces,merge_points=True)
# print(rectp.n_points, rectp.n_cells)
# plotter.add_mesh(rectp, color="lightgray", opacity=0.5)





# VFmatrix = np.transpose(pvf.compute_viewfactor_matrix([rect, sphere], method="hemicube", samples=1000))
# print("View factor matrix:")
# print(VFmatrix)

# row_sums = VFmatrix.sum(axis=1)
# print(row_sums)





def add_surface_normal(plotter, mesh, length=0.4, color="black"):
    # For a single flat quadrilateral
    pts = mesh.points
    normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    normal = normal / np.linalg.norm(normal)

    center = mesh.center
    plotter.add_arrows(
        np.array([center]),
        np.array([normal]),
        mag=length,
        color=color,
    )


plotter.add_mesh(rect, color="lightgray", opacity=0.5)
add_surface_normal(plotter, rect, color="black")
# plotter.add_mesh(rect2, color="blue", opacity=0.5)
plotter.add_mesh(sphere, color="red", opacity=0.5)
add_surface_normal(plotter, sphere, color="black")
plotter.show()
# plotter.add_mesh(rect3, color="green", opacity=0.5)
# add_surface_normal(plotter, rect3, color="black")
# plotter.add_mesh(rect4, color="yellow", opacity=0.5)
# add_surface_normal(plotter, rect4, color="black")
# plotter.add_mesh(sq1, color="red", opacity=0.6)
# plotter.add_mesh(sq2, color="blue", opacity=0.6)
# # plotter.add_mesh(sq3, color="green", opacity=0.5)
# add_surface_normal(plotter, sq1, color="black")
# add_surface_normal(plotter, sq2, color="black")
# # add_surface_normal(plotter, sq3, color="black")

vis1, msg1 = pvf.get_visibility(rect, sphere)
print(f"Visibility: {vis1}, Message: {msg1}")

# vis1, msg1 = pvf.get_visibility(sq1, rect2)
# vis2, msg2 = pvf.get_visibility(sq1, rect3)
# vis3, msg3 = pvf.get_visibility(sq1, rect4)
# vis4, msg4 = pvf.get_visibility(sq1, rect1)
# vis5, msg5 = pvf.get_visibility(sq2, rect1)
# vis6, msg6 = pvf.get_visibility(sq2, rect3)
# vis7, msg7 = pvf.get_visibility(sq2, rect4)
# vis8, msg8 = pvf.get_visibility(sq2, rect2)
# vis9, msg9 = pvf.get_visibility(sq1, sq2)
# print(f"Message 1: {msg1}")
# print(f"Message 2: {msg2}")
# print(f"Message 3: {msg3}")
# print(f"Message 4: {msg4}")
# print(f"Message 5: {msg5}")
# print(f"Message 6: {msg6}")
# print(f"Message 7: {msg7}")
# print(f"Message 8: {msg8}")
# print(f"Message 9: {msg9}")
# visible1, msg1 = pvf.get_visibility(rect1, rect2)
# visible2, msg2 = pvf.get_visibility(rect1, rect3)
# visible3, msg3 = pvf.get_visibility(rect1, rect4)
# vis4, msg4 = pvf.get_visibility(rect2, rect3)
# vis5, msg5 = pvf.get_visibility(rect2, rect4)
# vis6, msg6 = pvf.get_visibility(rect3, rect4)
# print(f"Message 1: {msg1}")
# print(f"Message 2: {msg2}")
# print(f"Message 3: {msg3}")
# print(f"Message 4: {msg4}")
# print(f"Message 5: {msg5}")
# print(f"Message 6: {msg6}")

# F1 = pvf.compute_viewfactor(rect1, rect1)
# F2 = pvf.compute_viewfactor(rect2, rect1)
# F3 = pvf.compute_viewfactor(rect3, rect1)
# F4 = pvf.compute_viewfactor(rect4, rect1)
# F5 = pvf.compute_viewfactor(sq1, rect1)
# F6 = pvf.compute_viewfactor(sq2, rect1)

# print(f"F(rect1 → rect1) = {F1:.6f}")
# print(f"F(rect1 → rect2) = {F2:.6f}")
# print(f"F(rect1 → rect3) = {F3:.6f}")
# print(f"F(rect1 → rect4) = {F4:.6f}")
# print(f"F(rect1 → sq1) = {F5:.6f}")
# print(f"F(rect1 → sq2) = {F6:.6f}")

# print(f"Sum of view factors from rect1: {F1 + F2 + F3 + F4 + F5 + F6:.6f}")
# 2. Compute view factor
# if visible:
#     F1 = pvf.compute_viewfactor(rect1, rect2)
#     F2 = pvf.compute_viewfactor(rect1, rect3)
#     F3 = pvf.compute_viewfactor(rect2, rect3)
#     print(f"F(rect1 → rect2) = {F1:.6f}")
#     print(f"F(rect1 → rect3) = {F2:.6f}")
#     print(f"F(rect2 → rect3) = {F3:.6f}")

# Two triangles facing each other
# tri1 = pv.Triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# tri2 = pv.Triangle([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])






























# # ---------- Constants ----------
# mu_earth = 3.986e14       # Earth GM (m^3/s^2)
# Re = 6378e3               # Earth mean radius (m)
# r_geo = 42166.5e3         # GEO orbital radius from Earth's center (m)
# AU = 149597870700.0       # Astronomical unit (m)
# G_s = 1367.0              # Solar irradiance at 1 AU (W/m^2)
# a_alb = 0.6               # Simplified Earth albedo
# Eir = 237.0               # Approx. Earth outgoing IR flux (W/m^2)
# sigma = 5.670374419e-8    # Stefan-Boltzmann constant

# # Earth orbit / seasons
# obliquity_deg = 23.4
# days_per_year = 365.2422
# day_of_year = 3.0         # Change to the launch/day being modeled

# # GEO orbit
# n_geo = np.sqrt(mu_earth / r_geo**3)  # Mean motion (rad/s)
# period_geo = 2 * np.pi / n_geo
# print(f"GEO period: {period_geo / 3600:.2f} hours")

# # ---------- Surfaces ----------
# # Each normal is expressed in spacecraft BODY coordinates.
# # This model assumes body +X points toward the Sun.
# surfaces = [
#     {
#         "name": "Body +X Bare Aluminum (VDA)",
#         "normal": np.array([1., 0., 0.]),
#         "area": 1.1684 * 1.27,
#         "alpha_bol": 0.12,
#         "alpha_eol": 0.12,
#         "epsilon": 0.8,
#         "temperature_K": 300.0,
#     },
#     {
#         "name": "Body -X Radiator Surface (OSR/SSM)",
#         "normal": np.array([-1., 0., 0.]),
#         "area": 1.1684 * 1.27,
#         "alpha_bol": 0.08,
#         "alpha_eol": 0.15,
#         "epsilon": 0.8,
#         "temperature_K": 300.0,
#     },
#     {
#         "name": "Solar panel 1, sun-facing side",
#         "normal": np.array([1., 0., 0.]),
#         "area": 1.1684 * 1.524,
#         "alpha_bol": 0.75,  # your a_sol value
#         "alpha_eol": 0.75,  # replace if you have an EOL value
#         "epsilon": 0.85,
#         "temperature_K": 300.0,
#     },
#     {
#         "name": "Solar panel 2, sun-facing side",
#         "normal": np.array([1., 0., 0.]),
#         "area": 1.1684 * 1.524,
#         "alpha_bol": 0.75,
#         "alpha_eol": 0.75,
#         "epsilon": 0.85,
#         "temperature_K": 300.0,
#     },
#     {
#         "name": "Radiator 1, Earth-facing side",
#         "normal": np.array([-1., 0., 0.]),
#         "area": 1.1684 * 1.524,
#         "alpha_bol": 0.08,
#         "alpha_eol": 0.15,
#         "epsilon": 0.8,
#         "temperature_K": 300.0,
#     },
#     {
#         "name": "Radiator 2, Earth-facing side",
#         "normal": np.array([-1., 0., 0.]),
#         "area": 1.1684 * 1.524,
#         "alpha_bol": 0.08,
#         "alpha_eol": 0.15,
#         "epsilon": 0.8,
#         "temperature_K": 300.0,
#     },
# ]

# # Select beginning-of-life or end-of-life absorptivity.
# use_eol = False
# for s in surfaces:
#     s["alpha"] = s["alpha_eol"] if use_eol else s["alpha_bol"]

# # ---------- Geometry helpers ----------
# def unit(v):
#     return v / np.linalg.norm(v)

# def sun_direction_eci(day):
#     """
#     Simplified geocentric inertial Sun direction.
#     This treats the Sun's apparent annual motion as circular.
#     For date-accurate work, replace with an ephemeris.
#     """
#     eps = np.deg2rad(obliquity_deg)
#     gamma = 2 * np.pi * (day - 80.0) / days_per_year
#     return unit(np.array([
#         np.cos(gamma),
#         np.sin(gamma) * np.cos(eps),
#         np.sin(gamma) * np.sin(eps),
#     ]))

# def sunlit_fraction_binary(r_sc_eci, sun_eci):
#     """
#     Cylindrical Earth-shadow test: returns 0 in umbra, 1 in sunlight.
#     It does not model penumbra.
#     """
#     # Spacecraft must be on the night side of Earth
#     behind_earth = np.dot(r_sc_eci, sun_eci) < 0.0

#     # Distance from spacecraft to the Sun-Earth axis
#     cross_track = np.linalg.norm(np.cross(r_sc_eci, sun_eci))
#     inside_shadow = cross_track < Re

#     return 0.0 if (behind_earth and inside_shadow) else 1.0

# def body_frame_sun_pointing(sun_eci):
#     """
#     Body +X points at Sun. The reference direction sets the otherwise
#     unconstrained roll angle about +X.
#     Returns C_body_to_eci, whose columns are body axes in ECI coordinates.
#     """
#     body_x = unit(sun_eci)
#     reference = np.array([0., 0., 1.])

#     if abs(np.dot(reference, body_x)) > 0.99:
#         reference = np.array([0., 1., 0.])

#     body_y = unit(np.cross(reference, body_x))
#     body_z = unit(np.cross(body_x, body_y))
#     return np.column_stack((body_x, body_y, body_z))

# # ---------- One-orbit calculation ----------
# samples = 721
# theta = np.linspace(0.0, 2 * np.pi, samples)
# theta_deg = np.rad2deg(theta)

# sun_day = sun_direction_eci(day_of_year)
# solar_flux = G_s * (AU / AU) ** 2  # Sun distance approximated as 1 AU

# results = {
#     s["name"]: {
#         "direct": [], "albedo": [], "earth_ir": [],
#         "emitted": [], "net": []
#     }
#     for s in surfaces
# }
# eclipse = []

# for th in theta:
#     # Circular equatorial GEO position in an Earth-centered inertial frame
#     r_sc_eci = r_geo * np.array([np.cos(th), np.sin(th), 0.0])

#     # Directions from spacecraft toward Sun and Earth
#     sun_sc_eci = unit(AU * sun_day - r_sc_eci)
#     earth_sc_eci = unit(-r_sc_eci)

#     # Sun-pointing attitude; transform inertial directions into body axes
#     C_body_to_eci = body_frame_sun_pointing(sun_sc_eci)
#     sun_body = C_body_to_eci.T @ sun_sc_eci
#     earth_body = C_body_to_eci.T @ earth_sc_eci

#     sun_fraction = sunlit_fraction_binary(r_sc_eci, sun_day)
#     eclipse.append(sun_fraction == 0.0)

#     # Approximate Earth phase angle for a simple Lambert-sphere albedo factor
#     # (angle at Earth between directions toward Sun and spacecraft)
#     earth_to_sun = sun_day
#     earth_to_sc = unit(r_sc_eci)
#     phase_angle = np.arccos(np.clip(np.dot(earth_to_sun, earth_to_sc), -1.0, 1.0))
#     lambert_phase = (
#         np.sin(phase_angle)
#         + (np.pi - phase_angle) * np.cos(phase_angle)
#     ) / np.pi
#     lambert_phase = max(0.0, lambert_phase)

#     # Simplified Earth-disk geometric factor
#     earth_geometry = (Re / r_geo) ** 2

#     for s in surfaces:
#         normal = s["normal"]
#         area = s["area"]
#         alpha = s["alpha"]
#         eps = s["epsilon"]

#         sun_incidence = max(0.0, np.dot(normal, sun_body))
#         earth_incidence = max(0.0, np.dot(normal, earth_body))

#         direct = (
#             solar_flux * area * alpha
#             * sun_incidence * sun_fraction
#         )

#         # Approximate Earth-reflected solar power
#         albedo = (
#             solar_flux * a_alb * earth_geometry * lambert_phase
#             * area * alpha * earth_incidence
#         )

#         # Approximate Earth IR absorbed by the surface
#         earth_ir = (
#             Eir * earth_geometry
#             * area * eps * earth_incidence
#         )

#         # Spacecraft thermal emission; included for a fixed-temperature estimate
#         emitted = eps * sigma * area * s["temperature_K"]**4

#         net = direct + albedo + earth_ir - emitted

#         results[s["name"]]["direct"].append(direct)
#         results[s["name"]]["albedo"].append(albedo)
#         results[s["name"]]["earth_ir"].append(earth_ir)
#         results[s["name"]]["emitted"].append(emitted)
#         results[s["name"]]["net"].append(net)

# # ---------- Print peak loads ----------
# for s in surfaces:
#     name = s["name"]
#     print(f"\n{name}")
#     print(f"  Peak direct solar: {max(results[name]['direct']):.2f} W")
#     print(f"  Peak albedo:       {max(results[name]['albedo']):.2f} W")
#     print(f"  Peak Earth IR:     {max(results[name]['earth_ir']):.2f} W")
#     print(f"  Peak net:          {max(results[name]['net']):.2f} W")

# # ---------- Plot ----------
# plt.figure(figsize=(10, 6))
# for s in surfaces:
#     name = s["name"]
#     total_in = (
#         np.array(results[name]["direct"])
#         + np.array(results[name]["albedo"])
#         + np.array(results[name]["earth_ir"])
#     )
#     plt.plot(theta_deg, total_in, label=name)

# for k, is_eclipse in enumerate(eclipse):
#     if is_eclipse:
#         plt.axvspan(theta_deg[k], theta_deg[min(k + 1, samples - 1)],
#                     color="gray", alpha=0.08)

# plt.xlabel("GEO orbital angle (degrees)")
# plt.ylabel("Absorbed incoming power (W)")
# plt.title(f"Approximate surface loads, day {day_of_year:g}")
# plt.grid(True)
# plt.legend(fontsize=8)
# plt.tight_layout()
# plt.show()
