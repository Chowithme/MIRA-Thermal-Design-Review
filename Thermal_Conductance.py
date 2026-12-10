# import numpy as np
# G1h = k_mli*1.1684*0.022225/(1.27/10)
# G6v = k_mli*1.1684*0.022225/(0.508/8)
# G1v = k_Honeycomb*1.1684*0.0127/(.508/4)
# G2h = k_Honeycomb*1.1684*0.0127/(.155972)
# G5h = k_Honeycomb*1.1684*0.0127/(1.27/10)
# G5v = k_Honeycomb*1.1684*0.0127/(1.27/10)
# Gr = k_radiator*1.1684*0.000635/(1.27/6)
# Grw
# Gh
# Ge 
# Glw 
# node_1 = np.transpose([(G1h+G2h), -G1h, 0, 0, 0, 0, 0, ])

# cSurfaces = [
#     {
#         "name": "Top MLI Surface(1H)",
#             "Temperatures": np.array([T11, T12, T13, T15, Ta1, Ta2]),
#             "Q_env": True,
#             "density": 0.0, #add val
#             "area": 1.1684*1.27,
#             "thickness": 0.022225,
#             "Cp": 0.0, #add val
#             "Thermal_Capacitance": "area*thickness*density*Cp",
#             "alpha BOL": 0.12, #add val
#             "alpha EOL": 0.12, #add val
#             "epsilon": 0.8, #add val
#             "conductivity": 0.04, #add val
#             "thermal_conductance": "conductivity"*"area"/"thickness",
#             },
#     {
#             "name": "Front MLI Surface(6V)",
#                 "Temperatures": np.array([T26, Tlw2, T46, T56]),
#                 "Q_env": True,
#                 "density": 0.0, #add val
#                 "area": 1.1684*.508,
#                 "thickness": 0.022225,
#                 "Cp": 0.0, #add val
#                 "Thermal_Capacitance": "area*thickness*density*Cp",
#                 "alpha BOL": 0.12, #add val
#                 "alpha EOL": 0.12, #add val
#                 "epsilon": 0.8, #add val
#                 "conductivity": 0.04, #add val
#                 "thermal_conductance": "conductivity"*"area"/"thickness",
#                 },
#     {
#             "name": "Radiator(RH)",
#                 "Temperatures": np.array([Tr1, Tr2, Tr3]),
#                 "Q_env": True,
#                 "density": 0.0, #add val
#                 "area": 1.1684*1.27,
#                 "thickness": 0.000635,
#                 "Cp": 0.0, #add val
#                 "Thermal_Capacitance": "area*thickness*density*Cp",
#                 "alpha BOL": 0.12, #add val
#                 "alpha EOL": 0.12, #add val
#                 "epsilon": 0.8, #add val
#                 "conductivity": 0.04, #add val
#                 "thermal_conductance": "conductivity"*"area"/"thickness",
#                 },
#     {
#                 "name": "Bottom HoneyComb(2H)",
#                     "Temperatures": np.array([T21, T22, T23, Ta2, T25]),
#                     "Q_env": False,
#                     "density": 0.0, #add val
#                     "area": 1.1684-(2*.022225)*1.27-(2*.022225),
#                     "thickness": 0.0127,
#                     "Cp": 0.0, #add val
#                     "Thermal_Capacitance": "area*thickness*density*Cp",
#                     "alpha BOL": 0.12, #add val
#                     "alpha EOL": 0.12, #add val
#                     "epsilon": 0.8, #add val
#                     "conductivity": 0.04, #add val
#                     "thermal_conductance": "conductivity"*"area"/"thickness",
#                     }
#     {
#             "name": "Bottom HoneyComb(5H)",
#                 "Temperatures": np.array([T51, T52, Te2, T54, T55]),
#                 "Q_env": False,
#                 "density": 0.0, #add val
#                 "area": 1.1684-(2*.022225)*1.27-(2*.022225),
#                 "thickness": 0.0127,
#                 "Cp": 0.0, #add val
#                 "Thermal_Capacitance": "area*thickness*density*Cp",
#                 "alpha BOL": 0.12, #add val
#                 "alpha EOL": 0.12, #add val
#                 "epsilon": 0.8, #add val
#                 "conductivity": 0.04, #add val
#                 "thermal_conductance": "conductivity"*"area"/"thickness",
#                 }
# ]
import numpy as np
import matplotlib.pyplot as plt

# 1. Physical & Geometric Parameters
Nx, Ny = 14, 13          # Grid nodes in x and y
Lx, Ly = 1.27, 1.1684         # Plate dimensions (m)
h = Lx / (Nx - 1)        # Grid spacing (assuming square grid dx = dy = h)
L = 0.05                # Plate thickness (m)
k = 30               # Thermal conductivity (W/m*K)

q_sun = 1361.0           # Incident solar flux (W/m^2)
alpha_s = 0.85           # Front solar absorptivity
eps_1 = 0.80             # Front IR emissivity
eps_edge = 0.80          # Radiating edge IR emissivity
sigma = 5.670374e-8      # Stefan-Boltzmann constant (W/m^2*K^4)
T_inf = 3.0              # Deep space temperature (K)

hc = 50.0                # Back-face contact conductance (W/m^2*K)
T_sub = 280.0            # Attached surface temperature (K)

# 2. Helper Constants
N = Nx * Ny
C_cond = (k * L) / (h**2)

# 3. Initial Guess
T = np.full(N, 300.0)

# 4. Newton/Picard Iteration Loop
for iteration in range(100):
    A = np.zeros((N, N))
    b = np.zeros(N)

    for j in range(Ny):
        for i in range(Nx):
            p = j * Nx + i

            # Determine effective emissivity (radiating edges at i=0 and i=Nx-1)
            if i == 0 or i == Nx - 1:
                eps_eff = eps_1 + (2.0 * L / h) * eps_edge
            else:
                eps_eff = eps_1

            # Diagonal & RHS terms
            A[p, p] = 4.0 * C_cond + hc + 4.0 * eps_eff * sigma * (T[p]**3)
            b[p] = (
                alpha_s * q_sun
                + hc * T_sub
                + eps_eff * sigma * (3.0 * (T[p]**4) + T_inf**4)
            )

            # X-neighbors (Left/Right: radiating boundaries -> weight 2 on boundary)
            if i > 0:
                w_left = 2.0 if i == Nx - 1 else 1.0
                A[p, p - 1] = -w_left * C_cond
            if i < Nx - 1:
                w_right = 2.0 if i == 0 else 1.0
                A[p, p + 1] = -w_right * C_cond

            # Y-neighbors (Bottom/Top: adiabatic boundaries -> weight 2 on boundary)
            if j > 0:
                w_down = 2.0 if j == Ny - 1 else 1.0
                A[p, p - Nx] = -w_down * C_cond
            if j < Ny - 1:
                w_up = 2.0 if j == 0 else 1.0
                A[p, p + Nx] = -w_up * C_cond

    # Solve linear system A * T_new = b
    T_new = np.linalg.solve(A, b)

    # Check convergence
    max_diff = np.max(np.abs(T_new - T))
    T = T_new
    if max_diff < 1e-6:
        print(f"Converged in {iteration + 1} iterations.")
        break

# Reshape back to 2D grid (Ny rows, Nx columns)
T_grid = T.reshape((Ny, Nx))
print(f"Min Temp: {T_grid.min():.2f} K, Max Temp: {T_grid.max():.2f} K")
T_grid_size = T_grid.shape
print(f"T_grid shape: {T_grid_size}")
print(T_grid)
# Program to plot 2-D Heat map
# using matplotlib.pyplot.imshow() method


data = T_grid
plt.imshow(data, cmap='autumn',origin='lower', extent=[0, Lx, 0, Ly], aspect='auto')
for i in range(Ny):
    for j in range(Nx):
        plt.annotate(str(round(data[i][j],2)), xy=(j*h, i*h), ha='center', va='baseline',
                     color='black',fontweight='bold', fontsize=5)
plt.colorbar()
plt.title("Heatmap with different color(x-axis: length(m), y-axis: width(m))")
plt.show()