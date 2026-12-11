# MIRA Spacecraft Thermal Design Review

ME 4550 course project. The revised Python model estimates temperatures for the team's MIRA v2 GEO inspection concept. It also repairs the original repository's orbit-to-steady-network-to-surface-grid workflow.

The model is an engineering screening calculation. The inputs include candidate component limits, estimated conductances and capacities, and simplified orbit and exposure. All unpublished CAD, classroom notes and workbooks remain outside the code repository.

## Reproduce the report

Python 3.10 or newer is required. Development checks ran on Python 3.12.

~~~shell
python -m pip install -r requirements.txt
python -m unittest -v
python run_mira.py --out results --plots
~~~

Drop the plot flag when running with NumPy alone. No GUI opens when the report plot is exported. The run writes:

- results/summary.json with all steady case budgets, sensitivities, independent checks and eclipse metrics
- results/steady_temperatures.csv with each node in each of the five steady cases
- results/eclipse.csv and results/eclipse_heater_disabled.csv with the matched-initial-state eclipse and recovery histories
- results/mira_eclipse.png when requested

The sixth case is the 72-minute eclipse followed by 60 minutes of modeled sunlight recovery. The zero-beta cylindrical prediction is approximately 69.4 minutes. The extended dark steady cases are separate stress checks and need not represent any reachable GEO eclipse temperature. The mission thermal model still needs transfer pointing and propulsion pulse heat, installed hardware limits and correlated contact data.

## Model and inputs

mira_v2.json contains the 34 lumped nodes, capacities in J/K, nonzero conductive links in W/K, symmetric effective interior radiation areas in m², exterior patch normals and areas, material optical inputs, modes and thermostat. Node properties and links are editable. Unlisted internal heat loads in a mode are treated as off or omitted from the study. In particular, firing, wheel torque transient, propulsion feeds, local tank heating and release pulse are open source terms. The reported electrical subtotal is modeled dissipated load plus modeled exported RF, with battery and conversion losses included as proxies. It does not establish the 250 W simultaneous spacecraft power requirement.

The model uses the team orbit file's ECI Sun direction, circular GEO geometry and body attitude. Each design load vector comes from one common day and subsolar-relative phase. The external balance adds absorbed direct Sun, albedo and Earth IR, subtracts photovoltaic power leaving each wing and rejects infrared radiation to the space sink. Transparent optical or mechanical surfaces are approximated as opaque external patches. Two wings each have independent front and rear radiation faces and a shared-temperature node per wing.

In each node, the thermal capacity times temperature rate equals internal input and net environment input plus incident conductive and radiative exchange minus radiation to space. Interior exchanges cancel when summing all nodes. The implicit time step and steady solve both use damped Newton iterations. The code reports node residuals and time-integrated energy closure. In steady cold checks, the battery heater is bracketed at zero and rated power to evaluate whether a 5 °C target can be maintained. In eclipse it switches at 5 °C and 7 °C.

### Provenance

- Electronics.xlsx supplies the RAD750, DVR, LN-200S, reaction-wheel, Sun sensor, and SADA proxies. The generic L3Harris CAD part uses the CXS-1000 screening value of 23 W in transmission. The VPCDU-1 loss map, ASC flash lidar heat, and IR13S limit are unresolved. The 20 W lidar load in the peak case is an explicit stress allocation. The IR load uses an ECAM-IR1 proxy.
- Task2ThermalProperties.xlsx supplies OSR α/ε pairs 0.08/0.80 at BOL and 0.15/0.80 at EOL, the aluminized Kapton cover properties and the nominal 6061 material reference.
- Electronics Mounting Thermal Network 2 supplies an effective MLI blanket emittance of 0.03 and contact assumptions used in the independent joint check. A nominal 341 W/(m²·K) bare joint and 0.015 m² footprint give 5.115 W/K for the radio link. Other capacities, emissivity-weighted internal exchange areas and links are explicitly assumed for this study.
- The battery capacitance is the 4.3 kg candidate mass times an assumed 900 J/(kg·K). The operating range is a candidate pack value, with a separate cell-level survival reference.
- The six bus face areas and wing planform are based on the earlier team geometry. The two 0.20 m² OSR patches replace the same areas of blanket in the N/S faces. Exact exposed areas and component locations require final CAD measurements.

## Repaired original workflow

The original code is attributed to the course project team. Its source revision is [0829aca](https://github.com/Eyesac4/SpaceCraft-Thermal-Design/commit/0829aca3930cf2309aa36778d6c25a264b98e000). The publication repository preserves that Git history.

The repaired workflow restores the missing weighted back-side conductance and temperature handoff. It accepts either selected scalar watts or an orbit time series, passes the actual case to the solver, replaces the stale wheel-insulator mount name, and makes the mesh dependencies optional. The updated orbit script uses one radian-consistent cylindrical-shadow expression and opt-in full-year scans or plotting. The legacy 2-D model still uses per-surface envelopes and one-way temperature boundary handoffs. Its results are diagnostic and are separate from the MIRA v2 report predictions.

~~~shell
python Orbit_Therm_Env.py --day 80
python Therm_Outer_Surfaces.py
python Therm_Inner_Distribution.py
~~~

For the optional geometry-built radiosity mode, install PyVista and PyViewFactor with `python -m pip install pyvista pyviewfactor`. The algebraic radiosity path can use a supplied view-factor matrix with NumPy alone. The report model uses symmetric effective radiation exchange and does not require a mesh.
