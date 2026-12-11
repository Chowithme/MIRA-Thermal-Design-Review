"""Lumped, energy-conserving thermal network for the MIRA v2 course project."""

from dataclasses import dataclass
from pathlib import Path
import json
import math

import numpy as np

from Orbit_Therm_Env import (
    T2, earth_geometry, orbit_geometry, sun_direction_eci,
)

SIGMA = 5.670374419e-8
CELSIUS_OFFSET = 273.15
DEFAULT_CONFIG = Path(__file__).with_name("mira_v2.json")
RESIDUAL_TOLERANCE_W = 1e-7


@dataclass(frozen=True)
class Boundary:
    solar_W: np.ndarray
    albedo_W: np.ndarray
    earth_ir_W: np.ndarray
    pv_W: np.ndarray
    emission_W_K4: np.ndarray
    sunlit: float

    @property
    def net_W(self):
        return self.solar_W + self.albedo_W + self.earth_ir_W - self.pv_W


class Network:
    """Lumped heat capacities, conductances and reciprocal radiation links."""

    def __init__(self, config):
        self.config = config
        self.nodes = config["nodes"]
        self.names = [node["id"] for node in self.nodes]
        self.index = {name: index for index, name in enumerate(self.names)}
        self.size = len(self.names)
        self.capacity = np.array([node["capacitance_J_K"] for node in self.nodes])
        if len(self.index) != self.size or np.any(self.capacity <= 0):
            raise ValueError("Node names must be unique and capacitances positive.")

        self.conduction = self._laplacian(config["conduction_W_K"])
        self.radiation = SIGMA * self._laplacian(config["internal_radiation_effective_m2"])
        self.heater_index = self.index[config["heater"]["node"]]
        self.on_K = config["heater"]["on_C"] + CELSIUS_OFFSET
        self.off_K = config["heater"]["off_C"] + CELSIUS_OFFSET
        self.rating = float(config["heater"]["rating_W"])
        if self.on_K >= self.off_K or self.rating < 0:
            raise ValueError("Invalid heater setpoints or rating.")
        self.space_to_fourth = float(config["solar"]["space_K"]) ** 4

        self.faces = config["faces"]
        self.face_index = np.array([self.index[face["node"]] for face in self.faces])
        self.face_areas = np.array([face["area_m2"] for face in self.faces])
        self.normals = np.array([face["normal"] for face in self.faces], dtype=float)
        self.alpha_bol = np.array([face["alpha_bol"] for face in self.faces])
        self.alpha_eol = np.array([face["alpha_eol"] for face in self.faces])
        self.emissivity = np.array([face["emissivity"] for face in self.faces])
        if (np.any(self.face_areas <= 0)
                or not np.allclose(np.linalg.norm(self.normals, axis=1), 1.0)
                or any(np.any((values < 0) | (values > 1))
                       for values in (self.alpha_bol, self.alpha_eol, self.emissivity))):
            raise ValueError("Invalid face area, normal or optical property.")
        self.front = np.array([face.get("tracking") == "front" for face in self.faces])
        self.back = np.array([face.get("tracking") == "back" for face in self.faces])
        self.osr = np.array([face["node"] in {"rad_n", "rad_s"} for face in self.faces])
        self.modes = {key: self.vector(values) for key, values in config["modes_W"].items()}

    def vector(self, values):
        result = np.zeros(self.size)
        for node, value in values.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid heat load for {node}: {value}")
            result[self.index[node]] = value
        return result

    def _laplacian(self, links):
        matrix = np.zeros((self.size, self.size))
        seen = set()
        for a, b, weight in links:
            ia, ib = self.index[a], self.index[b]
            pair = frozenset((ia, ib))
            if ia == ib or pair in seen or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"Invalid or duplicate link: {a}, {b}")
            seen.add(pair)
            matrix[ia, ia] += weight
            matrix[ib, ib] += weight
            matrix[ia, ib] -= weight
            matrix[ib, ia] -= weight
        return matrix

    def environment(self, case, *, face_on=False, space_view_multiplier=1.0):
        solar = self.config["solar"]
        sun = sun_direction_eci(case["day"])
        angle = math.atan2(sun[1], sun[0]) + math.radians(case["phase_deg"])
        sun_body, earth_body, sunlit, phase = orbit_geometry(angle, sun, "nadir")
        if case["shadow"]:
            sunlit = 0.0
        normals = self.normals.copy()
        normals[self.front] = sun_body
        normals[self.back] = -sun_body
        if face_on:
            normals[self.osr & (normals[:, 1] * sun_body[1] > 0)] = sun_body

        alpha = self.alpha_eol if case["end_of_life"] else self.alpha_bol
        efficiency = solar["pv_efficiency_eol"] if case["end_of_life"] else solar["pv_efficiency_bol"]
        solar_flux = solar[case["solar_flux"] + "_W_m2"]
        direct = solar_flux * self.face_areas * np.maximum(normals @ sun_body, 0.0) * sunlit
        earth_view = earth_geometry * np.maximum(normals @ earth_body, 0.0)
        albedo = (solar_flux * solar["albedo_coefficient"] * phase * earth_view
                  * self.face_areas * alpha * sunlit)
        earth = solar["earth_ir_W_m2"] * earth_view * self.face_areas * self.emissivity
        space_view = 1.0 - earth_view
        space_view[self.osr] *= space_view_multiplier
        emission = SIGMA * self.emissivity * self.face_areas * space_view

        def sum_by_node(values):
            return np.bincount(self.face_index, weights=values, minlength=self.size)

        return Boundary(
            sum_by_node(alpha * direct), sum_by_node(albedo), sum_by_node(earth),
            sum_by_node(efficiency * direct * self.front), sum_by_node(emission), sunlit,
        )

    def forcing(self, case, heater_W, extra_W=None):
        internal = self.modes[case["mode"]].copy()
        if extra_W:
            internal += self.vector(extra_W)
        internal[self.heater_index] += heater_W
        return internal

    def radiation_to_space(self, temperature, environment):
        return environment.emission_W_K4 * (temperature**4 - self.space_to_fourth)

    def residual(self, temperature, environment, internal):
        return (internal + environment.net_W - self.conduction @ temperature
                - self.radiation @ (temperature**4)
                - self.radiation_to_space(temperature, environment))

    def solve(self, environment, internal, previous=None, dt=None, initial=None):
        """Newton steady solution or one backward Euler step, with a watt residual."""
        temperature = (np.full(self.size, 290.0) if initial is None
                       else np.array(initial, dtype=float).copy())
        if dt is not None and dt <= 0:
            raise ValueError("Time step must be positive.")
        storage = self.capacity / dt if dt is not None else np.zeros(self.size)
        history = previous if previous is not None else np.zeros(self.size)
        thermal_jacobian = self.conduction + np.diag(storage)
        radiative_jacobian = self.radiation + np.diag(environment.emission_W_K4)

        def residual(value):
            return self.residual(value, environment, internal) - storage * (value - history)

        for iteration in range(1, 101):
            error = residual(temperature)
            norm = float(np.max(np.abs(error)))
            if norm <= RESIDUAL_TOLERANCE_W:
                return temperature, iteration - 1, norm
            jacobian = thermal_jacobian + radiative_jacobian * (4.0 * temperature**3)[None, :]
            update = np.linalg.solve(jacobian, error)
            for power in range(16):
                candidate = temperature + update / 2**power
                if np.all(candidate > 0.0) and np.max(np.abs(residual(candidate))) < norm:
                    temperature = candidate
                    break
            else:
                raise RuntimeError("Newton step could not decrease the thermal balance residual.")
        raise RuntimeError("Thermal balance did not converge after 100 Newton iterations.")

    def steady(self, case, *, heater=True, face_on=False, space_view_multiplier=1.0, extra_W=None):
        environment = self.environment(case, face_on=face_on, space_view_multiplier=space_view_multiplier)

        def solve_at(watts, initial=None):
            loads = self.forcing(case, watts, extra_W)
            temperature, iterations, error = self.solve(environment, loads, initial=initial)
            return temperature, watts, loads, iterations, error

        solution = solve_at(0.0)
        if heater and self.rating > 0 and solution[0][self.heater_index] < self.on_K:
            full = solve_at(self.rating, solution[0])
            solution = full
            if full[0][self.heater_index] > self.on_K:
                low, high = 0.0, self.rating
                for _ in range(32):
                    solution = solve_at((low + high) / 2.0, solution[0])
                    miss = solution[0][self.heater_index] - self.on_K
                    if abs(miss) < 1e-4:
                        break
                    if miss < 0:
                        low = solution[1]
                    else:
                        high = solution[1]
        temperature, watts, internal, iterations, max_error = solution
        emitted = float(self.radiation_to_space(temperature, environment).sum())
        ext = float(environment.net_W.sum())
        return {
            "temperatures_C": dict(zip(self.names, (temperature - CELSIUS_OFFSET).tolist())),
            "internal_W": float(internal.sum()), "absorbed_solar_W": float(environment.solar_W.sum()),
            "absorbed_albedo_W": float(environment.albedo_W.sum()),
            "absorbed_earth_ir_W": float(environment.earth_ir_W.sum()),
            "pv_export_W": float(environment.pv_W.sum()), "environment_net_W": ext,
            "rejected_W": emitted, "global_residual_W": float(internal.sum() + ext - emitted),
            "max_node_residual_W": max_error, "newton_iterations": iterations, "heater_W": watts,
            "mode_electrical_W": float(internal.sum() + self.config["mode_exported_rf_W"][case["mode"]]),
            "sunlit": environment.sunlit,
        }

    def eclipse(self, *, heater=True, dt=None, shadow_extra_W=None):
        """Simulate 72 minutes of design shadow followed by a sunlight recovery."""
        cfg = self.config["eclipse"]
        step = float(cfg["dt_s"] if dt is None else dt)
        if step <= 0:
            raise ValueError("Time step must be positive.")
        end = float(cfg["duration_s"])
        finish = end + float(cfg["recovery_s"])
        case = {"day": cfg["day"], "phase_deg": cfg["pre_entry_phase_deg"],
                "solar_flux": "equinox", "end_of_life": False,
                "shadow": False, "mode": cfg["sunlight_mode"]}
        original = self.steady(case)
        initial = np.array(list(original["temperatures_C"].values())) + CELSIUS_OFFSET
        temperature = initial.copy()
        heater_on = heater and 0 < original["heater_W"]
        eclipse_Wh = 0.0
        worst_step_W = 0.0
        net_energy_J = 0.0
        time = 0.0
        exit_angle = 180.0 + math.degrees(math.asin(math.sqrt(earth_geometry)))
        max_electrical = original["mode_electrical_W"]

        def row(elapsed, watts):
            return [elapsed, watts, *(temperature - CELSIUS_OFFSET)]

        records = [row(0.0, self.rating if heater_on else 0.0)]
        while time < finish:
            shadow = time < end
            delta = min(step, (end if shadow else finish) - time)
            time += delta
            case["shadow"] = shadow
            case["mode"] = cfg["shadow_mode"] if shadow else cfg["sunlight_mode"]
            elapsed = time if shadow else time - end
            case["phase_deg"] = (180.0 + (elapsed - end / 2.0) * 360.0 / T2
                                 if shadow else exit_angle + elapsed * 360.0 / T2)
            if heater:
                if temperature[self.heater_index] <= self.on_K:
                    heater_on = True
                elif temperature[self.heater_index] >= self.off_K:
                    heater_on = False
            else:
                heater_on = False
            watts = self.rating if heater_on else 0.0
            internal = self.forcing(case, watts, shadow_extra_W if shadow else None)
            environment = self.environment(case)
            temperature, _, balance = self.solve(environment, internal, previous=temperature,
                                                dt=delta, initial=temperature)
            rejected = self.radiation_to_space(temperature, environment).sum()
            net_energy_J += delta * (internal.sum() + environment.net_W.sum() - rejected)
            if shadow:
                eclipse_Wh += watts * delta / 3600.0
            max_electrical = max(max_electrical, internal.sum() + self.config["mode_exported_rf_W"][case["mode"]])
            worst_step_W = max(worst_step_W, balance)
            records.append(row(time, watts))

        results = np.asarray(records)
        shadow_states = results[results[:, 0] <= end, 2:]
        return {
            "rows": records, "shadow_minimum_C": dict(zip(self.names, shadow_states.min(axis=0).tolist())),
            "shadow_end_C": dict(zip(self.names, shadow_states[-1].tolist())),
            "initial_C": original["temperatures_C"],
            "heater_energy_in_shadow_Wh": eclipse_Wh, "max_node_residual_W": worst_step_W,
            "energy_residual_J": float(self.capacity @ (temperature - initial) - net_energy_J),
            "max_mode_electrical_W": float(max_electrical),
        }


def load_model(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return Network(json.load(stream))
