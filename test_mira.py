"""Checks for the repaired legacy path and the MIRA v2 screening run."""

import math
import unittest

import numpy as np

from Orbit_Therm_Env import Re, T2, compute_orbit_loads, eclipse_duration, r2
from Radiative_Heat_Transfer import solve_steady_state_with_radiosity
from Therm_Inner_Distribution import solve_all_inner_surfaces
from mira_model import load_model
from run_mira import radiator_check
from surfaces import inner_surfaces, surfaces
from thermal_inputs import build_coupled_conductance_matrix, select_heat_load


class LegacyTests(unittest.TestCase):
    def test_environment_scalar_and_series_agree(self):
        self.assertEqual(select_heat_load(8.0, "cold"), 8.0)
        self.assertEqual(select_heat_load({"net": [7, 8, 9]}, "cold"), 7.0)
        with self.assertRaises(ValueError):
            select_heat_load({"net": []}, "hot")

    def test_circular_eclipse_and_shadow(self):
        self.assertAlmostEqual(eclipse_duration(0.0), T2 / math.pi * math.asin(Re / r2))
        self.assertEqual(eclipse_duration(math.radians(15)), 0.0)
        orbit = compute_orbit_loads(day=80, n_points=361)
        self.assertTrue(orbit["eclipse"].any())
        for face in orbit["results"].values():
            for term in ("direct", "albedo"):
                self.assertTrue(np.all(face[term][orbit["eclipse"]] == 0.0))
        self.assertGreater(orbit["results"]["MLI +Z"]["earth_ir"][180], 0.0)

    def test_legacy_case_handoff_runs_both_cases(self):
        cases = [solve_all_inner_surfaces(case, day=80, Nx=4, Ny=4, Nx_outer=5, Ny_outer=5)
                 for case in ("hot", "cold")]
        for result in cases:
            self.assertLess(abs(result["residual"]), 1e-4)
            self.assertTrue(np.isfinite(list(result["T_network"].values())).all())
        self.assertNotEqual(cases[0]["loads"], cases[1]["loads"])

    def test_back_side_link_references_active_face(self):
        names, matrix = build_coupled_conductance_matrix({**surfaces, **inner_surfaces})
        self.assertAlmostEqual(matrix[names.index("Rubber Insulator (+X RW)"),
                                      names.index("MLI +X")], 0.5)

    def test_radiosity_accepts_scalar_load_without_mesh_dependencies(self):
        outer = {"skin": {"area": 1.0, "epsilon": 0.8}}
        solution = solve_steady_state_with_radiosity(
            outer, {}, {"skin": 100.0}, inner_view_factors=np.empty((0, 0)))
        self.assertTrue(solution["converged"])
        self.assertLess(solution["max_abs_balance_W"], 1e-5)


class MiraV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.cases = {case["id"]: case for case in cls.model.config["cases"]}

    def test_pairwise_links_cancel(self):
        for matrix in (self.model.conduction, self.model.radiation):
            np.testing.assert_allclose(matrix, matrix.T)
            np.testing.assert_allclose(matrix.sum(axis=0), 0.0, atol=1e-12)

    def test_global_and_nodal_balance_for_all_cases(self):
        for case in self.cases.values():
            with self.subTest(case=case["id"]):
                result = self.model.steady(case)
                self.assertLess(result["max_node_residual_W"], 1e-7)
                self.assertLess(abs(result["global_residual_W"]), 1e-6)

    def test_eclipse_reduces_battery_temperature_and_energy_closes(self):
        normal = self.model.eclipse()
        disabled = self.model.eclipse(heater=False)
        fine = self.model.eclipse(dt=7.5)
        self.assertEqual(normal["initial_C"], disabled["initial_C"])
        self.assertGreater(normal["heater_energy_in_shadow_Wh"], 0.0)
        self.assertEqual(disabled["heater_energy_in_shadow_Wh"], 0.0)
        self.assertGreater(normal["shadow_minimum_C"]["battery"],
                           disabled["shadow_minimum_C"]["battery"])
        self.assertLess(abs(normal["energy_residual_J"]), 0.01)
        self.assertLess(abs(normal["shadow_minimum_C"]["battery"] -
                            fine["shadow_minimum_C"]["battery"]), 0.15)

    def test_independent_radiator_equilibrium(self):
        check = radiator_check()
        self.assertAlmostEqual(check["osr_eol_area_m2"], 0.36051, places=5)
        self.assertAlmostEqual(check["temperature_at_0_40_m2_C"], 21.097, places=3)


if __name__ == "__main__":
    unittest.main()
