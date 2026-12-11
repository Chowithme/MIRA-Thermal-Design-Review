"""Run the MIRA v2 design-case matrix and export traceable results."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

from mira_model import DEFAULT_CONFIG, SIGMA, Network, load_model
from Orbit_Therm_Env import eclipse_duration


def radiator_check():
    """Independent one-surface sizing check from the earlier team review."""
    flux = 1414.0
    angle_factor = np.sin(np.deg2rad(23.4))
    earth, albedo = 5.4, 10.0
    area, power, target = 0.40, 100.0, 300.0

    def required(alpha, emissivity, projection):
        irradiance = alpha * (flux * projection + albedo) + emissivity * earth
        return float(power / (emissivity * SIGMA * (target**4 - 3**4) - irradiance))

    absorbed = area * (0.15 * (flux * angle_factor + albedo) + 0.80 * earth)
    temp = ((power + absorbed) / (0.80 * SIGMA * area) + 3**4)**0.25 - 273.15
    return {
        "osr_eol_area_m2": required(.15, .80, angle_factor),
        "osr_bol_area_m2": required(.08, .80, angle_factor),
        "generic_white_eol_area_m2": required(.35, .90, angle_factor),
        "osr_face_on_area_m2": required(.15, .80, 1.0),
        "temperature_at_0_40_m2_C": float(temp),
        "absorbed_W": float(absorbed), "rejected_W": float(power + absorbed),
        "bare_23_W_mount_drop_K": 23.0 / (341.0 * .015),
        "graphite_23_W_mount_drop_K": 23.0 / (605.0 * .015),
    }


def with_changes(model, *, area=None, emissivity=None, rating=None, battery_conductance=None):
    config = deepcopy(model.config)
    if area is not None or emissivity is not None:
        for patch, blanket in (("rad_n", "mli_ny"), ("rad_s", "mli_py")):
            facing = {face["node"]: face for face in config["faces"]}
            patch_face, blanket_face = facing[patch], facing[blanket]
            if area is not None:
                old_area = patch_face["area_m2"]
                patch_face["area_m2"] = area / 2.0
                blanket_face["area_m2"] += old_area - area / 2.0
                for link in config["internal_radiation_effective_m2"]:
                    if blanket in link[:2]:
                        link[2] = .03 * blanket_face["area_m2"]
            if emissivity is not None:
                patch_face["emissivity"] = emissivity
    if rating is not None:
        config["heater"]["rating_W"] = rating
    if battery_conductance is not None:
        for link in config["conduction_W_K"]:
            if set(link[:2]) == {"battery", "deck"}:
                link[2] = battery_conductance
    return Network(config)


def bake_summary(model):
    cases = {case["id"]: case for case in model.config["cases"]}
    steady = {name: model.steady(case) for name, case in cases.items()}
    hot = cases["hot_operational"]
    cold = cases["cold_survival"]
    eclipse = model.eclipse()
    finer = model.eclipse(dt=model.config["eclipse"]["dt_s"] / 2)
    off = model.eclipse(heater=False)
    five_W = with_changes(model, rating=5).eclipse()
    lo_G = with_changes(model, battery_conductance=.10).eclipse()
    hi_G = with_changes(model, battery_conductance=.25).eclipse()
    extra = model.eclipse(shadow_extra_W={"trackers": 4})
    comparison = {key: model.steady(hot, **opts) for key, opts in {
        "face_on_sun": {"face_on": True},
        "radiator_space_view_85_percent": {"space_view_multiplier": .85},
        "additional_20_W_radio": {"extra_W": {"radio": 20}}
    }.items()}
    comparison["osr_emissivity_0_72"] = with_changes(model, emissivity=.72).steady(hot)
    comparison["area_0_55_hot"] = with_changes(model, area=.55).steady(hot)
    comparison["area_0_55_dark"] = with_changes(model, area=.55).steady(cold)
    return {
        "node_count": model.size,
        "circular_zero_beta_eclipse_min": eclipse_duration(0) / 60,
        "cases": steady, "radiator_hand_check": radiator_check(),
        "transient": {key: {name: data for name, data in result.items() if name != "rows"}
                      for key, result in {
                          "baseline": eclipse, "half_step": finer, "heater_disabled_at_entry": off,
                          "five_watt_heater": five_W, "battery_G_low": lo_G,
                          "battery_G_high": hi_G, "tracker_four_W_in_shadow": extra,
                      }.items()},
        "sensitivity": comparison,
    }, eclipse, off


def write_outputs(model, summary, eclipse, off, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (directory / "steady_temperatures.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "node", "temperature_C"])
        for name, result in summary["cases"].items():
            writer.writerows((name, node, f"{temp:.5f}") for node, temp in result["temperatures_C"].items())
    for name, result in (("eclipse", eclipse), ("eclipse_heater_disabled", off)):
        with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s", "battery_heater_W", *(f"{node}_C" for node in model.names)])
            writer.writerows([f"{float(value):.6f}" for value in row] for row in result["rows"])


def plot_eclipse(model, eclipse, off, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline = np.asarray(eclipse["rows"])
    disabled = np.asarray(off["rows"])
    fig, ax = plt.subplots(figsize=(9.2, 4.2), layout="constrained")
    duration = model.config["eclipse"]["duration_s"] / 60
    ax.axvspan(0, duration, facecolor="#e5edf4", zorder=0, label="Design eclipse")
    battery_i = model.index["battery"] + 2
    tracker_i = model.index["trackers"] + 2
    ax.plot(baseline[:, 0] / 60, baseline[:, battery_i], color="#005b79", linewidth=2.4, label="Battery, 10 W thermostat")
    ax.plot(disabled[:, 0] / 60, disabled[:, battery_i], color="#a75412", linewidth=2.2, linestyle="--", label="Battery, heater disabled at entry")
    ax.plot(baseline[:, 0] / 60, baseline[:, tracker_i], color="#563278", linewidth=2.0, label="Tracker pair, baseline")
    ax.axhline(-30, color="#563278", linewidth=1.0, linestyle=":", label="Tracker proxy survival minimum")
    ax.set(xlabel="Time since design eclipse entry (min)", ylabel="Lumped node temperature (°C)")
    ax.set_xlim(0, baseline[-1, 0] / 60)
    ax.grid(axis="y", alpha=.24)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.savefig(output / "mira_eclipse.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--plots", action="store_true", help="Export a PNG using Matplotlib")
    args = parser.parse_args()
    model = load_model(args.config)
    summary, eclipse, off = bake_summary(model)
    write_outputs(model, summary, eclipse, off, args.out)
    if args.plots:
        plot_eclipse(model, eclipse, off, args.out)
    print(f"{model.size} nodes, {len(summary['cases'])} steady cases, one eclipse and recovery timeline")
    for name, case in summary["cases"].items():
        print(f"{name:18s} battery {case['temperatures_C']['battery']:7.2f} °C; "
              f"heat balance residual {case['global_residual_W']:+.2e} W")
    print(f"Eclipse battery minimum {eclipse['shadow_minimum_C']['battery']:.2f} °C; "
          f"battery heater {eclipse['heater_energy_in_shadow_Wh']:.2f} Wh")
    print(f"Results written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
