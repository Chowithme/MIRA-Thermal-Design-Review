"""Radiative heat transfer for the spacecraft thermal network.

This module adds a gray, diffuse radiosity model to the conductance network
in ``Therm_Inner_Surfaces.py``.

The geometry scope is deliberately limited to ``inner_surfaces``.  Each inner
component is represented by an axis-oriented rectangular prism whose center is
placed on the face named by ``mounted_to``.  View factors between the prism
surfaces are reduced to component-to-component view factors.  Any view that is
not occupied by another modeled inner component is assigned to that component's
mounted outer surface.  This closure is what allows the thermal balance to
include all outer and inner nodes without pretending that the outer geometry
was resolved by PyViewFactor.

For opaque, gray, diffuse surfaces:

    J = E + rho G
    E = eps * sigma * T**4
    G = F @ J + f_space * sigma * T_inf**4

so the radiosity matrix at a fixed temperature is:

    (I - diag(rho) @ F) J
        = E + diag(rho) @ f_space * sigma * T_inf**4

The steady-state thermal balance solved here is, for every surface i,

    Q_input_i + sum_j G_ij (T_j - T_i) - Q_rad_i = 0

where ``Q_rad_i = A_i (J_i - G_i)`` is positive when the surface loses heat.
The nonlinear temperature dependence is handled with a Newton iteration using
the exact derivative of the radiosity solve.

Dependencies for geometry/view factors:

    pip install pyvista pyviewfactor

The radiosity and balance routines can also be tested without those optional
packages by passing an ``inner_view_factors`` matrix directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import re
import pyvista as pv
import pyviewfactor as pvf

import numpy as np


SIGMA = 5.670374419e-8

try:  # Optional until geometry/view factors are requested.
    import pyvista as pv
except ImportError:  # pragma: no cover - exercised only in minimal installs.
    pv = None

try:  # Optional until geometry/view factors are requested.
    import pyviewfactor as pvf
except ImportError:  # pragma: no cover - exercised only in minimal installs.
    pvf = None


@dataclass
class InnerGeometry:
    """Inner component geometry and the cell ownership information."""

    meshes: dict[str, object]
    scene: object
    cell_ranges: dict[str, np.ndarray]
    centers: dict[str, np.ndarray]


@dataclass
class ViewFactorModel:
    """View factors and closure diagnostics for the all-surface model."""

    names: list[str]
    inner_names: list[str]
    outer_names: list[str]
    matrix: np.ndarray
    inner_matrix: np.ndarray
    space_closure: np.ndarray
    inner_closure: dict[str, float]
    outer_closure_scaling: dict[str, float]
    surface_areas: dict[str, float]


def _require_geometry_dependencies() -> None:
    if pv is None or pvf is None:
        raise ImportError(
            "PyVista and PyViewFactor are required to build geometry/view factors. "
            "Install them with: pip install pyvista pyviewfactor"
        )


def _unit(vector: Iterable[float]) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("A surface normal cannot be the zero vector.")
    return vector / norm


def _surface_dimensions(props: dict, name: str) -> tuple[float, float, float]:
    try:
        length_x = float(props["Lx"])
        length_y = float(props["Ly"])
        thickness = float(props.get("thickness", props.get("L")))
    except (KeyError, TypeError):
        raise KeyError(
            f"Inner surface '{name}' needs Lx, Ly, and thickness (or L)."
        ) from None
    if min(length_x, length_y, thickness) <= 0.0:
        raise ValueError(f"Dimensions for '{name}' must all be positive.")
    return length_x, length_y, thickness


def _face_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tangent u, tangent v, and outward normal with u x v = normal."""
    normal = _unit(normal)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, normal))) > 0.90:
        reference = np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(reference, normal))
    v = _unit(np.cross(normal, u))
    return u, v, normal


def _outer_face_center(
    outer_name: str,
    outer_surfaces: dict[str, dict],
    body_dimensions: Iterable[float],
    body_center: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    if outer_name not in outer_surfaces:
        raise KeyError(
            f"Mounted outer surface '{outer_name}' is not present in outer_surfaces."
        )
    half_lengths = 0.5 * np.asarray(tuple(body_dimensions), dtype=float)
    if half_lengths.shape != (3,) or np.any(half_lengths <= 0.0):
        raise ValueError("body_dimensions must be three positive lengths (x, y, z).")

    normal = _unit(outer_surfaces[outer_name]["normal"])
    # The current surface dictionary uses axis-aligned face normals.  This
    # expression also remains valid for a unit normal that is not axis-aligned.
    center = np.asarray(body_center, dtype=float) + half_lengths * normal
    return center, normal


def _resolve_mount_name(
    mounted_to: str,
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
) -> str:
    """Resolve a directional legacy name to the current surface dictionary."""
    if mounted_to in outer_surfaces or mounted_to in inner_surfaces:
        return mounted_to
    directions = re.findall(r"[+-][XYZ]", mounted_to.upper())
    candidates = [
        name
        for name, props in outer_surfaces.items()
        if "mounted_to" not in props
        and any(direction in name for direction in directions)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(
        f"Mounted surface '{mounted_to}' is not present and could not be resolved."
    )


def _root_outer_mount(
    inner_name: str,
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
) -> str:
    """Follow nested mounted_to links until the supporting outer face."""
    current = inner_name
    visited: set[str] = set()
    while current in inner_surfaces:
        if current in visited:
            raise ValueError(f"Cycle detected in mounted_to links at '{current}'.")
        visited.add(current)
        current = _resolve_mount_name(
            inner_surfaces[current]["mounted_to"], outer_surfaces, inner_surfaces
        )
    if current not in outer_surfaces:
        raise KeyError(f"Could not resolve '{inner_name}' to an outer surface.")
    return current


def _rectangular_prism(
    center: np.ndarray,
    length_x: float,
    length_y: float,
    thickness: float,
    outward_normal: np.ndarray,
):
    """Create a six-quad PolyData prism with outward-facing cell normals."""
    u, v, n = _face_basis(outward_normal)
    hu, hv, ht = length_x / 2.0, length_y / 2.0, thickness / 2.0

    points = np.array(
        [
            center - hu * u - hv * v - ht * n,
            center + hu * u - hv * v - ht * n,
            center + hu * u + hv * v - ht * n,
            center - hu * u + hv * v - ht * n,
            center - hu * u - hv * v + ht * n,
            center + hu * u - hv * v + ht * n,
            center + hu * u + hv * v + ht * n,
            center - hu * u + hv * v + ht * n,
        ],
        dtype=float,
    )

    # VTK face encoding is [number_of_points, p0, p1, ...].
    faces = np.array(
        [
            4, 0, 3, 2, 1,  # -normal face
            4, 4, 5, 6, 7,  # +normal face
            4, 0, 1, 5, 4,  # -v face
            4, 1, 2, 6, 5,  # +u face
            4, 2, 3, 7, 6,  # +v face
            4, 3, 0, 4, 7,  # -u face
        ],
        dtype=np.int64,
    )
    return pv.PolyData(points, faces)


def build_inner_geometry(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    body_dimensions: Iterable[float] = (1.27, 1.1684, 0.508),
    body_center: Iterable[float] = (0.0, 0.0, 0.0),
    wall_standoff: float = 0.0,
) -> InnerGeometry:
    """Build only the inner component prisms.

    ``body_dimensions`` is an explicit spacecraft envelope because the current
    surface dictionary contains panel dimensions that do not form one perfectly
    consistent rectangular bus.  Override it when the bus envelope is known.
    The component center is placed just inside the mounted face, at
    ``face_center - normal * (thickness/2 + wall_standoff)``.
    """
    _require_geometry_dependencies()
    if wall_standoff < 0.0:
        raise ValueError("wall_standoff must be non-negative.")

    meshes: dict[str, object] = {}
    centers: dict[str, np.ndarray] = {}
    normals: dict[str, np.ndarray] = {}
    thicknesses: dict[str, float] = {}
    visiting: set[str] = set()

    def place_component(name: str) -> None:
        """Place a component, resolving nested mounted_to relationships."""
        if name in meshes:
            return
        if name in visiting:
            raise ValueError(f"Cycle detected in mounted_to links at '{name}'.")
        if name not in inner_surfaces:
            raise KeyError(f"Unknown inner surface '{name}'.")
        visiting.add(name)
        props = inner_surfaces[name]
        mounted_to = props.get("mounted_to")
        if not mounted_to:
            raise KeyError(f"Inner surface '{name}' needs a mounted_to entry.")
        mounted_to = _resolve_mount_name(mounted_to, outer_surfaces, inner_surfaces)

        length_x, length_y, thickness = _surface_dimensions(props, name)
        if mounted_to in outer_surfaces:
            face_center, normal = _outer_face_center(
                mounted_to, outer_surfaces, body_dimensions, body_center
            )
        elif mounted_to in inner_surfaces:
            # The connected face of a mounted inner component is its inward
            # face. The component's normal points back toward its own mount.
            place_component(mounted_to)
            mount_normal = normals[mounted_to]
            face_center = centers[mounted_to] - mount_normal * (
                thicknesses[mounted_to] / 2.0
            )
            normal = mount_normal
        else:
            raise KeyError(
                f"Mounted surface '{mounted_to}' for '{name}' is neither an "
                "outer surface nor an inner component."
            )

        center = face_center - normal * (thickness / 2.0 + wall_standoff)
        meshes[name] = _rectangular_prism(
            center, length_x, length_y, thickness, normal
        )
        centers[name] = center
        normals[name] = normal
        thicknesses[name] = thickness
        visiting.remove(name)

    for name in inner_surfaces:
        place_component(name)

    if not meshes:
        raise ValueError("inner_surfaces is empty; no geometry can be created.")

    scene = pv.merge(list(meshes.values()), merge_points=False)
    cell_ranges: dict[str, np.ndarray] = {}
    offset = 0
    for name, mesh in meshes.items():
        cell_ranges[name] = np.arange(offset, offset + mesh.n_cells, dtype=int)
        offset += mesh.n_cells

    return InnerGeometry(meshes, scene, cell_ranges, centers)


def _cell_areas(scene) -> np.ndarray:
    sizes = scene.compute_cell_sizes(length=False, area=True, volume=False)
    return np.asarray(sizes.cell_data["Area"], dtype=float)


def _as_bool_visibility(result) -> bool:
    if isinstance(result, tuple):
        return bool(result[0])
    return bool(result)


def _cell_view_factor_matrix(scene, strict_visibility: bool, strict_obstruction: bool):
    """Get a cell-level matrix in source-row convention: F[i, j] = i -> j."""
    matrix_function = getattr(pvf, "compute_viewfactor_matrix", None)
    if matrix_function is not None:
        try:
            raw = matrix_function(
                scene,
                obstacles=scene,
                strict_visibility=strict_visibility,
                strict_obstruction=strict_obstruction,
            )
        except TypeError:
            # Compatibility with older pyviewfactor releases.
            try:
                raw = matrix_function(scene)
            except TypeError:
                raw = None
        if raw is not None:
            raw = np.asarray(raw, dtype=float)
            if raw.shape == (scene.n_cells, scene.n_cells):
                # PyViewFactor's matrix convention is F[receiver, emitter].
                return np.nan_to_num(raw.T, nan=0.0)

    # Compatibility fallback for releases without the full-matrix routine.
    matrix = np.zeros((scene.n_cells, scene.n_cells), dtype=float)
    for source_id in range(scene.n_cells):
        source = pvf.fc_unstruc2poly(scene.extract_cells(source_id))
        for target_id in range(scene.n_cells):
            if source_id == target_id:
                continue
            target = pvf.fc_unstruc2poly(scene.extract_cells(target_id))
            if not _as_bool_visibility(pvf.get_visibility(target, source)):
                continue
            matrix[source_id, target_id] = float(pvf.compute_viewfactor(target, source))
    return matrix


def _symmetrize_by_reciprocity(
    matrix: np.ndarray, areas: np.ndarray, tol: float = 1e-10
) -> np.ndarray:
    """Enforce A_i F_ij = A_j F_ji while preserving the computed average."""
    out = np.maximum(np.asarray(matrix, dtype=float), 0.0).copy()
    np.fill_diagonal(out, 0.0)
    for i in range(out.shape[0]):
        for j in range(i + 1, out.shape[1]):
            exchanged = 0.5 * (areas[i] * out[i, j] + areas[j] * out[j, i])
            out[i, j] = exchanged / areas[i]
            out[j, i] = exchanged / areas[j]
    out[out < tol] = 0.0
    return out


def _attach_inner_closure(
    full: np.ndarray,
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    outer_names: list[str],
    inner_names: list[str],
    inner_area_map: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Attach missing inner view to support walls and enforce reciprocity."""
    names = outer_names + inner_names
    index = {name: i for i, name in enumerate(names)}
    inner_ids = [index[name] for name in inner_names]
    outer_ids = [index[name] for name in outer_names]
    areas = {
        name: float(outer_surfaces[name]["area"]) for name in outer_names
    }
    areas.update(
        {
            name: float(
                (inner_area_map or {}).get(name, inner_surfaces[name]["area"])
            )
            for name in inner_names
        }
    )

    support_for: dict[str, str] = {}
    for inner_name in inner_names:
        support_for[inner_name] = _root_outer_mount(
            inner_name, outer_surfaces, inner_surfaces
        )
        inner_id = index[inner_name]
        outer_id = index[support_for[inner_name]]
        closure = max(0.0, 1.0 - float(full[inner_id, inner_ids].sum()))
        full[inner_id, outer_id] = closure

    outer_scaling: dict[str, float] = {}
    for outer_name, outer_id in zip(outer_names, outer_ids):
        attached = [
            index[inner_name]
            for inner_name in inner_names
            if support_for[inner_name] == outer_name
            and full[index[inner_name], outer_id] > 0.0
        ]
        requested = sum(
            areas[inner_names[inner_ids.index(inner_id)]]
            * full[inner_id, outer_id]
            / areas[outer_name]
            for inner_id in attached
        )
        scale = min(1.0, 1.0 / requested) if requested > 1.0 else 1.0
        outer_scaling[outer_name] = scale
        for inner_id in attached:
            full[inner_id, outer_id] *= scale

    # The scaling above makes an overfull outer face a valid enclosure row.
    for inner_name in inner_names:
        inner_id = index[inner_name]
        outer_name = support_for[inner_name]
        outer_id = index[outer_name]
        full[outer_id, inner_id] += (
            areas[inner_name] * full[inner_id, outer_id] / areas[outer_name]
        )

    inner_closure = {
        name: float(full[index[name], index[support_for[name]]])
        for name in inner_names
    }
    return inner_closure, outer_scaling


def build_view_factor_model(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    geometry: InnerGeometry,
    strict_visibility: bool = False,
    strict_obstruction: bool = False,
    reciprocity_tolerance: float = 1e-8,
) -> ViewFactorModel:
    """Aggregate PyViewFactor's cell matrix and close it to outer surfaces."""
    inner_names = list(inner_surfaces)
    outer_names = list(outer_surfaces)
    names = outer_names + inner_names
    name_to_id = {name: i for i, name in enumerate(names)}
    inner_count = len(inner_names)
    outer_count = len(outer_names)

    cell_matrix = _cell_view_factor_matrix(
        geometry.scene, strict_visibility, strict_obstruction
    )
    areas = _cell_areas(geometry.scene)

    component_areas = np.array(
        [sum(areas[geometry.cell_ranges[name]]) for name in inner_names], dtype=float
    )
    component_matrix = np.zeros((inner_count, inner_count), dtype=float)
    for i, source_name in enumerate(inner_names):
        source_cells = geometry.cell_ranges[source_name]
        for j, target_name in enumerate(inner_names):
            target_cells = geometry.cell_ranges[target_name]
            component_matrix[i, j] = np.sum(
                areas[source_cells, None] * cell_matrix[np.ix_(source_cells, target_cells)]
            ) / component_areas[i]

    component_matrix = _symmetrize_by_reciprocity(
        component_matrix, component_areas
    )
    row_sum = component_matrix.sum(axis=1)
    if np.any(row_sum > 1.0 + reciprocity_tolerance):
        bad = inner_names[int(np.argmax(row_sum))]
        raise ValueError(
            f"Computed inner view factors for '{bad}' sum to {row_sum.max():.6f} > 1. "
            "Check prism placement, normals, or the body envelope."
        )

    full = np.zeros((len(names), len(names)), dtype=float)
    inner_ids = [name_to_id[name] for name in inner_names]
    outer_ids = [name_to_id[name] for name in outer_names]
    for i, full_i in enumerate(inner_ids):
        for j, full_j in enumerate(inner_ids):
            full[full_i, full_j] = component_matrix[i, j]

    inner_closure, outer_closure_scaling = _attach_inner_closure(
        full,
        outer_surfaces,
        inner_surfaces,
        outer_names,
        inner_names,
        inner_area_map=dict(zip(inner_names, component_areas)),
    )

    space_closure = 1.0 - full.sum(axis=1)
    if np.any(space_closure < -reciprocity_tolerance):
        bad_id = int(np.argmin(space_closure))
        raise ValueError(
            f"All-surface view factors for '{names[bad_id]}' sum to "
            f"{full[bad_id].sum():.6f} > 1. Increase the modeled outer-face area "
            "or reduce the attached inner geometry."
        )
    space_closure = np.clip(space_closure, 0.0, 1.0)
    return ViewFactorModel(
        names,
        inner_names,
        outer_names,
        full,
        component_matrix,
        space_closure,
        inner_closure,
        outer_closure_scaling,
        {
            **{name: float(outer_surfaces[name]["area"]) for name in outer_names},
            **dict(zip(inner_names, component_areas)),
        },
    )


def build_view_factor_model_from_inner_matrix(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    inner_matrix: np.ndarray,
    reciprocity_tolerance: float = 1e-8,
) -> ViewFactorModel:
    """Build the all-surface closure from a supplied inner component matrix."""
    inner_names = list(inner_surfaces)
    outer_names = list(outer_surfaces)
    names = outer_names + inner_names
    if np.asarray(inner_matrix).shape != (len(inner_names), len(inner_names)):
        raise ValueError(
            f"inner_matrix must have shape {(len(inner_names), len(inner_names))}."
        )

    component_matrix = np.maximum(np.asarray(inner_matrix, dtype=float), 0.0).copy()
    np.fill_diagonal(component_matrix, 0.0)
    row_sum = component_matrix.sum(axis=1)
    if np.any(row_sum > 1.0 + reciprocity_tolerance):
        raise ValueError("The supplied inner view-factor matrix has a row sum above 1.")

    index = {name: i for i, name in enumerate(names)}
    full = np.zeros((len(names), len(names)), dtype=float)
    for i, source_name in enumerate(inner_names):
        full[index[source_name], [index[name] for name in inner_names]] = component_matrix[i]

    inner_closure, outer_closure_scaling = _attach_inner_closure(
        full, outer_surfaces, inner_surfaces, outer_names, inner_names
    )

    space_closure = 1.0 - full.sum(axis=1)
    if np.any(space_closure < -reciprocity_tolerance):
        raise ValueError("The all-surface view-factor matrix has a row sum above 1.")
    return ViewFactorModel(
        names,
        inner_names,
        outer_names,
        full,
        component_matrix,
        np.clip(space_closure, 0.0, 1.0),
        inner_closure,
        outer_closure_scaling,
        {
            **{name: float(outer_surfaces[name]["area"]) for name in outer_names},
            **{name: float(inner_surfaces[name]["area"]) for name in inner_names},
        },
    )


def _coupled_conductance_matrix(all_surfaces: dict[str, dict]) -> tuple[list[str], np.ndarray]:
    names = list(all_surfaces)
    index = {name: i for i, name in enumerate(names)}
    conductance = np.zeros((len(names), len(names)), dtype=float)
    seen_pairs: set[tuple[str, str]] = set()

    def add_link(a: str, b: str, value: float) -> None:
        if a not in index or b not in index or value <= 0.0:
            return
        i, j = index[a], index[b]
        conductance[i, j] += value
        conductance[j, i] += value

    for name, props in all_surfaces.items():
        for target, value in props.get("connections", {}).items():
            pair = tuple(sorted((name, target)))
            if pair not in seen_pairs:
                add_link(name, target, float(value))
                seen_pairs.add(pair)
        mounted_to = props.get("mounted_to")
        if mounted_to:
            mounted_to = _resolve_mount_name(mounted_to, all_surfaces, all_surfaces)
            pair = tuple(sorted((name, mounted_to)))
            if pair not in seen_pairs and mounted_to in index:
                add_link(name, mounted_to, float(props.get("hc", 0.0)) * float(props["area"]))
                seen_pairs.add(pair)
    return names, conductance


def _fixed_temperature_radiosity(
    temperatures: np.ndarray,
    emissivities: np.ndarray,
    view_factors: np.ndarray,
    space_closure: np.ndarray,
    t_inf: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reflectivity = 1.0 - emissivities
    radiosity_matrix = np.eye(len(temperatures)) - reflectivity[:, None] * view_factors
    source = (
        emissivities * SIGMA * temperatures**4
        + reflectivity * space_closure * SIGMA * t_inf**4
    )
    radiosity = np.linalg.solve(radiosity_matrix, source)
    irradiation = view_factors @ radiosity + space_closure * SIGMA * t_inf**4
    return radiosity, irradiation, radiosity_matrix


def solve_steady_state_with_radiosity(
    outer_surfaces: dict[str, dict],
    inner_surfaces: dict[str, dict],
    results: dict,
    case: str = "hot",
    t_inf: float = 3.0,
    body_dimensions: Iterable[float] = (1.27, 1.1684, 0.508),
    body_center: Iterable[float] = (0.0, 0.0, 0.0),
    wall_standoff: float = 0.0,
    inner_view_factors: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-7,
    balance_tol: float = 1e-5,
    initial_temperature: float = 290.0,
) -> dict:
    """Solve all outer and inner temperatures with radiosity and report balance.

    If ``inner_view_factors`` is omitted, PyVista/PyViewFactor geometry is
    generated and used.  Passing the matrix is useful for testing or for
    loading a previously validated view-factor calculation.
    """
    all_surfaces = {**outer_surfaces, **inner_surfaces}
    names, conductance = _coupled_conductance_matrix(all_surfaces)
    index = {name: i for i, name in enumerate(names)}
    n = len(names)

    if inner_view_factors is None:
        geometry = build_inner_geometry(
            outer_surfaces,
            inner_surfaces,
            body_dimensions=body_dimensions,
            body_center=body_center,
            wall_standoff=wall_standoff,
        )
        vf_model = build_view_factor_model(outer_surfaces, inner_surfaces, geometry)
    else:
        geometry = None
        vf_model = build_view_factor_model_from_inner_matrix(
            outer_surfaces, inner_surfaces, inner_view_factors
        )

    if vf_model.names != names:
        raise RuntimeError("View-factor and thermal-network surface ordering disagree.")

    emissivities = np.array(
        [float(all_surfaces[name].get("epsilon", all_surfaces[name].get("eps_1", 1.0))) for name in names]
    )
    areas = np.array([vf_model.surface_areas[name] for name in names])
    if np.any((emissivities <= 0.0) | (emissivities > 1.0)):
        raise ValueError("Every surface emissivity must be in the interval (0, 1].")

    heat_input = np.zeros(n, dtype=float)
    normalized_case = case.strip().lower()
    if normalized_case not in {"hot", "cold"}:
        raise ValueError("case must be 'hot' or 'cold'.")
    for name, i in index.items():
        props = all_surfaces[name]
        if name in outer_surfaces:
            if name not in results:
                raise KeyError(f"Missing environmental results for outer surface '{name}'.")
            heat_input[i] += float(
                np.max(results[name]["net"])
                if normalized_case == "hot"
                else np.min(results[name]["net"])
            )
        heat_input[i] += float(props.get("q_internal", 0.0))

    thermal_laplacian = np.diag(conductance.sum(axis=1)) - conductance
    temperatures = np.full(n, float(initial_temperature), dtype=float)
    last = None
    converged = False

    for iteration in range(1, max_iter + 1):
        radiosity, irradiation, radiosity_matrix = _fixed_temperature_radiosity(
            temperatures,
            emissivities,
            vf_model.matrix,
            vf_model.space_closure,
            t_inf,
        )
        radiative_loss = areas * (radiosity - irradiation)
        conductive_loss = thermal_laplacian @ temperatures
        residual = heat_input - conductive_loss - radiative_loss

        if np.max(np.abs(residual)) <= balance_tol:
            converged = True
            last = (radiosity, irradiation, radiative_loss, residual)
            break

        # dJ/dT = inv(I-rhoF) @ diag(4 eps sigma T^3)
        d_j_d_t = np.linalg.solve(
            radiosity_matrix,
            np.diag(4.0 * emissivities * SIGMA * temperatures**3),
        )
        d_qrad_d_t = np.diag(areas) @ (
            np.eye(n) - vf_model.matrix
        ) @ d_j_d_t
        newton_matrix = thermal_laplacian + d_qrad_d_t
        try:
            step = np.linalg.solve(newton_matrix, residual)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(newton_matrix, residual, rcond=None)[0]

        # Backtracking keeps temperatures physical and makes the balance
        # residual decrease even when the first Newton step is aggressive.
        old_norm = float(np.max(np.abs(residual)))
        damping = 1.0
        accepted = False
        while damping >= 1.0 / 128.0:
            trial = temperatures + damping * step
            if np.any(trial <= 0.0):
                damping *= 0.5
                continue
            trial_j, trial_g, _ = _fixed_temperature_radiosity(
                trial,
                emissivities,
                vf_model.matrix,
                vf_model.space_closure,
                t_inf,
            )
            trial_q = areas * (trial_j - trial_g)
            trial_residual = heat_input - thermal_laplacian @ trial - trial_q
            if np.max(np.abs(trial_residual)) < old_norm:
                temperatures = trial
                accepted = True
                break
            damping *= 0.5
        if not accepted:
            temperatures = temperatures + 0.1 * step
            temperatures = np.maximum(temperatures, 1.0)

        last = (radiosity, irradiation, radiative_loss, residual)

    if last is None:
        raise RuntimeError("The radiosity iteration did not execute.")
    radiosity, irradiation, radiative_loss, residual = last
    conductive_into = -thermal_laplacian @ temperatures
    surface_balance = heat_input + conductive_into - radiative_loss

    return {
        "temperatures": dict(zip(names, temperatures)),
        "radiosity_W_m2": dict(zip(names, radiosity)),
        "irradiation_W_m2": dict(zip(names, irradiation)),
        "radiative_loss_W": dict(zip(names, radiative_loss)),
        "conductive_net_into_W": dict(zip(names, conductive_into)),
        "heat_input_W": dict(zip(names, heat_input)),
        "surface_balance_W": dict(zip(names, surface_balance)),
        "view_factor_model": vf_model,
        "geometry": geometry,
        "iterations": iteration,
        "converged": converged,
        "max_abs_balance_W": float(np.max(np.abs(surface_balance))),
        "total_heat_input_W": float(np.sum(heat_input)),
        "total_radiative_loss_W": float(np.sum(radiative_loss)),
        "total_balance_W": float(np.sum(surface_balance)),
    }


def print_balance_report(solution: dict, sort_by: str = "name") -> None:
    """Print a compact per-surface energy balance report."""
    names = list(solution["temperatures"])
    if sort_by == "balance":
        names.sort(key=lambda name: abs(solution["surface_balance_W"][name]), reverse=True)
    print("Surface energy balance (positive balance = net heat accumulation):")
    print("Surface                              T [K]   Qin [W]   Qrad [W]  Balance [W]")
    for name in names:
        print(
            f"{name:35s} {solution['temperatures'][name]:7.2f} "
            f"{solution['heat_input_W'][name]:9.3f} "
            f"{solution['radiative_loss_W'][name]:9.3f} "
            f"{solution['surface_balance_W'][name]:12.3e}"
        )
    print(f"Max |surface balance|: {solution['max_abs_balance_W']:.3e} W")
    print(f"Total heat input:      {solution['total_heat_input_W']:.6f} W")
    print(f"Total radiative loss:  {solution['total_radiative_loss_W']:.6f} W")
    print(f"Total balance:         {solution['total_balance_W']:.3e} W")
    print(f"Converged:             {solution['converged']}")


def plot_inner_geometry(geometry: InnerGeometry, show_normals: bool = True):
    """Return a PyVista plotter for the generated inner component prisms."""
    _require_geometry_dependencies()
    plotter = pv.Plotter()
    colors = ["lightblue", "salmon", "lightgreen", "khaki", "plum", "orange"]
    for color_id, (name, mesh) in enumerate(geometry.meshes.items()):
        plotter.add_mesh(
            mesh,
            color=colors[color_id % len(colors)],
            opacity=0.65,
            show_edges=True,
            label=name,
        )
        if show_normals:
            centers = np.asarray(mesh.cell_centers().points)
            normals = np.asarray(mesh.compute_normals(cell_normals=True, point_normals=False).cell_data["Normals"])
            plotter.add_arrows(centers, normals, mag=0.08, color="black")
    plotter.add_legend()
    return plotter

