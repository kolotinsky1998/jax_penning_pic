from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile

import numpy as np


RING_SCHEMA_VERSION = 1


OUTPUT_EXACT_FILES = {
    "metadata.json",
    "counters.csv",
    "poisson.csv",
    "profiling.csv",
    "profiling_summary.json",
    "fields.pvd",
    "particles.pvd",
    "ring_complete.json",
    "onset_complete.json",
}
OUTPUT_GLOBS = (
    "fields_*.vtu",
    "particles_*.vtp",
    "rho_e_*.txt",
    "rho_i_*.txt",
    "phi_*.txt",
    "ring_[0-9]*.npz",
    ".ring_*.tmp",
    "onset_[0-9]*.npz",
    "source_fields_[0-9]*.npz",
)


def ensure_output_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def prepare_output_dir(path: str | Path, overwrite: bool = False) -> Path:
    """Create an output directory without silently mixing simulation runs."""

    out = ensure_output_dir(path)
    artifacts = [out / name for name in OUTPUT_EXACT_FILES if (out / name).exists()]
    for pattern in OUTPUT_GLOBS:
        artifacts.extend(out.glob(pattern))
    artifacts = sorted(set(artifacts))
    if artifacts and not overwrite:
        names = ", ".join(item.name for item in artifacts[:5])
        if len(artifacts) > 5:
            names += f", ... ({len(artifacts)} files total)"
        raise FileExistsError(
            f"output directory already contains simulation artifacts: {names}; "
            "choose a new --output-dir or pass --overwrite-output"
        )
    if overwrite:
        for artifact in artifacts:
            artifact.unlink()
    return out


def write_metadata(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_ring_block(path: Path, **arrays: np.ndarray) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ring_", suffix=".tmp", delete=False) as tmp:
        temporary_path = Path(tmp.name)
    try:
        with temporary_path.open("wb") as handle:
            np.savez(handle, **arrays)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def append_csv_row(path: Path, row: dict):
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_matrix_txt(path: Path, array):
    np.savetxt(path, np.asarray(array))


def write_json(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _vtk_ascii(values) -> str:
    array = np.asarray(values)
    if array.size == 0:
        return ""
    if np.issubdtype(array.dtype, np.floating):
        return " ".join(f"{value:.9g}" for value in array.reshape(-1))
    return " ".join(str(int(value)) for value in array.reshape(-1))


def _update_pvd(directory: Path, stem: str, suffix: str) -> None:
    files = sorted(
        directory.glob(f"{stem}_*.{suffix}"),
        key=lambda item: int(item.stem.split("_")[-1]),
    )
    entries = "\n".join(
        f'    <DataSet timestep="{item.stem.split("_")[-1]}" group="" part="0" file="{item.name}"/>'
        for item in files
    )
    (directory / f"{stem}.pvd").write_text(
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        f"  <Collection>\n{entries}\n  </Collection>\n</VTKFile>\n",
        encoding="utf-8",
    )


def write_particle_vtp(
    path: Path,
    *,
    x,
    y,
    particle_id,
    species,
    slot_id,
    generation,
) -> None:
    """Write a dependency-free VTK PolyData point cloud for ParaView."""

    x_np = np.asarray(x, dtype=np.float32)
    y_np = np.asarray(y, dtype=np.float32)
    particle_id_np = np.asarray(particle_id, dtype=np.int64)
    species_np = np.asarray(species, dtype=np.int8)
    slot_id_np = np.asarray(slot_id, dtype=np.int32)
    generation_np = np.asarray(generation, dtype=np.uint32)
    size = x_np.size
    arrays = (y_np, particle_id_np, species_np, slot_id_np, generation_np)
    if x_np.ndim != 1 or any(array.ndim != 1 or array.size != size for array in arrays):
        raise ValueError("particle VTP arrays must be one-dimensional and have equal lengths")

    points = np.column_stack((x_np, y_np, np.zeros(size, dtype=np.float32)))
    connectivity = np.arange(size, dtype=np.int64)
    offsets = np.arange(1, size + 1, dtype=np.int64)
    path.write_text(
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        "  <PolyData>\n"
        f"    <Piece NumberOfPoints=\"{size}\" NumberOfVerts=\"{size}\" "
        "NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n"
        "      <PointData GlobalIds=\"particle_id\">\n"
        f"        <DataArray type=\"Int64\" Name=\"particle_id\" format=\"ascii\">{_vtk_ascii(particle_id_np)}</DataArray>\n"
        f"        <DataArray type=\"Int8\" Name=\"species\" format=\"ascii\">{_vtk_ascii(species_np)}</DataArray>\n"
        f"        <DataArray type=\"Int32\" Name=\"slot_id\" format=\"ascii\">{_vtk_ascii(slot_id_np)}</DataArray>\n"
        f"        <DataArray type=\"UInt32\" Name=\"generation\" format=\"ascii\">{_vtk_ascii(generation_np)}</DataArray>\n"
        "      </PointData>\n"
        "      <CellData/>\n"
        "      <Points>\n"
        f"        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">{_vtk_ascii(points)}</DataArray>\n"
        "      </Points>\n"
        "      <Verts>\n"
        f"        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">{_vtk_ascii(connectivity)}</DataArray>\n"
        f"        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">{_vtk_ascii(offsets)}</DataArray>\n"
        "      </Verts>\n"
        "    </Piece>\n"
        "  </PolyData>\n"
        "</VTKFile>\n",
        encoding="utf-8",
    )
    _update_pvd(path.parent, "particles", "vtp")


def write_cartesian_vtu(
    path: Path,
    *,
    dx: float,
    dy: float,
    rho_e,
    rho_i,
    rho,
    phi,
    ex,
    ey,
    elementary_charge: float,
) -> None:
    """Write the regular Cartesian node grid as VTK quadrilateral cells."""

    arrays = [np.asarray(value, dtype=np.float32) for value in (rho_e, rho_i, rho, phi, ex, ey)]
    shape = arrays[0].shape
    if len(shape) != 2 or any(value.shape != shape for value in arrays):
        raise ValueError("Cartesian VTK field arrays must be equally shaped 2-D arrays")
    nx, ny = shape
    x, y = np.meshgrid(
        np.arange(nx, dtype=np.float32) * np.float32(dx),
        np.arange(ny, dtype=np.float32) * np.float32(dy),
        indexing="ij",
    )
    points = np.column_stack((x.reshape(-1), y.reshape(-1), np.zeros(nx * ny, dtype=np.float32)))
    cells = np.asarray(
        [
            [i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1]
            for i in range(nx - 1)
            for j in range(ny - 1)
        ],
        dtype=np.int64,
    ).reshape(-1, 4)
    offsets = np.arange(1, cells.shape[0] + 1, dtype=np.int64) * 4
    types = np.full(cells.shape[0], 9, dtype=np.uint8)  # VTK_QUAD
    rho_e_np, rho_i_np, rho_np, phi_np, ex_np, ey_np = arrays
    electric_field = np.column_stack((ex_np.reshape(-1), ey_np.reshape(-1), np.zeros(nx * ny, dtype=np.float32)))
    point_data = {
        "rho_e": rho_e_np,
        "rho_i": rho_i_np,
        "rho": rho_np,
        "n_e": -rho_e_np / elementary_charge,
        "n_i": rho_i_np / elementary_charge,
        "phi": phi_np,
    }
    scalar_xml = "\n".join(
        f'        <DataArray type="Float32" Name="{name}" format="ascii">{_vtk_ascii(value)}</DataArray>'
        for name, value in point_data.items()
    )
    path.write_text(
        "<?xml version=\"1.0\"?>\n"
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
        "  <UnstructuredGrid>\n"
        f"    <Piece NumberOfPoints=\"{nx * ny}\" NumberOfCells=\"{cells.shape[0]}\">\n"
        "      <PointData Vectors=\"E\">\n"
        f"{scalar_xml}\n"
        f"        <DataArray type=\"Float32\" Name=\"E\" NumberOfComponents=\"3\" format=\"ascii\">{_vtk_ascii(electric_field)}</DataArray>\n"
        "      </PointData>\n"
        "      <CellData/>\n"
        "      <Points>\n"
        f"        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">{_vtk_ascii(points)}</DataArray>\n"
        "      </Points>\n"
        "      <Cells>\n"
        f"        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">{_vtk_ascii(cells)}</DataArray>\n"
        f"        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">{_vtk_ascii(offsets)}</DataArray>\n"
        f"        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">{_vtk_ascii(types)}</DataArray>\n"
        "      </Cells>\n"
        "    </Piece>\n"
        "  </UnstructuredGrid>\n"
        "</VTKFile>\n",
        encoding="utf-8",
    )
    _update_pvd(path.parent, "fields", "vtu")
