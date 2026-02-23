"""
Coordinate and grid helpers for dLux Fresnel modules.

This module normalises “grid-like” inputs into explicit 1D coordinate
vectors (x, y). All consumers assume *separable*, *rectilinear* grids:

  - Separable: coordinates factor as x(x_index), y(y_index).
  - Rectilinear: each axis has a single spacing (equally spaced samples).
  - Anisotropic: dx and dy may differ between axes.

Supported specifications
------------------------
We accept three basic forms:

1) Uniform centred grid:

       spec = (N, d)
       spec = ((Nx, Ny), (dx, dy))

   where N is int or (int, int) and d is float/int or (float/int, float/int).
   Coordinates are generated with dLux.utils.nd_coords for each axis.

2) Single 1D coordinate vector:

       spec = x    # Array, shape (N,)

   interpreted as symmetric 2D grid with x and y identical.

3) Explicit per-axis coordinates:

       spec = (x, y)  # tuple of Arrays, each shape (N,)

All arrays are expected to be 1D, monotonically increasing, and
approximately equally spaced along each axis. No shape or monotonicity
checks are enforced here.
"""

from __future__ import annotations
from jax import Array
import dLux.utils as dlu


# ---------------------------------------------------------------------
# Basic unpack helpers (scalar → pair)
# ---------------------------------------------------------------------


def unpack_size(N: int | tuple[int, int]) -> tuple[int, int]:
    """
    Normalise a size specification to (Nx, Ny).

    Parameters
    ----------
    N : int or (int, int)
        Grid size. If scalar, applies to both axes.

    Returns
    -------
    Nx, Ny : int
    """
    if isinstance(N, tuple):
        Nx, Ny = N
        return int(Nx), int(Ny)
    return int(N), int(N)


def unpack_scale(d: float | tuple) -> tuple[float, float]:
    """
    Normalise a sampling specification to (dx, dy).

    Parameters
    ----------
    d : float or (float, float)
        Grid spacing. If scalar, applies to both axes. Integers are also
        accepted and cast to float.

    Returns
    -------
    dx, dy : float
    """
    if isinstance(d, tuple):
        dx, dy = d
        return float(dx), float(dy)
    val = float(d)
    return val, val    


def unpack_coords(coords: Array | tuple) -> tuple[Array, Array]:
    """
    Normalise a coordinate specification to (x, y) 1D arrays.

    Parameters
    ----------
    coords : Array or (Array, Array)
        - 1D Array: symmetric grid, x = y = coords
        - (x, y)   : explicit per-axis coordinates

    Returns
    -------
    x, y : Array
        1D coordinate vectors along x and y.

    Notes
    -----
    We do *not* accept arbitrary 2D coordinate arrays here. All downstream
    code assumes separability (rectilinear grids).
    """
    if isinstance(coords, Array):
        if coords.ndim != 1:
            raise ValueError(
                "unpack_coords: Array coords must be 1D. "
                f"Got ndim={coords.ndim} and shape={coords.shape}."
            )
        return coords, coords

    x, y = coords
    return x, y


# ---------------------------------------------------------------------
# CoordSpec -> (x, y) on a centred grid
# ---------------------------------------------------------------------


def _is_size_like(obj) -> bool:
    if isinstance(obj, int):
        return True
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and all(isinstance(v, int) for v in obj)
    ):
        return True
    if (
        isinstance(obj, Array)
        and obj.shape == ()
    ):
        return True
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and all(isinstance(v, Array) and v.shape == () for v in obj)
    ):
        return True
    return False


def _is_scale_like(obj) -> bool:
    if isinstance(obj, (int, float)):
        return True
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and all(isinstance(v, (int, float)) for v in obj)
    ):
        return True
    if (
        isinstance(obj, Array)
        and obj.shape == ()
    ):
        return True
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and all(isinstance(v, Array) and v.shape == () for v in obj)
    ):
        return True
    return False


def unpack_coord_spec(spec: Array | tuple) -> tuple[Array, Array]:
    """
    Normalise a coordinate specification into explicit (x, y) vectors.

    Supported forms
    ---------------
    1) Uniform centred grid:

         spec = (N, d)
         spec = ((Nx, Ny), (dx, dy))

       where N is int or (int, int), and d is float/int or (float/int, float/int).
       We generate centred coords via dLux.utils.nd_coords for each axis.

    2) Single 1D coordinate vector:

         spec = x    # Array, shape (N,)

       Interpreted as symmetric grid: x = y = spec.

    3) Explicit per-axis coordinates:

         spec = (x, y)    # tuple of 1D Arrays.

    Returns
    -------
    x, y : Array
        1D coordinate vectors along x and y.
    """
    # Case 2/3: explicit arrays
    if isinstance(spec, Array):
        return unpack_coords(spec)

    if isinstance(spec, tuple) and len(spec) == 2:
        a, b = spec

        # Uniform grid spec: (N, d)
        if _is_size_like(a) and _is_scale_like(b):
            Nx, Ny = unpack_size(a)
            dx, dy = unpack_scale(b)
            x = dlu.nd_coords(Nx, dx)
            y = dlu.nd_coords(Ny, dy)
            return x, y

        # Otherwise treat as explicit (x, y) coords
        elif not _is_size_like(a) and not _is_scale_like(b):
            return unpack_coords(spec)

    raise TypeError(
        "unpack_coord_spec: unsupported spec type. Expected Array, (x, y) "
        "tuple, or scalar tuple (N, d) / ((Nx, Ny), (dx, dy)). Got type "
        f"{type(spec)} with value {spec}."
    )


def unpack_coord_specs(
    spec_in: Array | tuple,
    spec_out: Array | tuple,
) -> tuple:
    """
    Convenience wrapper to normalise both input and output specs.

    Parameters
    ----------
    spec_in, spec_out
        Coordinate specifications for input and output planes.

    Returns
    -------
    (x_in, y_in), (x_out, y_out) : tuple of Arrays
    """
    x_in, y_in = unpack_coord_spec(spec_in)
    x_out, y_out = unpack_coord_spec(spec_out)
    return (x_in, y_in), (x_out, y_out)
