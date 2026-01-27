# lct.py

"""
Linear Canonical Transform (LCT)
===============================

Soummer-style two-sided MFT implementation of the Collins diffraction
integral for a general ABCD matrix:

    [[a, b],
     [c, d]]

We implement the 2D separable Collins kernel

    U'(x', y') =
        1 / (i λ b) *
        exp[i π d (x'^2 + y'^2) / (λ b)] *
        ∬ U(x, y)
            exp[i π a (x^2 + y^2) / (λ b)] *
            exp[-i 2π (x x' + y y') / (λ b)] dx dy

using a Soummer-style two-sided MFT:

  - pre-chirp in the input plane,
  - 1D MFT kernels along x and y,
  - post-chirp in the output plane.

This module now provides:

  - A spec-based kernel builder lct_kernels(...) that accepts the same
    CoordSpec conventions as mft/fraunhofer/asm.
  - A low-level "from kernels" application lct_kernel_prop(...).
  - A basic high-level Collins LCT lct_prop_basic(...) without curvature
    factoring.
  - A residual / curvature-aware LCT (lct_prop) that delegates curvature
    bookkeeping to curvature.py.
"""

from __future__ import annotations

import jax.numpy as np
from jax import Array

from .coords import (
    unpack_coord_spec,
    unpack_coords,
)
from .curvature import (
    r2_coords,
    apply_curv,
    remove_curv,
    propagate_curv,
    residual_abcd,
    residual_curv_cancel,
)
from .mft import (
    mft,
    mft_sampling_parameter,
    mft_phase_parameter,
    mft_kernels,
)


# ---------------------------------------------------------------------
# Fundamental LCT kernel builder (spec-based)
# ---------------------------------------------------------------------


def lct_kernels(
    spec_in: Array | tuple,
    spec_out: Array | tuple,
    lam: float,
    ABCD: Array,
) -> tuple:
    """
    Build LCT chirps and MFT kernels from coordinate specifications.

    This is the fundamental implementation of the Collins integral in
    dLux. Both uniform and explicit coordinate grids are supported via
    the CoordSpec API used throughout the Fresnel stack.

    Coordinate specs
    ----------------
    spec_in, spec_out can be:

      - (N, d) or ((Nx, Ny), (dx, dy)) for uniform centred grids, or
      - x (1D Array) for symmetric x=y grids, or
      - (x, y) for explicit per-axis coordinates.

    All arrays are expected to be 1D, monotonically increasing, and
    approximately equally spaced along each axis.

    Parameters
    ----------
    spec_in  : Array or tuple
        Input grid specification.
    spec_out : Array or tuple
        Output grid specification.
    lam : float
        Wavelength [m].
    ABCD : Array, shape (2, 2)
        Ray-transfer matrix [[a, b], [c, d]] for the segment.

    Returns
    -------
    pre  : Array
        Input-plane quadratic phase exp(i π a r^2 / (λ b)),
        shape (Ny_in, Nx_in).
    Kx   : Array
        1D LCT kernel along x, shape (Nx_out, Nx_in).
    Ky   : Array
        1D LCT kernel along y, shape (Ny_out, Ny_in).
    post : Array
        Output-plane quadratic phase exp(i π d r'^2 / (λ b)),
        shape (Ny_out, Nx_out).
    pref : complex
        LCT prefactor 1 / (i λ b).
    scale : float
        Pixel-scale ratio sqrt((dx_out * dy_out) / (dx_in * dy_in)) for
        discrete energy normalisation.

    Notes
    -----
    - We assume uniform, ascending coordinates along each axis when
      estimating dx_in, dy_in, dx_out, dy_out from the coordinate
      vectors implied by spec_in and spec_out.
    - If b is very small, the phase becomes extremely oscillatory and
      numerical sampling will generally be invalid; users should treat
      powered surfaces (b ≈ 0) as separate thin-lens phases.
    """
    x_in, y_in = unpack_coord_spec(spec_in)
    x_out, y_out = unpack_coord_spec(spec_out)

    a, b, c, d = ABCD.flatten()

    # r^2 grids
    r2_in = r2_coords((x_in, y_in))
    r2_out = r2_coords((x_out, y_out))

    # Quadratic chirps
    pre = np.exp(1j * np.pi * a * r2_in / (lam * b))
    post = np.exp(1j * np.pi * d * r2_out / (lam * b))

    # Spacings (uniform ascending assumed)
    dx_in = x_in[1] - x_in[0]
    dy_in = y_in[1] - y_in[0]
    dx_out = x_out[1] - x_out[0]
    dy_out = y_out[1] - y_out[0]

    # 1D MFT kernels: frequency-like factor alpha
    alpha = -2.0 * np.pi / (lam * b)

    # Build MFT kernels from specs with explicit per-axis weights
    Kx, Ky = mft_kernels(
        spec_in=spec_in,
        spec_out=spec_out,
        alpha=alpha,
        weight=(dx_in, dy_in),
    )

    pref = 1.0 / (1j * lam * b)
    scale = np.sqrt((dx_out * dy_out) / (dx_in * dy_in))

    return pre, Kx, Ky, post, pref, scale


# ---------------------------------------------------------------------
# Cached application
# ---------------------------------------------------------------------


def lct_kernel_prop(
    u_in: Array,
    pre: Array,
    Kx: Array,
    Ky: Array,
    post: Array,
    pref: complex,
    scale: float,
) -> Array:
    """
    Apply a precomputed 2D LCT.

    Implements:

        u_tmp = pre * u_in
        u_mft = MFT[u_tmp]    (via separable Kx, Ky)
        u_out = pref * scale * u_mft * post

    Parameters
    ----------
    u_in : Array
        Input complex field, shape (Ny_in, Nx_in).
    pre, post : Array
        Input/output quadratic chirps.
    Kx, Ky : Array
        1D LCT kernels along x and y.
    pref : complex
        LCT prefactor 1 / (i λ b).
    scale : float
        Pixel-scale ratio for discrete normalisation.

    Returns
    -------
    Array
        Output field, shape (Ny_out, Nx_out).
    """
    u_tmp = pre * u_in
    u_mft = mft(u_tmp, Kx, Ky)
    return pref * scale * u_mft * post


# ---------------------------------------------------------------------
# High-level Collins LCT (basic, no curvature factoring)
# ---------------------------------------------------------------------


def lct_prop_basic(
    u_in: Array,
    spec_in: Array | tuple,
    spec_out: Array | tuple,
    lam: float,
    ABCD: Array,
) -> Array:
    """
    High-level Collins LCT between arbitrary separable grids.

    This performs a pure Collins diffraction step with the given ABCD,
    without any curvature factoring or residualisation. It is the
    fundamental Fresnel engine; curvature-aware wrappers are built on
    top of this.

    Parameters
    ----------
    u_in : Array
        Input field, shape (Ny_in, Nx_in).
    spec_in : Array or tuple
        Input grid specification (CoordSpec). Typical examples:
          - (N, d)           → square uniform grid
          - ((Nx, Ny), (dx, dy))
          - x                → 1D vector, symmetric x=y
          - (x, y)           → explicit per-axis coords
        The lengths implied by spec_in must be compatible with
        u_in.shape; otherwise matrix multiplications will fail.
    spec_out : Array or tuple
        Output grid specification (same conventions).
    lam : float
        Wavelength [m].
    ABCD : Array, shape (2, 2)
        Ray-transfer matrix for this segment.

    Returns
    -------
    Array
        Output field on the grid defined by spec_out.

    Notes
    -----
    - This function does not check sampling validity. Use the LCT
      sampling helpers together with your coordinate specs to check
      whether the chosen (spec_in, spec_out, λ, ABCD) combination is
      Nyquist-sampled.
    """
    pre, Kx, Ky, post, pref, scale = lct_kernels(
        spec_in=spec_in,
        spec_out=spec_out,
        lam=lam,
        ABCD=ABCD,
    )
    return lct_kernel_prop(u_in, pre, Kx, Ky, post, pref, scale)


# ---------------------------------------------------------------------
# Residual LCT: curvature factoring + high-level interface
# ---------------------------------------------------------------------


def lct_prop(
    u_in: Array,
    spec_in: Array | tuple,
    spec_out: Array | tuple,
    lam: float,
    ABCD: Array,
    curv_in: float | None = None,
    curv_out: float | None = None,
    mode: str = "physical",
    strip_input: bool = True,
    return_residual: bool = False,
) -> Array:
    """
    High-level LCT with optional curvature factoring.

    This wraps lct_prop_basic(...) and allows you to factor out
    spherical-like quadratic phases at the input and output planes.

    Modes
    -----
    mode = "physical"
        Treat curv_in as a physical input curvature 1/R_in. If curv_in
        is None, assume a flat wavefront (curv_in = 0). The output
        curvature is then propagated via:

            curv_out = propagate_curv(ABCD, curv_in).

    mode = "cancel"
        Ignore any user-supplied curvatures and choose:

            curv_in  = -a / b,
            curv_out =  d / b,

        so that the residual LCT has no quadratic phases (a_res = d_res = 0).
        This maximises curvature sampling headroom, but the residual
        field's phase no longer directly matches the physical wavefront.

    mode = "manual"
        Use the user-supplied curv_in and curv_out directly.

    Parameters
    ----------
    u_in : Array
        Input field. If strip_input=True, this is interpreted as the
        physical field U_in and we build a residual u_in by removing
        the input curvature. If strip_input=False, u_in is assumed to
        already be residual and is passed into the LCT directly.
    spec_in : Array or tuple
        Input grid specification (CoordSpec). Typical examples:
          - (N, d)           → square uniform grid
          - ((Nx, Ny), (dx, dy))
          - x                → 1D vector, symmetric x=y
          - (x, y)           → explicit per-axis coords
        The lengths implied by spec_in must be compatible with
        u_in.shape; otherwise matrix multiplications will fail.
    lam : float
        Wavelength [m].
    ABCD : Array, shape (2, 2)
        Physical ABCD matrix.
    curv_in, curv_out : float or None
        Input/output curvatures 1/R [1/m], depending on mode.
    mode : {"physical", "cancel", "manual"}
        Curvature handling strategy.
    strip_input : bool
        If True, remove Q_in from the input before applying the
        residual LCT. If False, assume u_in is already residual.
    return_residual : bool
        If True, return the residual output field u_out (without
        applying Q_out). If False, return the physical field
        U_out = Q_out * u_out.

    Returns
    -------
    Array
        Output field, either residual or physical depending on
        return_residual.
    """
    a, b, c, d = ABCD.flatten()

    # Decide curvatures
    if mode == "physical":
        if curv_in is None:
            curv_in = 0.0
        if curv_out is None:
            curv_out = propagate_curv(ABCD, curv_in)
    elif mode == "cancel":
        curv_in, curv_out = residual_curv_cancel(ABCD)
    elif mode == "manual":
        if curv_in is None or curv_out is None:
            raise ValueError("mode='manual' requires curv_in and curv_out.")
    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Use 'physical', 'cancel', or 'manual'."
        )

    # Build residual ABCD
    ABCD_res = residual_abcd(ABCD, curv_in, curv_out)

    # Build residual input field (if needed)
    if strip_input and curv_in != 0.0:
        u_res_in = remove_curv(u_in, spec_in, lam, curv_in)
    else:
        u_res_in = u_in

    # Apply core LCT on residual ABCD
    u_res_out = lct_prop_basic(
        u_in=u_res_in,
        spec_in=spec_in,
        spec_out=spec_out,
        lam=lam,
        ABCD=ABCD_res,
    )

    if return_residual:
        return u_res_out

    # Re-apply output curvature to get physical field
    if curv_out != 0.0:
        return apply_curv(u_res_out, spec_out, lam, curv_out)

    return u_res_out


# ---------------------------------------------------------------------
# Sampling helpers (to be refined to p≥1 semantics later)
# ---------------------------------------------------------------------


def lct_sampling_parameter(x_in: Array, x_out: Array, lam: float, b):
    """Soummer-style sampling measure for the LCT kernel via mft_sampling_parameter."""
    alpha = -2.0 * np.pi / (lam * b)
    return mft_sampling_parameter(x_in, x_out, alpha)


def lct_phase_parameter(x_in: Array, x_out: Array, lam: float, b):
    """Phase-slope sampling parameters (p_in, p_out) for the LCT kernel via mft_phase_parameter."""
    alpha = -2.0 * np.pi / (lam * b)
    return mft_phase_parameter(x_in, x_out, alpha)


def lct_sampling_metrics(
    lam: float,
    ABCD: Array,
    coords_in,
    coords_out,
) -> dict:
    """
    LCT sampling diagnostics for arbitrary coordinate grids.

    Computes, per axis:
      - kernel sampling measure (via mft_sampling_parameter),
      - input/output quadratic chirp Nyquist ratios.

    This function will be refined in a later step to use p≥1 semantics
    consistently; for now its structure is retained but naming is
    cleaned up.

    Parameters
    ----------
    lam : float
        Wavelength [m].
    ABCD : Array, shape (2, 2)
        LCT matrix [[a, b], [c, d]].
    coords_in : Array or (x_in, y_in)
        Input coordinates.
    coords_out : Array or (x_out, y_out)
        Output coordinates.

    Returns
    -------
    dict
        {
          "s_x", "s_y",
          "p_in_x", "p_out_x",
          "p_in_y", "p_out_y",
        }
    """
    a, b, c, d = ABCD.flatten()

    x_in, y_in = unpack_coords(coords_in)
    x_out, y_out = unpack_coords(coords_out)

    dx_in_x = x_in[1] - x_in[0]
    dx_in_y = y_in[1] - y_in[0]
    dx_out_x = x_out[1] - x_out[0]
    dx_out_y = y_out[1] - y_out[0]

    X_in_x = 0.5 * (x_in[-1] - x_in[0])
    X_in_y = 0.5 * (y_in[-1] - y_in[0])
    X_out_x = 0.5 * (x_out[-1] - x_out[0])
    X_out_y = 0.5 * (y_out[-1] - y_out[0])

    # Kernel sampling (Soummer-style, via MFT helper)
    alpha = 2.0 * np.pi / (lam * b)  # sign irrelevant for magnitude
    s_x = mft_sampling_parameter(x_in, x_out, alpha)
    s_y = mft_sampling_parameter(y_in, y_out, alpha)

    # Quadratic chirps
    factor = (lam * np.abs(b)) / (2.0 * np.pi)  # common prefactor

    p_in_x = factor / (np.abs(d) * X_in_x * dx_in_x + 1e-30)
    p_in_y = factor / (np.abs(d) * X_in_y * dx_in_y + 1e-30)

    p_out_x = factor / (np.abs(a) * X_out_x * dx_out_x + 1e-30)
    p_out_y = factor / (np.abs(a) * X_out_y * dx_out_y + 1e-30)

    return {
        "s_x": s_x,
        "s_y": s_y,
        "p_in_x": p_in_x,
        "p_out_x": p_out_x,
        "p_in_y": p_in_y,
        "p_out_y": p_out_y,
    }
