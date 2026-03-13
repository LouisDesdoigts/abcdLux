"""
Angular Spectrum Method (ASM)
=============================

Paraxial (Fresnel) angular spectrum propagation for scalar fields in free
space on square grids.

This module provides:

  - Sampling diagnostics for ASM (aliasing / padding heuristics).
  - Transfer-function (kernel) construction on the FFT grid.
  - Low-level FFT-based propagation engine on padded square grids.
  - High-level user-facing propagation functions:
      * FFT-only ASM on the same spatial grid,
      * FFT→MFT hybrid ASM onto arbitrary output grids.

All propagation here is *paraxial*: the kernel corresponds to the Fresnel
approximation in spatial-frequency (fx, fy) space. Full non-paraxial ASM is
not included; if needed in future it should live in a dedicated module.

Conventions
-----------
- Input grids for ASM are **square**:

      u.shape == (N, N)

- Pixel spacing d is **scalar**:

      d : float  (dx = dy = d)

- Padding is explicit via a factor Q >= 1:

      N_fft = Q * N

- The FFT-based ASM propagator is **unitary in ℓ²** on the padded grid
  (for |H| = 1), so it preserves discrete throughput up to truncation
  from cropping. No explicit scaling factor S is applied in the FFT-only
  path.

- The hybrid ASM→MFT path introduces a pixel-scale ratio between the FFT
  grid and the output spatial grid; this is corrected via a scalar S to
  keep the discrete energy consistent.
"""

from __future__ import annotations

from typing import Dict

import jax.numpy as np
from jax import Array

import dLux.utils as dlu
from .coords import unpack_coord_spec, pad_to, pad_coords
from .mft import mft, mft_kernels
from .curvature import r2_coords


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------


def _ensure_square_shape(u: Array) -> int:
    """
    Ensure u is square (Ny == Nx); return N.

    Raises
    ------
    ValueError
        If u is not square.

    Notes
    -----
    This check is shape-based and does not depend on JAX-traced values,
    so it is safe in jit/vmap contexts as long as the shape is static.
    """
    Ny, Nx = u.shape
    if Ny != Nx:
        raise ValueError(
            f"ASM currently requires square input arrays; got shape {u.shape}."
        )
    return int(Nx)


def _asm_fft_core(
    u: Array,
    H: Array,
    Q: int,
    shift_input: bool,
) -> tuple[Array, int]:
    """
    Shared FFT core for ASM.

    Pads the input to N_fft, optionally applies ifftshift, then does
    FFT → multiply by H. Returns the propagated spectrum U_prop and
    the original N (for downstream cropping if needed).

    Parameters
    ----------
    u : Array, shape (N, N)
        Input field in spatial domain.
    H : Array, shape (N_fft, N_fft)
        ASM kernel in frequency domain.
    Q : int
        Padding factor (Q >= 1), N_fft = Q * N.
    shift_input : bool
        If True, apply np.fft.ifftshift to the padded input before FFT.
        This is used in the FFT→MFT hybrid path to match MFT centering.

    Returns
    -------
    U_prop : Array
        Propagated spectrum on the FFT grid.
    N : int
        Original spatial grid size (N x N).
    """
    N = _ensure_square_shape(u)
    if Q < 1:
        raise ValueError(f"Q must be >= 1, got Q={Q}.")

    N_fft = Q * N
    if H.shape != (N_fft, N_fft):
        raise ValueError(
            f"H shape {H.shape} does not match expected ({N_fft}, {N_fft})."
        )

    # Pad input to FFT grid
    u_pad = dlu.pad_to(u, N_fft)

    # Optional shift to match MFT / frequency centering conventions
    if shift_input:
        u_pad = np.fft.ifftshift(u_pad)

    # Forward FFT, apply ASM kernel in frequency domain
    U = np.fft.fft2(u_pad)
    U_prop = U * H

    return U_prop, N


# ---------------------------------------------------------------------
# ASM sampling diagnostics
# ---------------------------------------------------------------------


def asm_sampling_parameter(
    N: int,
    d: float,
    lam: float,
    z: float,
) -> float:
    """
    ASM aliasing Nyquist ratio p_alias for a square grid.

    This is a simple heuristic derived from the alias-limited diameter
    D_alias ≈ sqrt(N * λ * z). For a grid with:

        N    : number of points per axis (square),
        d    : pixel spacing [m],
        D    : physical size = N * d,

    we define

        p_alias = D / D_alias = D / sqrt(N * λ * z).

    Interpretation
    --------------
      - p_alias >= 1  → grid is large enough (in principle) to avoid
                        strong wrap-around aliasing in ASM for distance z.
      - p_alias <  1  → aliasing likely; padding (larger N_fft) is
                        recommended.

    Parameters
    ----------
    N : int
        Unpadded grid size (N x N).
    d : float
        Pixel spacing [m].
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].

    Returns
    -------
    float
        p_alias Nyquist ratio.
    """
    N_int = int(N)
    dx = float(d)
    lam = float(lam)
    z = float(z)

    D = N_int * dx
    D_alias = np.sqrt(N_int * lam * z)
    p_alias = D / D_alias

    return float(p_alias)


def asm_diagnostics(
    N: int,
    d: float,
    lam: float,
    z: float,
) -> Dict[str, float]:
    """
    Compute ASM-specific diagnostic quantities and suggested padding.

    This function focuses on FFT/ASM aliasing behaviour, not on generic
    beam-spread or Fresnel-number physics (those should live elsewhere).

    Parameters
    ----------
    N : int
        Unpadded grid size (N x N).
    d : float
        Pixel spacing [m].
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].

    Returns
    -------
    dict
        {
          "N": int,
          "dx": float,
          "D": float,
          "f_max": float,
          "lambda_fmax": float,
          "D_alias": float,
          "p_alias": float,
          "Q_alias_float": float,
          "Q_alias_int": int,
        }

    Interpretation
    --------------
    - D_alias is the alias-limited characteristic size (~ sqrt(N λ z)).
    - p_alias = D / D_alias; p_alias >= 1 is numerically safer.
    - Q_alias_float = D_alias / D is the padding factor needed to
      reach p_alias ≈ 1; Q_alias_int = ceil(Q_alias_float).
    """
    N_int = int(N)
    dx = float(d)
    lam = float(lam)
    z = float(z)

    D = N_int * dx
    f_max = 1.0 / (2.0 * dx)
    lambda_fmax = lam * f_max

    D_alias = float(np.sqrt(N_int * lam * z))
    p_alias = float(D / D_alias)
    Q_alias_float = float(D_alias / D)
    Q_alias_int = int(np.ceil(Q_alias_float))

    return {
        "N": N_int,
        "dx": dx,
        "D": D,
        "f_max": f_max,
        "lambda_fmax": lambda_fmax,
        "D_alias": D_alias,
        "p_alias": p_alias,
        "Q_alias_float": Q_alias_float,
        "Q_alias_int": Q_alias_int,
    }


# ---------------------------------------------------------------------
# FFT-grid kernel builder (paraxial only)
# ---------------------------------------------------------------------


def asm_kernel(
    N_fft: int,
    d: float,
    lam: float,
    z: float,
) -> Array:
    """
    Paraxial ASM transfer function H(fx, fy; z) on the FFT grid.

    This implements the Fresnel (paraxial) angular spectrum kernel:

        H(fx, fy; z) = exp(-i π λ z (fx² + fy²)),

    where fx, fy are spatial frequencies (cycles per meter) sampled on
    the FFT grid:

        fx = np.fft.fftfreq(N_fft, d).

    Parameters
    ----------
    N_fft : int
        FFT grid size. ASM uses square grids (N_fft x N_fft).
    d : float
        Padded-grid sampling [m].
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].

    Returns
    -------
    H : Array, shape (N_fft, N_fft)
        ASM transfer function on the FFT grid.
    """
    N_int = int(N_fft)
    dx = float(d)
    lam = float(lam)
    z = float(z)

    # Spatial frequency grid (cycles per meter)
    fx = np.fft.fftfreq(N_int, dx)  # shape (N_fft,)
    FX, FY = np.meshgrid(fx, fx, indexing="xy")

    # Paraxial Fresnel phase
    phase = -np.pi * lam * z * (FX**2 + FY**2)
    H = np.exp(1j * phase)

    return H


# ---------------------------------------------------------------------
# Low-level FFT engine
# ---------------------------------------------------------------------


def asm_kernel_prop(
    u: Array,
    H: Array,
    Q: int = 1,
    crop: bool = True,
) -> Array:
    """
    Low-level FFT-based ASM propagation using a precomputed kernel H.

    Parameters
    ----------
    u : Array, shape (N, N)
        Input field on an array-centered grid.
    H : Array, shape (N_fft, N_fft)
        ASM transfer function on the FFT grid.
    Q : int
        Padding factor (Q >= 1). N_fft = Q * N.
    crop : bool
        If True, crop the propagated padded field back to (N, N).

    Returns
    -------
    Array
        Propagated field, cropped if requested.
    """
    U_prop, N = _asm_fft_core(u, H, Q, shift_input=False)
    u_pad_z = np.fft.ifft2(U_prop)

    if crop:
        return dlu.crop_to(u_pad_z, N)

    return u_pad_z


# ---------------------------------------------------------------------
# High-level FFT-only ASM propagator
# ---------------------------------------------------------------------


def asm_prop(
    u: Array,
    lam: float,
    z: float,
    d: float,
    Q: int,
    crop: bool = True,
) -> Array:
    """
    High-level ASM propagation using FFT-based method on a square grid.

    Parameters
    ----------
    u : Array, shape (N, N)
        Input field on an array-centered grid.
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].
    d : float
        Input pixel spacing [m]. Padding does not change d.
    Q : int
        Padding factor (Q >= 1). N_fft = Q * N.
    crop : bool
        If True, crop back to the original (N, N) grid.
        If False, return the full padded grid (N_fft, N_fft).

    Returns
    -------
    Array
        Propagated field.
    """
    N = _ensure_square_shape(u)
    dx = float(d)

    if Q < 1:
        raise ValueError(f"Q must be >= 1, got Q={Q}.")

    N_fft = Q * N

    # Build ASM kernel on FFT grid
    H = asm_kernel(
        N_fft=N_fft,
        d=dx,
        lam=lam,
        z=z,
    )

    # Propagate using kernel
    return asm_kernel_prop(
        u=u,
        H=H,
        Q=Q,
        crop=crop,
    )

# ---------------------------------------------------------------------
# ASM FFT --> MFT kernel builder
# ---------------------------------------------------------------------

def asm_mft_kernels(
    spec_in: Array | tuple,
    spec_out: Array | tuple,
    lam: float,
    z: float,
    npad: int | tuple[int, int] | None = None,
) -> tuple:
    """
    Build kernels for the FFT --> MFT factorisation of the ASM.

    The factorisation is:

        FFT  →  quadratic phase in frequency  →  inverse MFT

    The intermediate Fourier-domain quadratic phase corresponds to the
    ASM kernel expressed in spatial-frequency coordinates, with the
    Fourier grid fixed by the native FFT frequencies of the input grid.

    Parameters
    ----------
    spec_in : Array or tuple
        Input grid specification (CoordSpec conventions).
    spec_out : Array or tuple
        Output grid specification (CoordSpec conventions).
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].

    Returns
    -------
    H : Array
        Fourier-plane quadratic phase
        exp[-i π λ z(fx² + fy²)] evaluated on the FFT frequency grid.
    Kx_i, Ky_i : Array
        Inverse MFT kernels mapping (fx, fy) → (x_out, y_out).
    scale : float
        Pixel-scale ratio for discrete energy normalisation.
    """
    
    x_in, y_in = unpack_coord_spec(spec_in)
    x_out, y_out = unpack_coord_spec(spec_out)

    # Padding factor of the input coordinates.
    if npad is not None:
        x_fft, y_fft = pad_coords(x_in, y_in, npad)
    else:
        x_fft, y_fft = x_in, y_in

    dx_in = x_fft[1] - x_fft[0]
    dy_in = y_fft[1] - y_fft[0]
    dx_out = x_out[1] - x_out[0]
    dy_out = y_out[1] - y_out[0]

    Nx_in = x_fft.shape[0]
    Ny_in = y_fft.shape[0]

    fx = np.fft.fftshift(np.fft.fftfreq(Nx_in, d=dx_in))
    fy = np.fft.fftshift(np.fft.fftfreq(Ny_in, d=dy_in))
    spec_freq = (fx, fy)

    dfx = fx[1] - fx[0]
    dfy = fy[1] - fy[0]

    r2_freq = r2_coords(spec_freq)

    # Quadratic phase kernel: Also include offset shifted FFT!!
    # construct grid
    # I'm 99.9% sure this is the correct way to do this.
    # otherwise you cook yourself with an incorrect/uncentered fourier transform.
    FX, FY = np.meshgrid(fx, fy, indexing='xy')
    fft_offset = np.exp(-2j * np.pi * (FX * x_fft[0] + FY * y_fft[0]))

    H = np.exp(-1j * np.pi * lam * z * r2_freq) * fft_offset

    Kx_i, Ky_i = mft_kernels(
        spec_in=spec_freq,
        spec_out=(x_out, y_out),
        alpha=2.0 * np.pi,
        weight=(dx_in * dfx, dy_in * dfy), # for scaling with FFT
    )

    scale = np.sqrt((dx_out * dy_out) / (dx_in * dy_in))
    
    return H, Kx_i, Ky_i, scale

# ---------------------------------------------------------------------
# Cached application
# ---------------------------------------------------------------------

def asm_mft_kernel_prop(
    u_pad: Array,
    H: Array, # Fourier domain chirp
    Kx_i: Array,
    Ky_i: Array,
    scale: float,
) -> Array:
    """
    Apply a precomputed FFT --> MFT ASM propagation.

    Implements the sequence:

        u_f   = FFT[u_in]
        u_fc  = u_f * H
        u_out = MFT_inverse[u_fc]
        result = scale * u_out

    Parameters
    ----------
    u_in : Array
        Input complex field, shape (Ny_in, Nx_in).
    H : Array
        Fourier-domain quadratic phase.
    Kx_i, Ky_i : Array
        Inverse MFT kernels mapping the FFT frequency grid to the scaled
        output coordinates.
    scale : float
        Pixel-scale ratio for discrete normalisation.

    Returns
    -------
    Array
        Output field on the grid defined by `spec_out`.

    Notes
    -----
    - This function assumes all kernels were constructed consistently
      using `asm_mft_kernels`.
    - The forward transform uses the native FFT frequency sampling of
      the input grid, so aliasing control depends on whether that FFT
      grid is sufficient for the Fourier-plane chirp.
    """
    u_f = np.fft.fftshift(np.fft.fft2(u_pad))
    u_fc = u_f * H
    u_2ft = mft(u_fc, Kx_i, Ky_i)

    return scale * u_2ft
    
# ---------------------------------------------------------------------
# High-level FFT --> MFT ASM application
# ---------------------------------------------------------------------

def asm_prop_mft(
    u_in: Array,
    spec_in: Array | tuple,
    spec_out: Array | tuple,
    lam: float,
    z: float,
    npad: int | tuple[int, int] | None = None,
) -> Array:
    """
    High-level ASM propagation (FFT --> MFT version).

    Performs an ASM using a mixed two-transform factorisation, in which
    the forward transform to the Fourier plane is evaluated with an FFT
    and the return to the output plane is evaluated with an MFT. This
    provides an alternative to `asm_prop_fft`, expressing the
    transform as:

        FFT → quadratic phase (frequency domain) → inverse MFT

    Parameters
    ----------
    u_in : Array
        Input field, shape (Ny_in, Nx_in).
    spec_in : Array or tuple
        Input grid specification (CoordSpec conventions).
    spec_out : Array or tuple
        Output grid specification (CoordSpec conventions).
    lam : float
        Wavelength [m].
    z : float
        Propagation distance [m].

    Returns
    -------
    Array
        Output field on the grid defined by `spec_out`.

    Notes
    -----
    - Compared to the basic Collins implementation, this factorisation
      moves the dominant quadratic phase into the Fourier domain, which
      can be advantageous for certain sampling regimes.
    - Compared to `lct_prop_2ft`, this version fixes the intermediate
      Fourier grid to the native FFT frequencies of the input sampling,
      avoiding the need for an explicit `spec_freq`.
    - No automatic validation of ASM sampling conditions is performed.
      Users should verify that the FFT frequency grid is adequate for
      their chosen propagation distance.
    """
    H, Kx_i, Ky_i, scale = asm_mft_kernels(
        spec_in=spec_in,
        spec_out=spec_out,
        lam=lam,
        z=z,
        npad=npad,
    ) 

    # Let us pad the actual field in the propagator.
    u_pad = pad_to(u_in, npad)

    u_out = asm_mft_kernel_prop(
        u_pad=u_pad,
        H=H,
        Kx_i=Kx_i,
        Ky_i=Ky_i,
        scale=scale,
    )

    return u_out
