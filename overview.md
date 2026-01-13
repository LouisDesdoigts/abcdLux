# dLux Fresnel / Optical Propagation Overview

This document describes the theory, design, and usage patterns behind the Fresnel / propagation stack in dLux. It is meant as a starting point for anyone who wants to understand, use, or extend the code.

The stack is designed for **physics-first, differentiable, hackable** Fresnel modelling in JAX. It favours:

- **Explicit physics** over opaque black-box routines.
- **Small, composable functions** over monolithic “do-everything” interfaces.
- **Clear sampling diagnostics** over silent “safety” logic inside propagators.
- **Arbitrary pupil / image plane sampling** via MFTs and LCTs, not just FFTs.

The goal is not to be “idiot-proof”. If you feed in badly sampled systems you will get aliased garbage. The library instead provides *diagnostics* so you can predict and avoid that.

---

## 1. Scope and philosophy

### 1.1 What this module is for

- **Fast, differentiable PSF modelling**, especially for inference / fitting.
- **General Fresnel propagation** between non-conjugate planes with arbitrary samplings (LCT).
- **Angular spectrum propagation** on fixed square grids (ASM).
- **Explicit pupil / detector control** (no hidden wavelength scaling).
- **Curvature-aware propagation**, via residual LCT and Gaussian-beam tracking.

Typical use cases:

- Modelling telescope + instrument PSFs across broad wavelength bands.
- Building end-to-end differentiable models of optical systems (e.g. AMI, coronagraphs).
- Exploring sampling limits and aliasing in paraxial diffraction models.
- Generating physically consistent wavefronts across multiple surfaces.

### 1.2 What this module is not

- It does **not** attempt full nonparaxial vector electromagnetics.
- It does **not** automatically fix aliasing or bad sampling.
- It does **not** hide physical scales behind wavelength-dependent resampling.
- It does **not** assume “detector pixels” at every plane; you choose the grids.

You are expected to understand roughly what the system is doing and use the diagnostics to keep it honest.

---

## 2. Mathematical background

This section gives the minimal theory you need to understand what the code is implementing and why it is structured this way.

### 2.1 Scalar diffraction and Fresnel optics

Under scalar, paraxial assumptions, the scalar field $U(\mathbf{r})$ obeys the Helmholtz equation and the Huygens–Fresnel integral. For propagation from plane 1 to plane 2 in free space we can write the Fresnel diffraction integral (Goodman, *Introduction to Fourier Optics*, 3rd ed., Ch. 3–4):

$$
U_2(x', y') = \frac{e^{ikz}}{i\lambda z} 
\iint U_1(x, y)
\exp\left[ \frac{i\pi}{\lambda z} \left((x'-x)^2 + (y'-y)^2\right) \right] dx\,dy,
$$

with $k = 2\pi/\lambda$ and propagation distance $z$.

Special cases:

- **Fraunhofer (far-field)**: the quadratic terms in $x$ and $y$ are negligible; the integral becomes a scaled Fourier transform.
- **Fresnel (near-field)**: we keep the quadratic terms; convolution with a quadratic phase kernel.

The code *never* relies on FFT-only Fresnel approximations with implicit wavelength scaling. Instead, it builds **exact Collins/LCT kernels** for arbitrary ABCD matrices and uses MFTs to apply them.

### 2.2 ABCD matrices and the Collins integral / LCT

Paraxial optical systems are described by $2\times 2$ ray-transfer (ABCD) matrices:

$$
\begin{pmatrix}
x_2 \\ \theta_2
\end{pmatrix}
=
\begin{pmatrix}
A & B \\ C & D
\end{pmatrix}
\begin{pmatrix}
x_1 \\ \theta_1
\end{pmatrix}.
$$

Examples:

- Free space over distance $z$: $\begin{pmatrix}1 & z \\ 0 & 1\end{pmatrix}$
- Thin lens of focal length $f$: $\begin{pmatrix}1 & 0 \\ -1/f & 1\end{pmatrix}$
- Spherical mirror, etc.

For scalar fields, Collins (1970) showed that this ABCD matrix induces a **linear canonical transform** (LCT) on the field:

$$
U_2(x') = \frac{1}{i\lambda B}
\exp\left[\frac{i\pi D}{\lambda B} x'^2\right]
\int_{-\infty}^{\infty} U_1(x)
\exp\left[\frac{i\pi A}{\lambda B} x^2\right]
\exp\left[-\frac{i2\pi}{\lambda B} x x'\right] dx,
$$

for $B \neq 0$. This is exactly what `lct.py` implements in 2D.

Key special cases:

- **Fraunhofer / Fourier transform**:
  $$
  \begin{pmatrix} 0 & f \\ -1/f & 0 \end{pmatrix},
  $$
  no quadratic phases; pure Fourier kernel.
- **Fresnel free space**:
  $$
  \begin{pmatrix} 1 & z \\ 0 & 1 \end{pmatrix},
  $$
  strong quadratic phases; numerical trouble for large Fresnel numbers.

The code implements the Collins integral via a **Soummer-style two-sided Matrix Fourier Transform** (MFT), which is numerically stable and supports arbitrary input/output samplings.

Relevant references:

- B. Collins, “Lens system diffraction integral written in terms of matrix optics,” *Applied Optics* 9(11), 2513–2519 (1970).
- H. M. Ozaktas, Z. Zalevsky, and M. A. Kutay, *The Fractional Fourier Transform*, Wiley, for a thorough treatment of LCTs.

### 2.3 Gaussian beams and the q-parameter

For systems that are approximately Gaussian-beam-like, you can track the field envelope via the complex q-parameter:

$$
\frac{1}{q(z)} = \frac{1}{R(z)} - i\frac{\lambda}{\pi w(z)^2},
$$

where:

- $w(z)$ is the $1/e$ amplitude radius,
- $R(z)$ is the radius of curvature,
- $\lambda$ is the wavelength.

The q-parameter transforms under ABCD matrices via:

$$
q' = \frac{Aq + B}{Cq + D}.
$$

This gives **analytic estimates** for:

- beam radius $w(z)$,
- curvature $R(z)$,
- Rayleigh range $z_R$,
- divergence angle.

The code uses this to:

- propagate a Gaussian “pilot beam” through the ABCD system (`gauss_beam.py`),
- obtain $w(z)$ and $\text{curv}(z)$ at any plane,
- choose physically sensible **output FoVs** and curvature parameters for residual LCTs.

Reference: A. E. Siegman, *Lasers*, especially Ch. 17–19.

### 2.4 Angular Spectrum Method (ASM)

The angular spectrum method expands the field in plane waves. In Fourier space:

$$
U(x, y, z) \leftrightarrow \tilde{U}(k_x, k_y, z),
$$

$$
\tilde{U}(k_x, k_y, z) = \tilde{U}(k_x, k_y, 0)
\exp\left( i z \sqrt{k^2 - k_x^2 - k_y^2} \right),
$$

with $k = 2\pi/\lambda$.

Under the **paraxial approximation**:

$$
\sqrt{k^2 - k_x^2 - k_y^2} \approx k - \frac{k_x^2 + k_y^2}{2k},
$$

leading to the familiar Fresnel propagator.

ASM properties:

- Naturally implemented on **square, uniformly sampled grids**.
- Pairs very well with FFTs; padding controls aliasing.
- Works well in the **near field / moderate propagation** for a fixed FoV.

The code in `asm.py`:

- Builds **FFT-grid kernels** for paraxial propagation.
- Provides **diagnostics** to suggest padding factors and report Fresnel numbers.
- Applies the kernel via standard FFT/IFFT loops.

Reference: J. W. Goodman, *Introduction to Fourier Optics*, Ch. 3. Also any modern text on Fourier optics or digital holography.

### 2.5 Fraunhofer and focal-plane propagation

At a focal plane of a lens (or imaging system) obeying Fraunhofer conditions, the field is proportional to the 2D Fourier transform of the pupil-plane field:

$$
U_f(x', y') \propto \mathcal{F}\{ U_p(x, y) \}(f_x, f_y),
$$

with frequency coordinates related to physical coordinates by:

$$
x' = \lambda f f_x, \quad y' = \lambda f f_y.
$$

`fraunhofer.py` implements this more generally via an MFT:

- You specify **input pupil sampling** (size + pixel scale),
- **output focal-plane sampling** explicitly,
- the code returns a properly normalised focal-plane field on your chosen grid.

This is just the LCT for $M = \begin{pmatrix}0 & f \\ -1/f & 0\end{pmatrix}$, implemented in a dedicated module for convenience.

Reference: Goodman, *Introduction to Fourier Optics*, Ch. 4.

---

## 3. Sampling, grids, and normalisation

### 3.1 Grids and coordinate specs

All propagators assume **separable, rectilinear grids** per axis. That is:

- You have 1D coordinate arrays $x$ and $y$ that are linearly spaced:
  - equal spacing per axis,
  - $x$ and $y$ can have different spacings (**anisotropic ok**),
  - but no skew or non-separable geometries.

Two ways to specify grids:

1. **Explicit coordinates**: `(x, y)` where each is a 1D array.
2. **CoordSpec-like shorthand** (internal, in helper functions): `(N, dx)` or `(N, (dx, dy))`.

All *core* routines (LCT, curvature phases, etc.) operate on **explicit $(x, y)$** tuples; helper functions can translate from `(N, dx)` to `(x, y)` using `dLux.utils.nd_coords`.

### 3.2 MFT sampling: Soummer parameter and phase slope

The basic unitless 1D MFT kernel is:

$$
K_{jk} = \exp\left( i \alpha x_{\text{in},k} x_{\text{out},j} \right) w,
$$

with:

- $\alpha$ a scalar coefficient (e.g. $-2\pi/(\lambda B)$ for LCT),
- $w$ an input-sample weight (e.g. $dx$ or 1).

Two important diagnostics:

1. **Soummer-like “s” parameter**  
   Roughly quantifies “how much phase the kernel accumulates across the array”.

   For uniform grids:

   $$
   s \sim \frac{N\, dx_\text{in}\, dx_\text{out}}{\lambda |B|},
   $$

   with:

   - $s \ll 1$: easy, over-sampled,
   - $s \gtrsim 1$: approaching aliasing.

2. **Phase-slope sampling**  

   We ensure the **phase increment per pixel** at the edges is $\le \pi$. For example:

   $$
   \Delta\phi_{\text{in,max}} \approx |\alpha| X_\text{out} dx_\text{in},
   $$

   and define a Nyquist ratio:

   $$
   p_\text{in} = \frac{\pi}{\Delta\phi_{\text{in,max}}},
   $$

   with $p_\text{in} \ge 1$ considered “safe enough”.

The MFT diagnostics in `mft.py` / `lct.py` expose:

- Kernel sampling parameter(s).
- Input/output phase-slope Nyquist ratios.

You’re expected to inspect these (or build higher-level helpers) rather than having the code silently clamp or resample.

### 3.3 Curvature sampling

A pure quadratic phase on a 1D grid:

$$
\phi(x) = \frac{\pi}{\lambda} \,\text{curv}\, x^2,
$$

is Nyquist-sampled if the edge phase increment:

$$
\Delta\phi_\text{curv,max} \approx
\left|\frac{2\pi}{\lambda} \,\text{curv}\, X\, dx\right|
$$

is $\le \pi$. The curvature sampling ratio is:

$$
p_\text{curv} = \frac{\pi}{\Delta\phi_\text{curv,max}}
= \frac{\lambda}{2\pi|\text{curv}| X dx}.
$$

If $p_\text{curv} \ge 1$, the spherical-like phase is “safe” on that grid.

`curvature.py` provides helpers to:

- build quadratic phases on grids (`quad_phase`),
- compute curvature from $R$ or $q$,
- propagate curvature via ABCD,
- compute curvature Nyquist ratios.

### 3.4 ASM diagnostics

ASM diagnostics exploit the usual relationships between:

- grid extent $D = N d$,
- Fresnel number $F = D^2/(\lambda z)$,
- diffraction spreading and aliasing.

`asm_diagnostics` (or its simplified variant) returns things like:

- Fresnel number $F$,
- maximum spatial frequency,
- suggested padding factor $Q$,
- aliasing / spreading-based footprint estimates.

You can then select a padding factor $Q$ that keeps truncation and wrap-around under control.

### 3.5 Normalisation conventions

All propagators follow a common, **energy-preserving discrete convention**:

- If the pupil field is normalised such that
  $$
  \sum |U_\text{pupil}|^2 \approx 1,
  $$
- then the propagated field is scaled so that:
  $$
  \sum |U_\text{plane}|^2
  $$
  approximates the same physical energy (modulo truncation due to finite FoV).

This means:

- PSFs **sum to $\le 1$** on finite grids (energy outside FoV is simply not captured).
- Changing FoVs while keeping sampling consistent will change how much of the PSF you capture, but not the inherent energy scaling.

`fraunhofer.py` and `lct.py` explicitly separate:

- the physics-driven prefactors (e.g. $1/(i\lambda B)$),
- and a discrete **pixel-scale ratio** `scale = sqrt((dx_out*dy_out)/(dx_in*dy_in))`.

This makes the normalisation $E^2$-conserving in the discrete sense.

---

## 4. Module overview

### 4.1 `coords.py`

Utilities for **grid and coordinate handling**:

- Turn shorthand specs `(N, dx)` or `(N, (dx, dy))` into explicit `(x, y)` arrays.
- Handle:
  - scalar $N \rightarrow N_x = N_y = N$,
  - scalar $dx \rightarrow dx = dy$.

There are no physics here; just consistent grid definition.

### 4.2 `curvature.py`

Utilities for **quadratic phases and curvature**:

- `r2_coords(coords)`: build $r^2 = x^2 + y^2$ from separable coordinates.
- `quad_phase(coords, lam, curv)`: build $\exp(i \pi\,\text{curv}\, r^2 / \lambda)$.
- `apply_curv(u, coords, lam, curv)`: apply spherical-like phase.
- `remove_curv(u, coords, lam, curv)`: remove spherical-like phase.
- `curv_from_R(R)`, `curv_from_q(q, lam)`: convert radius ($R$) or q-parameter to curvature.
- `propagate_curv(ABCD, curv_in)`: propagate curvature via ABCD.

Also contains **residual LCT helpers**:

- `residual_abcd(ABCD, curv_in, curv_out)`: build a residual ABCD with quadratics factored out.
- `residual_curv_cancel(ABCD)`: choose curvatures that cancel the LCT’s intrinsic quadratics ($a_\text{res} = d_\text{res} = 0$).
- Curvature sampling diagnostics.

This is the key “glue” for residual / curvature factoring.

### 4.3 `abcd.py`

Core ABCD-matrix utilities:

- Constructors:
  - `abcd_surface_power(power)`,
  - `abcd_lens(f)`,
  - `abcd_mirror(R)`,
  - `abcd_free_space(z)`,
  - `abcd_fraunhofer(f)` (Fourier-transform matrix).
- Composition:
  - `compose_abcd([M1, M2, ...])` → overall ABCD.
- Classification:
  - `is_surface`, `is_free_space`.
- Derived properties:
  - `abcd_effective_focal_length`,
  - `abcd_paraxial_power`,
  - `abcd_geometric_magnification`,
  - `abcd_angular_magnification`,
  - `abcd_front_focal_length`, `abcd_back_focal_length`,
  - `abcd_unimodularity`.

This keeps all ray-based design logic separate from field propagation.

Reference: A. Yariv and P. Yeh, *Photonics*, Ch. on paraxial ray matrices. Also Goodman.

### 4.4 `gauss_beam.py`

Gaussian beam / q-parameter utilities:

- `q_from_w_R(w, R, lam)` and `w_R_from_q(q, lam)`.
- `propagate_q(M, q)`, `propagate_q_chain(M_list, q0)`.
- Basic beam properties:
  - `w0_from_diameter(D)`,
  - `rayleigh_range(w0, lam)`,
  - `divergence_angle(w0, lam)`.

This is used as a **pilot model** for beam footprint and curvature across an optical system. It is not a full Gaussian field simulator; instead it informs sampling and FoV choices for the more general propagators.

### 4.5 `mft.py`

Low-level **Matrix Fourier Transform** utilities:

- `_mft_kernel_1d(x_in, x_out, alpha, weight)`: private 1D kernel builder.
- `mft(u, Kx, Ky, left_conj=False, right_conj=False)`:
  - applies a separable 2D MFT using 1D kernels.
- `mft_kernels(spec_in, spec_out, alpha, weight)`:
  - build 1D MFT kernels for given input/output specs or coords.

Diagnostics:

- `mft_sampling_parameter(x_in, x_out, alpha)`: Soummer-like parameter.
- `mft_phase_parameter(x_in, x_out, alpha)`: phase-increment-based Nyquist ratios.

This code is completely unitless; all $\lambda$, $B$, etc. are handled by higher-level modules (Fraunhofer, LCT, ASM). This separation makes it easier to cache and reuse kernels.

Reference: T. A. Soummer et al., “Fast computation of Lyot-style coronagraph propagation,” *ApJ* 669, 642–656 (2007). Also Pueyo & Norman (2013) for coronagraphic propagation using MFTs.

### 4.6 `fraunhofer.py`

Fraunhofer / far-field propagation via MFT, basically LCT with ABCD = Fraunhofer matrix.

- `fraunhofer_kernels(N_in, d_in, N_out, d_out, lam, f)`:
  - builds scalar `S` and MFT kernels `Kx, Ky` for uniform grids.
- `fraunhofer_kernels_from_coords(coords_in, coords_out, lam, f)`:
  - same for arbitrary coordinate grids.
- `fraunhofer_kernel_prop(u_pupil, S, Kx, Ky)`:
  - apply precomputed kernels.
- `fraunhofer_prop_mft(u_pupil, d_in, N_out, d_out, lam, f)`:
  - high-level uniform-grid interface.
- `fraunhofer_prop_coords(u_pupil, coords_in, coords_out, lam, f)`:
  - arbitrary-grid interface.

This is the recommended way to propagate from a pupil to a focal plane when your system is well described by a single Fraunhofer transform.

### 4.7 `asm.py`

Angular Spectrum Method:

- `asm_diagnostics(N, d, lam, z)`:
  - returns useful quantities for judging aliasing and padding requirements.
- `asm_kernel(N_fft, d, lam, z, paraxial=True)`:
  - builds the transfer function $H(k_x, k_y; z)$ on FFT grid.
- `asm_fft_cached(u, S, H, Q, crop=True)`:
  - applies ASM on a padded grid with precomputed kernel.
- `asm_prop_fft(u, lam, z, d, Q, paraxial=True, crop=True)`:
  - high-level FFT-based ASM propagator.

The module is deliberately restricted:

- **Square grids only**, with scalar spacing `d`.
- Focused on **paraxial**, energy-preserving propagation.
- The code **does not attempt to auto-tune $Q$**; you are expected to use diagnostics.

ASM is best for:

- near-field evolution on a fixed FoV,
- exploratory wavefront propagation where you want to “see the whole beam” on one grid.

### 4.8 `lct.py`

Core **Linear Canonical Transform** implementation:

- Low-level kernel builders:
  - `lct_kernels_from_coords(coords_in, coords_out, lam, ABCD)`,
  - `lct_kernels(N_in, d_in, N_out, d_out, lam, ABCD)` (uniform-grid convenience).
- Cached application:
  - `lct_cached(u_in, pre, Kx, Ky, post, pref, scale)`.
- High-level propagation:
  - `lct_prop_uniform(u_in, d_in, N_out, d_out, lam, ABCD)`,
  - `lct_prop_coords(u_in, coords_in, coords_out, lam, ABCD)`.

Residual / curvature-aware LCT:

- `lct_prop(u_in, coords_in, coords_out, lam, ABCD, curv_in=None, curv_out=None, mode="physical"|"cancel"|"manual", strip_input=True, return_residual=False)`:
  - interprets input curvature and ABCD,
  - builds a residual ABCD (via `curvature.residual_abcd`),
  - optionally removes input curvature, applies residual LCT, and re-applies output curvature.

Modes:

- `"physical"`:
  - If `curv_in` is `None`, assume flat input.
  - Propagate curvature using `propagate_curv`.
- `"cancel"`:
  - Choose curvatures so the residual LCT has no quadratic phases ($a_\text{res} = d_\text{res} = 0$).
  - Maximises numerical headroom, but residual field phase is not directly the physical one.
- `"manual"`:
  - Use user-specified `curv_in`, `curv_out`.

Sampling diagnostics:

- `lct_sampling_parameter`, `lct_phase_parameter`:
  - Soummer-style kernel sampling and phase-slope diagnostics.
- `lct_sampling_metrics(...)` (or similar):
  - combined metrics summarising kernel and curvature sampling health.

This is the **core engine** for:

- connecting arbitrary planes in multi-element systems,
- mapping pupils to PSF patches at arbitrary sampling,
- defocused or relay-plane PSFs,
- embedding optics in differentiable models.

---

## 5. Typical workflows

### 5.1 Pupil → focal-plane PSF

- Build pupil grid and field.
- Choose output grid to match desired $\lambda/D$ sampling.
- Use `fraunhofer_prop_mft` (or `lct_prop` with Fraunhofer ABCD).

Example:

```python
u_pup = ...  # complex pupil field, shape (Ny, Nx)
lam = 4e-6
f = 137.0
D = 6.6
N_pup = u_pup.shape[0]
dx_pup = D / N_pup

# 64x64 PSF with ~1 pixel per λ/D
N_out = 64
dx_out = lam * f / (N_pup * dx_pup)

u_psf = fraunhofer_prop_mft(
    u_pupil=u_pup,
    d_in=dx_pup,
    N_out=N_out,
    d_out=dx_out,
    lam=lam,
    f=f,
)
```

### 5.2 Multi-plane Fresnel system with LCT + ABCD

- Define an optical chain as a list of ABCD matrices using `abcd_*`.
- Compose them or apply them segment-by-segment.
- Use `lct_prop` with the appropriate ABCD and coordinates for each segment.

Example:

```python
M1 = abcd_free_space(z1)
M2 = abcd_lens(f1)
M3 = abcd_free_space(z2)

ABCD_sys = compose_abcd([M1, M2, M3])

u_out = lct_prop(
    u_in=u_in,
    coords_in=(x_in, y_in),
    coords_out=(x_out, y_out),
    lam=lam,
    ABCD=ABCD_sys,
    mode="physical",
    curv_in=0.0,
)
```

### 5.3 Residual LCT for strongly curved wavefronts

When the naïve Collins integral is badly sampled (large quadratics), factor curvature out:

- Use `"cancel"` mode for maximal numerical headroom.
- Or `"physical"` mode with q-based curvature, to remove only the physical curvature.

Example (cancel mode, pupil to defocused plane):

```python
ABCD_z = ...  # system matrix to defocused image plane

u_defocus = lct_prop(
    u_in=u_pup,
    coords_in=(x_pup, y_pup),
    coords_out=(x_out, y_out),
    lam=lam,
    ABCD=ABCD_z,
    mode="cancel",
    strip_input=True,
    return_residual=False,
)
```

### 5.4 ASM + LCT hybrid

A sensible split:

- Use ASM (`asm_prop_fft`) on a fixed pupil-scale grid to track wavefront evolution over many $z$ on a wide FoV (near-field, relay pupils).
- Use LCT only for transitions that change FoV or sampling (e.g. pupil → PSF patch on detector).

You can also use the Gaussian beam (`gauss_beam`) throughout to maintain consistent FoVs and sampling per plane.

---

## 6. Coding conventions and design principles

### 6.1 JAX and numerical style

- All math is written in terms of `jax.numpy` (`np`) and `Array`.
- No sophisticated type hints beyond `Array | tuple | float | int`; anything fancier reduces readability for little gain.
- Side effects are minimised; most functions are **pure** (no global state).
- Low-level routines are kept simple enough to be `jit`-able and `vmap`-able.

JAX-specific considerations:

- Avoid Python `if` on array values in inner loops. Use `np.where` and `eps`-style stabilisation where needed.
- Broadcasting is used explicitly; shapes are documented.
- Kernels are separated from application (`*_kernels` vs `*_prop`) so you can cache kernels across calls.

### 6.2 Naming and structure

- **Prefixes**:
  - `abcd_*` for ray-matrix utilities.
  - `fraunhofer_*` for Fraunhofer/focal-plane routines.
  - `asm_*` for angular spectrum.
  - `mft_*` for MFT-specific helpers.
- **Suffixes**:
  - `_kernel` / `_kernels`: functions that build transfer functions.
  - `_prop`, `_kernel_prop`: functions that *apply* existing kernels.
  - High-level functions have simpler names (e.g. `lct_prop`, `fraunhofer_prop_mft`, `asm_prop_fft`).

Private helpers (internal use only) are prefixed with `_`.

### 6.3 Diagnostics vs enforcement

The design philosophy is:

- **Diagnostics are separate from propagation.**
- Propagators trust their inputs:
  - If you under-sample, you get aliasing.
  - If you choose insane FoVs, you lose energy off-grid.
- Sampling-checking and heuristics live in separate functions:
  - `asm_diagnostics`, `mft_sampling_parameter`, `lct_sampling_metrics`, etc.
  - They output scalar or small-struct metrics you can log, assert on, or feed into grid-selection logic.

This separation keeps the propagators lean and predictable, and avoids “magical” internal clipping.

---

## 7. References and further reading

Core references underpinning this module:

- **Fourier optics / scalar diffraction**
  - J. W. Goodman, *Introduction to Fourier Optics*, 3rd ed., Roberts & Co.
  - M. Born and E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press.

- **Gaussian beams and q-parameter**
  - A. E. Siegman, *Lasers*, University Science Books.

- **ABCD matrices and paraxial optics**
  - A. Yariv and P. Yeh, *Photonics*, Oxford University Press.
  - Saleh & Teich, *Fundamentals of Photonics*, 2nd ed., Wiley.

- **Collins integral and LCT**
  - B. Collins, “Lens system diffraction integral written in terms of matrix optics,” *Appl. Opt.* 9(11), 2513–2519 (1970).
  - H. M. Ozaktas, Z. Zalevsky, M. A. Kutay, *The Fractional Fourier Transform*, Wiley.

- **Angular spectrum method**
  - J. W. Goodman, *Introduction to Fourier Optics*, Ch. 3.
  - Standard digital holography texts (for FFT implementations of ASM).

- **Matrix Fourier transforms and high-contrast imaging**
  - T. A. Soummer et al., “Fast computation of Lyot-style coronagraph propagation,” *ApJ* 669, 642–656 (2007).
  - L. Pueyo and C. Norman, “High-contrast imaging with an arbitrary aperture: optical design and point-spread function reconstruction,” *ApJ* 769, 102 (2013).

This list is intentionally not exhaustive, but it covers the main theoretical pillars: Fresnel diffraction, LCTs, Gaussian beams, ASM, and MFT-based coronagraphic propagation.

---

This overview should give you enough context to:

- understand what each module is doing and why,
- reason about sampling and aliasing in a physically meaningful way,
- extend the library with new propagators or diagnostics,
- and embed these routines into larger differentiable models safely.

If you add new functionality, try to keep to the same pattern: physics-first, small composable building blocks, and diagnostics separated from propagation.
