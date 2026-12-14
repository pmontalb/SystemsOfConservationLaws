# SystemsOfConservationLaws

A GPU-accelerated C++20 solver suite and interactive [`ImVis`](submodules/imvis) laboratory for **1D and 2D hyperbolic systems of conservation laws**, built on [`CmakeUtilities`](cmake), [`LinearAlgebra`](submodules/LinearAlgebra), [`PdeFiniteDifferenceSolver`](submodules/PdeFiniteDifferenceSolver), and [`ImVis`](submodules/imvis).

---

## Visual Showcase (`ConservationViewer`)

### 1. 1D Inviscid Burgers Jump ($u_L < u_R$ Rarefaction, $N = 256$)
| WENO Evolution (`burgers_1d.gif`) | All 16 Schemes (`burgers_1d_rarefaction.png`) |
| :---: | :---: |
| ![1D Burgers WENO Animation](docs/media/burgers_1d.gif) | ![1D Burgers All Schemes](docs/media/burgers_1d_rarefaction.png) |

*Compares all 16 schemes from `PdeFiniteDifferenceSolver` (`Upwind1`, `Lax-Friedrichs`, `Lax-Wendroff`, `MUSCL-Minmod/VanLeer/Superbee/MC`, `ENO2/3/5`, `WENO3/5/9-JS`, and `WENO3/5/9-Z`) against the exact Riemann rarefaction wave on GPU.*

### 2. 1D Euler Shock Tubes (Sod & Lax, $N = 256$)
| Sod's Shock Tube (WENO5/9, Animated) | Sod's Shock Tube (All 11 Solvers) | Lax's Shock Tube (All 11 Solvers) |
| :---: | :---: | :---: |
| ![Sod Shock Tube Animation](docs/media/sod_shock_tube.gif) | ![Sod Shock Tube](docs/media/sod_shock_tube.png) | ![Lax Shock Tube](docs/media/lax_shock_tube.png) |

### 3. 1D Moving Piston (ALE Moving-Grid Euler, $N = 256$)
| ALE Evolution (`piston_1d.gif`) | All 4 ALE Solvers (`piston_1d.png`) |
| :---: | :---: |
| ![1D Moving Piston Animation](docs/media/piston_1d.gif) | ![1D Moving Piston](docs/media/piston_1d.png) |

*Arbitrary Lagrangian-Eulerian (`ALE Rusanov`, `ALE HLL`, `ALE HLLC`, `ALE MUSCL-HLLC`) on a moving domain $[x_p(t), L]$ with moving piston wall $x_p(t) = u_p t$ and exact moving-wall Riemann pressure flux against the exact Rankine-Hugoniot piston shock.*

### 4. 2D Euler Riemann Problem (Lax–Liu Configuration 3, `WENO5-Z`, $1024 \times 1024$ FP32)
| 2D Density Evolution (`riemann_2d.gif`) | 2D Density + Velocity Field (`riemann_2d.png`) |
| :---: | :---: |
| ![2D Euler Riemann Evolution](docs/media/riemann_2d.gif) | ![2D Euler Riemann Velocity Field](docs/media/riemann_2d.png) |

*Runs on CUDA (`1024 × 1024` FP32 `WENO5-Z` + Roe characteristic projection + SSP-RK3) with 2D `Imagesc` and optional 3D `Plot3D` surface rendering, GPU `Quiver` velocity field overlay, contour lines, and per-scheme timestep caching for instant artefact comparison.*

### 5. 2D Euler Holed Domain & Moving Cavities (`WENO5-Z`, $1024 \times 1024$ FP32, `Turbo`)
| Holed Domain: Mach 2.0 Shock Diffraction | Moving Cavity: Subsonic ($M = 0.65$) | High-Speed Moving Cavity: Supersonic ($M = 2.5$) |
| :---: | :---: | :---: |
| ![Holed Domain Mach 2.0 Shock](docs/media/riemann_holed_shock.gif) | ![Subsonic Moving Cavity](docs/media/riemann_moving_cavity_subsonic.gif) | ![Supersonic Moving Cavity](docs/media/riemann_moving_cavity_supersonic.gif) |

*2nd-order immersed-boundary moving slip wall (`Circle` and `Square` cavities) with bilinear fluid-only mirror interpolation, moving-wall normal reflection, and SSP-RK3 stage-accurate cavity tracking on CUDA.*

### 6. Empirical Convergence Orders (`ConvergenceTests`)
![Convergence Orders Log2-Log2](docs/media/convergence_orders.png)

| Problem | Scheme | Theoretical Order | Verified in `ConservationLawsTests` |
| --- | --- | :---: | :---: |
| **1D Burgers (Smooth)** | `Upwind1` / `LaxFriedrichs` | $1$ | $\approx 1.0$ |
| **1D Burgers (Smooth)** | `LaxWendroff` | $2$ | $\approx 2.0$ |
| **1D Burgers (Smooth)** | `ENO3 + SSP-RK3` | $3$ | $\approx 3.0$ |
| **1D Burgers (Smooth)** | `WENO5-Z + SSP-RK3` | $5$ | $\approx 5.16$ |
| **1D Burgers (Smooth)** | `WENO9-JS / WENO9-Z + SSP-RK3` | $9$ | $\approx 8.56 / 8.43$ |
| **1D Burgers (Rarefaction Jump)** | `WENO5-Z + SSP-RK3` | $1$ | $\approx 1.0$ |
| **1D Euler (Smooth Entropy Wave)** | `HLLC` / `MUSCL` / `ENO3` / `WENO5-Z` | $1 / 2 / 3 / 5$ | $\approx 1.0 / 2.0 / 3.0 / > 4.5$ |
| **1D Sod Shock Tube & Moving Piston** | `WENO5-HLLC` / `ALE-HLLC` | $O(h^1)$ ($L_1$) | $> 0.7$ |
| **2D Euler (Isentropic Vortex)** | `HLLC` / `MUSCL-HLLC` / `WENO5-Z` | $1 / 2 / 5$ | $\approx 1.0 / 2.0 / > 4.6$ |

---

## Building & Running

### CUDA GPU Build (Recommended)
```bash
git submodule update --init --recursive
cmake --preset=gcc-cuda-release
cmake --build --preset=gcc-cuda-release -j
ctest --preset=gcc-cuda-release --output-on-failure
```

### CPU Build
```bash
cmake --preset=clang-release
cmake --build --preset=clang-release -j
ctest --preset=clang-release --output-on-failure
```

### Applications
```bash
# Interactive 5-tab ImVis viewer (CUDA build)
./cmake-build-gcc-cuda-release/bin/ConservationViewer

# Regenerate all PNGs and GIFs
./cmake-build-gcc-cuda-release/bin/ConservationViewer --capture-media docs/media
```

## Project Layout

- [`ConservationLaws/Burgers1D.h`](ConservationLaws/Burgers1D.h) — 1D Burgers jump & smooth solvers via `PdeFiniteDifferenceSolver` (all 16 schemes on host & CUDA) + exact Riemann & characteristic solutions.
- [`ConservationLaws/Euler1D.h`](ConservationLaws/Euler1D.h) — 1D Euler system (`LaxFriedrichs`, `LaxWendroff`, `Rusanov`, `Hll`, `Hllc`, `MusclHllc`, characteristic-wise `Eno3Hllc`, `Eno5Hllc`, `Weno3Hllc`, `Weno5Hllc`, `Weno9Hllc`), exact Riemann solver (Sod & Lax), and multi-scheme ALE moving piston.
- [`ConservationLaws/Euler2D.h`](ConservationLaws/Euler2D.h) — 2D Euler host & device (`Euler2DSimulationDevice`) solvers (`Rusanov`, `Hll`, `Hllc`, `MusclHllc`, Roe characteristic-wise `Eno3Hllc`, `Eno5Hllc`, `Weno3Hllc`, `Weno5Hllc`, `Weno9Hllc` + SSP-RK3), Lax–Liu 2D Riemann problems, holed/moving-cavity immersed boundaries (`Circle`/`Square`), and Shu's isentropic vortex.
- [`ConservationLaws/Kernels/Device/EulerKernels.cu`](ConservationLaws/Kernels/Device/EulerKernels.cu) — Coalesced 1D/2D CUDA kernels reusing `PdeSolver/Kernels/Device/Weno.cuh` & `Eno.cuh` in FP32 and FP64.
- [`ConservationLaws/Convergence.h`](ConservationLaws/Convergence.h) — $L_1/L_2/L_\infty$ norms, refinement tables, and $\log_2$–$\log_2$ OLS slope fitting.
- [`apps/ConservationViewer/Main.cpp`](apps/ConservationViewer/Main.cpp) — Interactive `ImVis` viewer (live playback, FP32/FP64 toggle, 2D + 3D surface view, GPU velocity quiver overlay, per-scheme timestep cache, frame timing) and `--capture-media` generator.
- [`test/unit/`](test/unit/) — GoogleTest suite (`ConservationLawsTests`, 14 tests).
