# Article Code Collections

Welcome! This repository hosts code implementations and clean, runnable models supporting technical articles published under the **Stellar Priors** and other publications.

## 📁 Repository Projects

Each folder inside this repository corresponds to a specific publication series:

### [Mastering Spatial Interpolation](geneva_spatial_interpolation/)
A 4-part series covering spatial interpolation methods:
- **Part 1**: Polynomials & B-Splines
- **Part 2**: Local Interpolation Models (NN, IDW & RBF)
- **Part 3**: Geostatistics & Kriging
- **Part 4**: Spatial Machine Learning

For setup and run instructions, please refer to the project [README](geneva_spatial_interpolation/README.md).

### [Validating Spatial Interpolation: Beyond LOOCV](validating_spatial_interpolation/)
Cross-validation protocols and spatial benchmark suite for spatial interpolation:
- Ground truth synthetic Geneva microclimate & irregularly sampled sensor network
- Spatial autocorrelation bias in standard random CV & Leave-One-Out (LOOCV)
- Spatial block holdout & quadrant-based extrapolation benchmarking
- Buffered Leave-One-Out cross-validation across varying exclusion radii
- Point process topology analysis (uniform random, clustered, transects, regular grids)
- First-principles NumPy/SciPy solvers (Polynomial surface, IDW, Thin-Plate Spline RBF, Ordinary Kriging)
- Empirical error degradation vs. distance to nearest observation station

For setup, reproduction benchmarks, and unit tests, please refer to the project [README](validating_spatial_interpolation/README.md).

### [The Discovery of the Hulse-Taylor Binary Pulsar](hulse_taylor_pulsar_discovery/)
First-principles physics models and visualization suite for PSR B1913+16:
- Pulsar lighthouse geometry & orbital Doppler modulation
- Historical 1974 Arecibo discovery logs & orbital turnaround
- 3D Keplerian orbital geometry & radial velocity curves
- Post-Keplerian mass-mass constraints ($\dot{\omega}$, $\gamma$)
- Gravitational radiation & cumulative orbital period decay ($\dot{P}_b$)

For setup, execution, and unit tests, please refer to the project [README](hulse_taylor_pulsar_discovery/README.md).

### [Beyond Kepler: Perturbations and the Stability of the Solar System](beyond_kepler_solar_system_stability/)
Celestial mechanics models and visualization suite for planetary perturbation theory:
- Instantaneous osculating orbit & two-timescale dynamical separation
- Heliocentric disturbing function geometry & 4-stage analytical progression
- Orbital phase averaging & the Solar System timescale hierarchy
- Regularized eccentricity vector $(k, h)$ in the complex plane
- Laplace-Lagrange secular eigenvalue theory & collective normal modes
- Resonant 5:2 commensurability & the Great Inequality of Jupiter and Saturn
- Classical stability criteria vs. nonlinear chaotic diffusion

For setup, execution, and unit tests, please refer to the project [README](beyond_kepler_solar_system_stability/README.md).

### [Navier–Stokes Blow-Up: Fluid Regularity and Vortex Dynamics](navier_stokes_blow_up/)
Mathematical models and visualization suite for fluid mechanics, regularity criteria, and blow-up dynamics:
- Eulerian local vs. Lagrangian convective acceleration & material derivative
- 3D vortex filament stretching, strain alignment, and core thinning
- 2D vorticity conservation & exact vanishing of vortex stretching
- Energy balance, viscous dissipation sink, and $L^2$ global bounds
- Finite kinetic energy concentration with divergent velocity gradients
- Navier–Stokes scaling symmetries, critical spaces, and $L^3$ critical threshold
- Anisotropic core contraction and singular blow-up architecture

For setup, execution, and unit tests, please refer to the project [README](navier_stokes_blow_up/README.md).

### [From Newton to Hamilton: The Road to Modern Dynamics](the_road_to_modern_dynamics/)
First-principles mathematical models and scientific visualization suite for analytical mechanics and Hamiltonian dynamics:
- Cartesian constraints vs. generalized coordinates & reduction of degrees of freedom
- Historical analytical mechanics synthesis (Euler, d'Alembert, and Lagrange)
- Multi-system taxonomy across 1D and 2D holonomic configuration spaces
- Lagrangian configuration space $TQ$ vs. Hamiltonian phase space $T^*Q$ via Legendre transformation
- Nonlinear pendulum phase space $(\theta, p_\theta)$: libration, rotation, and homoclinic separatrix
- Hamilton–Jacobi canonical theory & optical-mechanical wave analogy (Hamilton & Jacobi)
- Celestial perturbation limits and the transition to Poincaré's qualitative dynamics

For setup, execution, and unit tests, please refer to the project [README](the_road_to_modern_dynamics/README.md).

### [From Poincaré to Chaos: The Road to Modern Dynamics II](the_road_to_modern_dynamics_2/)
First-principles mathematical models, numerical simulations, and geometric visualization suite for qualitative dynamics and chaos theory:
- Planar qualitative dynamics: singular points (nodes, saddles, centers, foci) & the Poincaré–Bendixson theorem
- Three-body problem: Euler collinear & Lagrange equilateral configurations, circular restricted 3-body problem (CRTBP), and Jacobi constant
- Poincaré return maps & surfaces of section: reduction of continuous flows, Floquet multipliers, and orbital stability
- Area-preserving twist maps & the Poincaré–Birkhoff theorem: fixed points on an annulus and alternating periodic orbits
- Non-integrability & the homoclinic tangle: transverse invariant manifold intersections and chaotic dynamics
- Conservative double pendulum: Lagrangian derivation, energy conservation, mixed regular/chaotic phase space, and Poincaré sections
- Historical timeline: from Poincaré's prize memoir and Bendixson to Birkhoff, Lorenz, and Smale

For setup, execution, and unit tests, please refer to the project [README](the_road_to_modern_dynamics_2/README.md).

### [Order and Chaos: The Road to Modern Dynamics III](the_road_to_modern_dynamics_3/)
First-principles dynamical systems models, numerical integrations, IMCCE *La2010* orbital reconstructions, and animated visualization suite for Hamiltonian and dissipative chaos:
- Homoclinic tangles, Smale’s horseshoe stretching-and-folding construction, Cantor invariant set ($\Lambda = \bigcap_{n \in \mathbb{Z}} F^n(R)$), and symbolic dynamics (shift map & topological entropy $\ln 2$)
- Periodically forced undamped pendulum ($\ddot{\theta} + \sin\theta = A\cos(\Omega t)$): energy exchange, stroboscopic Poincaré maps, separatrix splitting, and homoclinic chaos
- Integrable Hamiltonian systems, Liouville–Arnold invariant tori, and action–angle motion ($\omega_1/\omega_2 = 2/3$ periodic vs. $\omega_1/\omega_2 = \sqrt{2}$ quasiperiodic)
- Kolmogorov–Arnold–Moser (KAM) theory: small divisors, resonance island chains, and persistence of deformed invariant curves across forcing amplitudes ($A = 0, 0.05, 0.20$)
- Dissipative chaos in the Lorenz system ($\sigma = 10, \rho = 28, \beta = 8/3$): thermal convection origin, phase-space volume contraction ($\nabla \cdot \mathbf{f} = -41/3$), strange attractor, and sensitive dependence from a $10^{-6}$ perturbation
- Secular planetary dynamics & chaos: two-mode linear Lagrange–Laplace oscillations ($e \in [0.06, 0.18]$), Earth–Mars secular resonance libration–circulation transitions, and *La2010a–d* orbital divergence (Laskar et al., 2011)

For setup, execution, and unit tests, please refer to the project [README](the_road_to_modern_dynamics_3/README.md).

### [Dynamical Systems: From Equations to Geometry](dynamical_systems_interpreting_motion/)
Mathematical models and geometric visualization suite for dynamical systems theory and nonlinear mechanics:
- Physical pendulum kinematics mapped into state space and directional vector fields
- Global Hamiltonian phase portrait: libration loops, rotation circulation, and homoclinic separatrix
- Local equilibrium classification via Jacobian eigenvalues: nodes, saddles, centers, and spirals
- Energy dissipation, phase-flow contraction, and emergence of stable attractors
- Poincaré surface of section, continuous flow reduction, and discrete return maps

For setup, execution, and unit tests, please refer to the project [README](dynamical_systems_interpreting_motion/README.md).

### [The 1922 Solar Eclipse: A More Precise Test of General Relativity](1922_solar_eclipse_expedition/)
Astrophysical models and scientific visualization suite for the Wallal light-deflection experiment:
- Gravitational starlight deflection geometry & hyperbolic fall-off ($\delta\theta \propto 1/\rho$)
- Trajectory comparison: Newtonian corpuscular vs. Einstein general-relativistic light deflection
- Wallal astrometric experimental design: Tahiti reference field vs. eclipse totality
- Twin Einstein camera optical architecture: 15-foot and 5-foot polar-axis cameras
- Intermediate-plate differential measurement technique & outer reference boundary ($r > 2^\circ$)
- Empirical solar-limb deflection results: Campbell & Trumpler (1923, 1928) vs. theoretical predictions

For setup, execution, and unit tests, please refer to the project [README](1922_solar_eclipse_expedition/README.md).


### [Interpolating Stars: Reconstructing Telescope Point Spread Functions](psf_spatial_interpolation/)
Astronomical data reduction, spatial statistics, and scientific visualization suite for telescope PSF modeling in weak gravitational lensing:
- Astronomical forward convolution model ($I_{\mathrm{obs}} = G * P_{\mathbf{r}} + N$) & weak lensing cosmic shear systematics
- Three physical observing regimes: smooth seeing-dominated Moffat (G1), optical aberrations + atmospheric turbulence (G2), and space-based diffraction pupil optics (S1)
- Dimensionality reduction via Principal Component Analysis (EigenPSFs) isolating spatial variation from pixel grids
- Benchmark evaluation across 7 spatial interpolation algorithms: Polynomial Regression, IDW, Thin-Plate RBF Splines, Ordinary Kriging, Universal Kriging (drift), MLP, and Random Forest
- Orthogonal error decomposition: separating PCA truncation error from spatial coefficient interpolation error
- Cosmological shape measurement metrics: Gaussian-weighted quadrupole moments ($Q_{ij}$), ellipticity components ($e_1, e_2$), squared size ($R^2$), multiplicative slope biases ($m_1, m_2$), additive offsets ($c_1, c_2$), and mean fractional size bias ($b_{R^2}$)
- Diagnostic visualization suite: focal-plane field grids, reconstruction fidelity scatter, and 21-model forest plots with nominal 95% confidence intervals

For setup, execution, benchmark replication, and unit tests, please refer to the project [README](psf_spatial_interpolation/README.md).

### [From a Nearly Uniform Universe to Galaxies and the Cosmic Web](from_primordial_fluctuations_to_cosmic_web/)
Cosmological perturbation models, power-spectrum calculations, and scientific visualization suite for cosmic structure formation:
- Jeans instability dispersion relation ($\omega^2 = c_s^2 k^2 - 4\pi G\rho_0$) & critical Jeans wavelength ($\lambda_J$)
- Friedmann–Lemaître cosmic expansion in comoving vs. physical coordinates & spatial curvature ($K = +1, 0, -1$)
- Causal structure: particle horizon, comoving Hubble radius $(aH)^{-1}$, and perturbation scale horizon entry
- Cosmic inflation & Hubble exit of quantum fluctuations ($\lambda_{\mathrm{phys}}/(2\pi) = a/k$ crossing $R_H = c/H$), and primordial curvature power spectrum $\mathcal{P}_{\mathcal{R}}(k)$: scale-invariant Harrison–Zel'dovich ($n_s = 1$) vs. Planck 2018 inflationary tilt ($n_s \approx 0.965$)
- Photon–baryon acoustic oscillations, Silk diffusion damping, and Planck 2018 CMB TT angular power spectrum
- Decoupled cold-dark-matter logarithmic Mészáros growth vs. baryon acoustic oscillations, matter transfer function $T(k)$, and linear matter power spectrum $P_m(k, a)$
- Nonlinear anisotropic collapse in the Zel'dovich approximation (sheets, filaments, nodes, and voids) & late-time $\Lambda\mathrm{CDM}$ growth factor $D(a)$ suppression

For setup, execution, and unit tests, please refer to the project [README](from_primordial_fluctuations_to_cosmic_web/README.md).

### [The Golden Age of Black Hole Physics (1963–1974)](the_golden_age_of_black_hole_physics/)
Relativistic numerical models, geodesic integrations, and scientific visualization suite for Kerr black holes and black-hole thermodynamics:
- Oppenheimer–Snyder gravitational collapse ($\tau$ vs. $t$) & Lense–Thirring gravitomagnetic frame dragging ($\propto J/r^3$)
- Petrov Type D classification, Goldberg–Sachs shear-free twisting congruences & Boyer–Lindquist oblate spheroidal geometry
- Kerr black-hole anatomy ($r_+$, $r_-$, ergosphere $r_e(\theta)$, ring singularity) & $(\ell=2, m=2, n=0)$ quasinormal ringdown
- Bound 3D Kerr geodesic orbits & nodal precession computed via `KerrGeoPy` (Schwarzschild vs. $a/m = 0.8$)
- Penrose rotational energy extraction ($E_0 = E_1 + E_2$ with $E_1 < 0$) & Hawking classical area theorem ($dA \ge 0$)
- Bekenstein Generalized Second Law ($\Delta S_{\mathrm{gen}} \ge 0$) & Hawking thermal radiation spectrum with greybody factors $\Gamma_\ell(\omega)$

For setup, execution, and unit tests, please refer to the project [README](the_golden_age_of_black_hole_physics/README.md).

### [Fisher Information and Parameter Uncertainty in Nonlinear Models](fisher_information_parameter_uncertainty/)
Statistical models, dual-parameterization optimization, spectral identifiability diagnostics, and visualization suite for nonlinear regression and subscriber growth forecasting (2020–2026 SEC EDGAR dataset):
- Initial $n = 8$ logistic fits: illusory goodness of fit ($R^2 = 0.9891$ with stopping iterate $K \approx 47.4\text{ billion}$) and forecast divergence across constrained saturation levels ($K \in \{4, 10, 50\}\text{ million}$)
- Scaled Jacobian geometry ($\widetilde{J} = JD$, cosine similarity $-0.9987$), dimensionless Fisher information matrix ($\widetilde{\mathcal{I}} = \frac{1}{\sigma^2}\widetilde{J}^\top\widetilde{J}$), spectral condition number ($\kappa \approx 2.6 \times 10^5$), and least-constrained parameter direction ($\mathbf{v}_3$)
- Sequential extension from $n = 8$ to $n = 24$ quarters: boundary regime ($K \to \infty$ for $n \le 14$), transition to finite optima at $n = 15$, condition-number reduction ($2.6 \times 10^5 \to 6.4 \times 10^2$), and local covariance invariance under diagonal parameter scaling
- Pairwise nominal 95% Fisher-based confidence ellipses across extending windows showing marginal shrinkage vs. persistent parameter correlations ($\rho_{K,t_0} \approx +0.995$) and early boundary crossings ($K < 0$)
- Delta-method forecast variance propagation ($\sigma_N^2 \simeq \nabla N^\top C\,\nabla N$), long-term projections through 2030, and out-of-sample stress testing against Q1–Q3 2026 SEC filings

For setup, execution, and unit tests, please refer to the project [README](fisher_information_parameter_uncertainty/README.md).

### [How Long to Fall to the Sun's Center?](time_to_reach_the_sun_center/)
Analytical gravitational free-fall models, BS2005-OP standard solar model numerical integration, energy-conservation verification, and scientific visualization suite:
- Dimensional analysis & nominal IAU 2015 solar scales ($\tau_\odot \simeq 26.55\;\mathrm{min}$, $g_\odot \simeq 274.2\;\mathrm{m\,s^{-2}}$, $v_\odot \simeq 437\;\mathrm{km\,s^{-1}}$)
- Closed-form & parametric trajectories across constant gravity ($37.54\;\mathrm{min}$), point mass ($29.49\;\mathrm{min}$), and homogeneous sphere ($41.70\;\mathrm{min}$)
- 1,268-zone BS2005-OP solar interior mass & density profiles ($89\%$ of $M_\odot$ within $0.5\,R_\odot$; central density $\approx 153\;\mathrm{g\,cm^{-3}}$)
- High-order Runge–Kutta (`DOP853`) radial integration ($t_{\mathrm{solar}} \simeq 30.65\;\mathrm{min}$, $v_{\mathrm{center}} \simeq 1,239\;\mathrm{km\,s^{-1}}$, peak gravity $8.6\,g_\odot$ at $0.166\,R_\odot$)
- Independent regularized mechanical-energy quadrature cross-check ($\Delta u_0 / u_0 \simeq 6.70 \times 10^{-11}$) & five-scheme interpolation sensitivity analysis (spread $< 0.004\;\mathrm{s}$)

For setup, execution, and unit tests, please refer to the project [README](time_to_reach_the_sun_center/README.md).

### [Why Are the Two Sides of the Moon So Different?](mystery_of_two_sides_of_the_moon/)
Planetary remote-sensing synthesis, spherical-harmonic GRAIL crustal modeling, lunar magma ocean and volcanism physics, and Blue Ghost / Apollo heat-budget analysis:
- Global near-side vs. far-side orthographic maps from LROC WAC imagery ($\sim 20\times$ larger near-side mare basalt coverage) and LOLA laser altimetry ($1,737.4\;\mathrm{km}$ reference sphere, South Pole-Aitken basin)
- $4\pi$ geodesy-normalized spherical-harmonic synthesis ($\ell_{\max} = 600$, $0.25^\circ$ grid) of the GRAIL crustal thickness model ($40.0\;\mathrm{km}$ global mean; $\sim 30\;\mathrm{km}$ in Oceanus Procellarum vs. $\sim 70\;\mathrm{km}$ in far-side highlands) and Lunar Prospector $0.5^\circ$ thorium abundance ($5\text{–}12\;\mathrm{ppm}$ around Mare Imbrium vs. $< 2\;\mathrm{ppm}$ in highlands)
- Lunar magma ocean fractional crystallization ($\sim 4.5\text{–}4.43\;\mathrm{Ga}$), anorthositic plagioclase flotation, subcrustal KREEP residual enrichment, and incompatible-element concentration $C_{\mathrm{liquid}} / C_0 = 1 / (1 - f)$
- Asymmetric volcanism mechanisms: hydrostatic magma negative-buoyancy pressure deficit $\Delta P_b = (\rho_{\mathrm{magma}} - \rho_{\mathrm{crust}}) g h$ ($9.72\;\mathrm{MPa}$ at $30\;\mathrm{km}$ vs. $22.68\;\mathrm{MPa}$ at $70\;\mathrm{km}$), radiogenic heating & KREEP solidus depression ($T > T_{\mathrm{solidus}}$), and South Pole-Aitken impact-induced mantle redistribution
- Subsurface Fourier thermal conduction ($q = k\,dT/dz$), complete 9-depth Mare Crisium **LISTER** regolith thermal profiles from Blue Ghost ($14 \pm 2\;\mathrm{mW\,m^{-2}}$) alongside Apollo 15 ($21 \pm 3\;\mathrm{mW\,m^{-2}}$) & Apollo 17 ($16 \pm 2\;\mathrm{mW\,m^{-2}}$), and crustal-mantle heat-budget decomposition ($q = q_m + \int_0^h A(z)\,dz$) quantifying hidden subcrustal radioactive enrichment

For setup, execution, and unit tests, please refer to the project [README](mystery_of_two_sides_of_the_moon/README.md).

### [What Is the Fastest Way to Cross a River?](fastest_way_to_cross_a_river/)
Analytical, variational, optimal-control, and Newtonian boat-dynamics models validated against October 2010 ADCP velocity measurements on the Rhône at Pyrimont:
- Still water and uniform longitudinal currents: vector kinematics, triangle-inequality global optimality, and reachability limit ($\beta = U/V = 1$)
- Nonuniform longitudinal shear profiles (Euler beta family): straight vs. constant-heading crossings, Jensen's inequality proof ($T_{\mathrm{constant}} \le T_{\mathrm{straight}}$), and profile-shape invariance
- Constrained Euler–Lagrange calculus of variations: optimal heading $\cos\theta(Y) = -q / [1 + q w(Y)]$, Brent root-finding, and bank-assisted navigation beyond $\beta = 1$
- Two-dimensional optimal control: Pontryagin's maximum principle, Zermelo's navigation equation, analytical incompressible transverse flow ($T/T_0 = (1+\gamma)^{-1/2}$), and localized vortex shooting
- Empirical evaluation on 224 quality-controlled ADCP transects at sections PY13 and PY17 (6 discharge stages, $117.9\text{–}432.8\;\mathrm{m^3/s}$), PCHIP reconstruction with `E1` linear bank extrapolation, and near-bank sensitivity
- Newtonian point-mass boat dynamics ($m_{\mathrm{eff}}\dot{\mathbf{v}} = \mathbf{F}_p - k_d\|\mathbf{v}_r\|\mathbf{v}_r$) solved via trapezoidal direct collocation (`N = 180`) with independent `DOP853` continuous ODE verification

For setup, reproduction workflows, and unit tests, please refer to the project [README](fastest_way_to_cross_a_river/README.md).

### [What Does Our Galaxy Really Look Like?](what_does_our_galaxy_look_like/)
Reproducible spiral-arm geometry models, Gaia DR4 classical Cepheid distance recalculations, far-side maser coverage analyses, and publication figures comparing seven primary (and additional extended) Galactic spiral-arm prescriptions:
- Seven spiral-arm models from six publications (`L06`, `HH14_HII`, `HH14_MULTI`, `R19`, `X23`, `S24`, `D25`), including all five prescriptions evaluated in Gaia DR4 Figure 22
- Extended comparison of historical and recent models (`TC93`, `V95`, `D00`, `CG21`, `LEM22`, `L26a` age variants) with non-regression checks across Experiments A–B9
- Classical Cepheid cross-match between Skowron et al. (2025) and Gaia DR4 (`N = 789` paired sample) with PWZ distance recalculation (`+10.5%` median shift; reddening dependence)
- Fair common-sample outer-disk test (`N = 53` Cepheids, `10–20 kpc`) comparing Drimmel (2025) against Hou & Han (2014) with 10,000-draw paired bootstrap confidence intervals
- Expanded far-side maser compilation (`N = 219` sources) testing the extrapolated Perseus–Sagittarius junction proposed by Xu et al. (2023)
- Independent from-scratch prescription validation (`138/138` checks) and unconstrained digitization of all 22 curves in Gaia DR4 Figure 22

For setup, reproduction workflows, supplementary figures, and unit tests, please refer to the project [README](what_does_our_galaxy_look_like/README.md).

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
