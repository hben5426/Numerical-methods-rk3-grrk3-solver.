""" 
Solver structure
----------------
solve_dimensionless_drop is the core solver. It integrates the
Young-Laplace equations, using the exact sphere when Bo = 0.
solve_physical_drop reuses it and adds a search for Bo.
solve_drop_bvp is used only for accuracy checks in Task 4.

solve_dimensionless_drop(bo, r_needle_bar)
    For a known Bo and dimensionless needle radius.
    Main results:
        "s_total_bar" : total arc length
        "v_bar"       : volume
        "s_bar"       : arc length along the profile
        "r_bar"       : profile radius
        "z_bar"       : profile height (z_bar[-1] is drop height)
        "phi"         : tangent angle in radians

solve_physical_drop(gamma, delta_rho, g, r_needle, volume)
    For known physical quantities. Inputs are in SI units
    (N/m, kg/m^3, m/s^2, m, m^3).
    Main results:
        "bo"          : Bond number
        "r0"          : apex radius of curvature (m)
        "s_total"     : total arc length (m)
        "r", "z", "s" : profile coordinates and arc length (m)

Both return a dictionary.

Choice of algorithm
-------------------
Dimensionless problem: for a given Bond number, this can be
solved as an initial value problem, since the values of r_bar,
z_bar, phi and V_bar are known at the apex. Runge-Kutta
integration has been used for the forward solution of the
Young-Laplace equation for pendant drops (Kratz and Kierfeld,
2020). Here, SciPy's solve_ivp is used with its RK45 method,
which is based on the Dormand-Prince 5(4) embedded Runge-Kutta
pair (Dormand and Prince, 1980). It compares two estimates of
different order to estimate the local error and adjusts the step
size to meet the requested tolerances. Event detection locates
the needle crossing, so the total arc length does not need to be
known in advance. For Bo = 0, the exact spherical solution is
returned directly.

Physical problem: the Bond number is also unknown. A scan
brackets a sign change in the volume error and Brent's method
refines it, calling the dimensionless solver for each trial
Bond number.

Accuracy checks: solve_bvp is not
the main method because it needs an initial guess for the whole
profile. The suitability of the main approach for the cases
tested is assessed in Task 4 using the exact spherical solution
at near-zero Bond number, a tolerance study and a comparison with
solve_bvp, a different numerical method, at a nonzero Bond number.

Shooting and black box methods
------------------------------------------

Dimensionless solver (solve_dimensionless_drop): an initial value
problem, not a shooting method.
- All apex values are known, so there is no unknown initial
  condition to adjust and no iteration on a shooting parameter.
- The one unknown, the arc length S_bar at the needle, is located
  by an event in solve_ivp that detects r_bar = r_needle_bar.
  This is event detection within a single forward integration.
- Black box routine: solve_ivp (RK45 integration and events).

Physical solver (solve_physical_drop): a shooting-type method.
- Bo is the shooting parameter. Each trial Bo gives a profile
  (from the dimensionless solver) and hence a volume.
- brentq adjusts Bo until the volume error is zero. A logarithmic
  scan first finds a bracket containing a sign change.
- Black box routines: solve_ivp (inside the dimensionless solver)
  and brentq. 

See each function's docstring for details and limitations.

References
----------
Berry, J.D., Neeson, M.J., Dagastine, R.R., Chan, D.Y.C. and
    Tabor, R.F. (2015) 'Measurement of surface and interfacial
    tension using pendant drop tensiometry', Journal of Colloid
    and Interface Science, 454, pp. 226-237.

Dormand, J.R. and Prince, P.J. (1980) 'A family of embedded
    Runge-Kutta formulae', Journal of Computational and Applied
    Mathematics, 6(1), pp. 19-26.
    https://doi.org/10.1016/0771-050X(80)90013-3

Kierzenka, J. and Shampine, L.F. (2001) 'A BVP solver based on
    residual control and the MATLAB PSE', ACM Transactions on
    Mathematical Software, 27(3), pp. 299-316.
    https://doi.org/10.1145/502800.502801

Kratz, F.S. and Kierfeld, J. (2020) 'Pendant drop tensiometry:
    a machine learning approach', J. Chem. Phys. 153, 094102 (2020).
    https://arxiv.org/abs/2006.10111
""" 
from functools import lru_cache
from numbers import Real
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

def _check_positive(inputs: dict) -> None:
    """
    Simple function that Raises ValueError if any value in a {name: value} dictionary is not
    a finite, strictly positive number (this also rejects NaN, infinity
    and non-numeric types). The name is used in the error message.
    """
    for name, value in inputs.items():
        if not (isinstance(value, Real) and np.isfinite(value) and value > 0):
            raise ValueError(
                f"{name} must be a finite positive number, got {value!r}."
            )    
def _ode_rhs(s_bar: float, y: np.ndarray, bo: float) -> list[float]:
    """
    Right-hand side of the dimensionless Young-Laplace ODE system
    augmented with dimensionless volume V_bar.

    State:
        y = [r_bar, z_bar, phi, v_bar]

    Parameters
    ----------
    s_bar : float
        Dimensionless arc length along the drop profile.
    y : np.ndarray
        State vector [r_bar, z_bar, phi, v_bar].
    bo : float
        Dimensionless Bond number.

    Returns
    -------
    list[float]
        Derivatives [dr_bar/ds_bar, dz_bar/ds_bar,
        dphi/ds_bar, dv_bar/ds_bar].
    """
    # Unpack the state variables.
    r_bar, z_bar, phi, _ = y

    # Safe evaluation of sin(phi) / r_bar near the apex.
    # Since r_bar ~ phi near the apex, the limiting value is 1.
    if abs(r_bar) < 1e-8:
        sin_over_r = 1.0 - (phi ** 2) / 6.0
    else:
        sin_over_r = np.sin(phi) / r_bar

    # Radial and vertical changes along dimensionless arc length.
    dr_ds = np.cos(phi)
    dz_ds = np.sin(phi)

    # surface tension curvature balanced against the pressure variation due to gravity.
    dphi_ds = 2.0 - bo * z_bar - sin_over_r

    # Calculate how much volume is added to the drop as the profile moves
    # along the arc length.
    dv_ds = np.pi * (r_bar ** 2) * np.sin(phi)

    return [dr_ds, dz_ds, dphi_ds, dv_ds]
def solve_dimensionless_drop(
    bo: float,
    r_needle_bar: float,
    s_max_bar: float = 15.0,
    eps_s: float = 1e-6,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    n_eval: int = 500,
) -> dict:
    """
    Calculate the shape of a dimensionless pendant drop by solving
    the Young-Laplace equations.

    Algorithm
    ---------
    The Young-Laplace equations are integrated forwards from the
    drop apex using solve_ivp (RK45). The integration stops when
    the profile reaches the needle radius on its decreasing-radius
    side. The dimensionless volume is calculated simultaneously
    by integrating it as an additional ODE.

    The term sin(phi)/r_bar is undefined at the apex, although
    its limiting value is 1. Integration therefore starts at
    s_bar = eps_s using leading-order series approximations.

    Integration stops if the profile reaches the needle radius
    while decreasing in radius, develops a large overhang
    (phi = 1.15*pi), or passes back through phi = pi/2 after
    reaching its widest point. The latter two conditions prevent
    the solver from continuing into profiles that are not accepted
    as single pendant drops. They are numerical stopping criteria,
    not a stability analysis.

    For Bo = 0, the exact spherical solution is returned directly.

    Parameters
    ----------
    bo : float
        Dimensionless Bond number, describing the relative effects
        of gravity and surface tension.

    r_needle_bar : float
        Dimensionless radius of the needle from which the drop hangs.

    s_max_bar : float
        Maximum dimensionless arc length allowed during integration.

    eps_s : float
        Small positive starting arc length used to avoid starting
        the numerical integration exactly at the singular apex.

    rtol : float
        Relative tolerance used by the numerical solver.

    atol : float
        Absolute tolerance used by the numerical solver.

    n_eval : int
        Number of equally spaced points used to represent the
        calculated drop profile.

    Returns
    -------
    dict
        Dictionary containing the Bond number, needle radius,
        total arc length, dimensionless volume, drop profile
        coordinates, tangent angle, success status and message.
    """

    # Check that the input values are physically and numerically valid.
    # NaN passes tests such as "bo < 0" (and bo = NaN can make the
    # integrator hang), so finiteness is checked explicitly.
    if not (isinstance(bo, Real) and np.isfinite(bo) and bo >= 0):
        raise ValueError(
            f"Bond number Bo must be finite and non-negative, got {bo!r}."
        )
    _check_positive({
        "r_needle_bar": r_needle_bar,
        "s_max_bar": s_max_bar,
        "eps_s": eps_s,
        "rtol": rtol,
        "atol": atol,
    })
    if eps_s >= s_max_bar:
        raise ValueError("eps_s must be smaller than s_max_bar.")
    if not isinstance(n_eval, (int, np.integer)) or n_eval < 2:
        raise ValueError(
            f"n_eval must be an integer of at least 2, got {n_eval!r}."
        )

# Special case: Bo = 0 gives an exact sphere of radius 1.
    if bo == 0.0:

        # A sphere of radius 1 cannot reach a needle radius of 1
        # or greater while satisfying the required crossing condition.
        if r_needle_bar >= 1.0:
            return {
                "bo": bo,
                "r_needle_bar": r_needle_bar,
                "s_total_bar": np.nan,
                "v_bar": np.nan,
                "s_bar": np.array([]),
                "r_bar": np.array([]),
                "z_bar": np.array([]),
                "phi": np.array([]),
                "success": False,
                "message": (
                    "For Bo=0, r_needle_bar must be < 1 "
                    "for phi > pi/2."
                ),
            }

        # Calculate the arc length at which the spherical profile
        # reaches the needle radius on the upper side of the sphere.
        phi_needle = np.pi - np.arcsin(r_needle_bar)
        s_total_bar = phi_needle

        # Generate equally spaced points along the spherical profile.
        s_grid = np.linspace(0.0, s_total_bar, n_eval)

        # Calculate the radius and height at each point on the sphere.
        r_grid = np.sin(s_grid)
        z_grid = 1.0 - np.cos(s_grid)

        # Calculate the height where the sphere meets the needle.
        z_n = 1.0 - np.cos(s_total_bar)

        # Volume of a spherical cap.
        v_bar = (
            np.pi / 3.0
        ) * (z_n ** 2) * (3.0 - z_n)

        # return all results for special needle
        return {
            "bo": bo,
            "r_needle_bar": r_needle_bar,
            "s_total_bar": float(s_total_bar),
            "v_bar": float(v_bar),
            "s_bar": s_grid,
            "r_bar": r_grid,
            "z_bar": z_grid,
            "phi": s_grid.copy(),
            "success": True,
            "message": "",
        }
    # Set the starting conditions just below the apex.
    #
    # The equations contain a term that becomes singular at the
    # exact apex, so the numerical integration starts at a very
    # small positive arc length instead.
    y0 = [eps_s, 0.5 * (eps_s ** 2), eps_s, 0.25 * np.pi * (eps_s ** 4),]

    # Define an event to detect when the drop reaches the needle.

    def needle_event(s_bar: float, y: np.ndarray) -> float:
        """Zero where r_bar equals the needle radius."""
        return y[0] - r_needle_bar

    # The required crossing has phi > pi/2, where dr/ds = cos(phi) < 0,
    # so only detect crossings where the radius is decreasing. This ignores
    # the earlier crossing below the widest point of the drop.
    needle_event.direction = -1.0

    # Stop at this crossing, as nothing beyond the needle is needed.
    needle_event.terminal = True

    # Define an event to stop the calculation if the profile
    # develops a large overhanging section or neck.

    def neck_stop_event(s_bar: float, y: np.ndarray) -> float:
        """Zero where phi equals 1.15*pi."""
        return y[2] - 1.15 * np.pi

    # Stop the integration when this angle is reached.
    neck_stop_event.terminal = True

    # Only detect the event when the angle is increasing.
    neck_stop_event.direction = 1.0

    # Stop if phi falls back through pi/2. The profile has then passed
    # through a neck, so any later needle crossing belongs to a second
    # bulge and is not a single pendant drop.
    def second_bulge_event(s_bar: float, y: np.ndarray) -> float:
        """Zero where phi equals pi/2."""
        return y[2] - 0.5 * np.pi

    second_bulge_event.terminal = True
    second_bulge_event.direction = -1.0

    # Numerically solve the Young-Laplace equations along the
    # drop profile, starting near the apex.
    sol = solve_ivp(
        fun=lambda s, y: _ode_rhs(s, y, bo),
        t_span=(eps_s, s_max_bar),
        y0=y0,
        events=[needle_event, neck_stop_event, second_bulge_event],
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )

    # Find the needle crossings that occur above the widest
    # point of the drop.
    # The required physical condition is phi > pi/2.

    valid_s_candidates = [
        float(s_hit)
        for s_hit, y_hit in zip(
            sol.t_events[0],
            sol.y_events[0]
        )
        if y_hit[2] > 0.5 * np.pi
    ]

    # If no suitable crossing was found, return the calculated
    # profile and report that the solution was unsuccessful.
    if not valid_s_candidates:
        return {
            "bo": bo,
            "r_needle_bar": r_needle_bar,
            "s_total_bar": np.nan,
            "v_bar": np.nan,
            "s_bar": sol.t,
            "r_bar": sol.y[0],
            "z_bar": sol.y[1],
            "phi": sol.y[2],
            "success": False,
            "message": (
                "No crossing found with phi(S_bar) > pi/2 "
                "within s_max_bar."
            ),
        }

    # Use the first crossing that satisfies the physical condition.
    s_total_bar = valid_s_candidates[0]

    # Retrieve the full solution at the point where the drop
    # reaches the needle, including its accumulated volume.
    y_at_needle = sol.sol(s_total_bar)

    # Extract the dimensionless volume at the needle.
    v_bar = float(y_at_needle[3])

    # Evaluate the calculated profile at equally spaced points
    # between the apex and the needle.
    s_grid = np.linspace(
        0.0,
        s_total_bar,
        n_eval
    )

    # Set the apex values exactly to zero.
    # Evaluate the numerical solution for all other points.
    y_grid = np.vstack([
        [0.0, 0.0, 0.0, 0.0],
        sol.sol(
            np.clip(
                s_grid[1:],
                eps_s,
                sol.t[-1]
            )
        ).T,
    ])

    # Return the calculated drop profile and its associated properties.
    return {
        "bo": bo,
        "r_needle_bar": r_needle_bar,
        "s_total_bar": s_total_bar,
        "v_bar": v_bar,
        "s_bar": s_grid,
        "r_bar": y_grid[:, 0],
        "z_bar": y_grid[:, 1],
        "phi": y_grid[:, 2],
        "success": True,
        "message": "",
    }
def solve_physical_drop(
    gamma: float,
    delta_rho: float,
    g: float,
    r_needle: float,
    volume: float,
    bo_bounds: tuple[float, float] = (1e-5, 2.0),
    xtol: float = 1e-8,
    rtol: float = 1e-9,
    atol: float = 1e-11,
) -> dict:

    """
    Calculate the physical pendant drop profile for specified fluid
    properties, needle radius and drop volume.
    
    Algorithm
    ---------
    The capillary length is calculated from the fluid properties:
    
        ell_c = sqrt(gamma / (delta_rho * g))
    
    For each trial Bond number, the corresponding apex radius of
    curvature and dimensionless needle radius are calculated:
    
        R0 = ell_c * sqrt(Bo)
        r_needle_bar = r_needle / R0
    
    The dimensionless drop profile and volume are then obtained using
    solve_dimensionless_drop(). The dimensionless volume is converted
    into physical units to calculate the relative volume residual:
    
        f(Bo) = R0**3 * V_bar / volume - 1
    
    A logarithmically spaced search is used to find an interval over
    which the residual changes sign. The search starts with 40 points
    and is repeated with 300 points if no suitable interval is found.
    Brent's method then refines the Bond number within the bracket.
    
    Once the root has been found, the dimensionless profile is
    calculated again and converted into physical units.
    
    Limitations
    -----------
    - The search may miss a root if it is not captured by the grid.
    - If multiple roots exist, only the first bracketed root
      (searching in increasing Bond number) is returned.
    - Finding a root does not establish that the solution is unique
      or that the corresponding drop is physically stable.
    - Each residual evaluation requires a separate ODE solve.
    
    Parameters
    ----------
    gamma : float
        Surface tension in N/m.
    delta_rho : float
        Density difference between the liquid and surrounding fluid
        in kg/m^3.
    g : float
        Gravitational acceleration in m/s^2.
    r_needle : float
        Physical needle radius in metres.
    volume : float
        Required physical drop volume in m^3.
    bo_bounds : tuple of float, optional
        Lower and upper Bond numbers defining the search interval.
        Defaults to (1e-5, 2.0).
    xtol : float, optional
        Absolute tolerance used by Brent's method when finding the
        Bond number. Defaults to 1e-8.
    rtol : float, optional
        Relative tolerance passed to the dimensionless ODE solver.
        Defaults to 1e-9.
    atol : float, optional
        Absolute tolerance passed to the dimensionless ODE solver.
        Defaults to 1e-11.
    
    Returns
    -------
    dict
        Dictionary containing the calculated Bond number, apex radius
        of curvature, capillary length, physical and dimensionless
        drop profiles, total arc length, specified volume and success
        status.
    
        If no root can be bracketed, success is False, the message
        explains the reason, and the profile arrays are empty.
    
    Raises
    ------
    ValueError
        If a physical input or numerical tolerance is not finite and
        positive, or if the Bond number search bounds are invalid.
    RuntimeError
        If the final dimensionless drop profile cannot be calculated.
    """ 
    # Check that all physical inputs and numerical tolerances are finite
    # and positive. Checking finiteness also prevents NaN values passing
    # the positive-value test.
    _check_positive({
        "gamma": gamma,
        "delta_rho": delta_rho,
        "g": g,
        "r_needle": r_needle,
        "volume": volume,
        "xtol": xtol,
        "rtol": rtol,
        "atol": atol,
    })
    # The search bounds must be a pair of increasing positive numbers.
    try:
        bo_min, bo_max = bo_bounds
    except (TypeError, ValueError):
        raise ValueError(
            f"bo_bounds must contain exactly two values, got {bo_bounds!r}."
        ) from None
    _check_positive({"bo_bounds lower": bo_min, "bo_bounds upper": bo_max})
    if bo_min >= bo_max:
        raise ValueError(
            f"bo_bounds must satisfy lower < upper, got {bo_bounds}."
        )
    # Calculate the capillary length, which represents the characteristic
    # length scale at which gravity and surface tension are balanced.
    ell_c = np.sqrt(gamma / (delta_rho * g))
    # Cache residuals so repeated scan or brentq calls are not re-solved.
    @lru_cache(maxsize=None)
    def volume_residual(bo: float) -> float:
        """
        Calculate the relative difference between the predicted drop
        volume and the required physical volume for a given Bond number.

        Returns NaN if no valid dimensionless drop profile can be found.
        """
        # Convert the Bond number into the corresponding apex radius
        # of curvature using the capillary length.
        r0 = ell_c * np.sqrt(bo)
        # Convert the physical needle radius into its dimensionless value
        # and calculate the corresponding dimensionless drop profile.
        dim_sol = solve_dimensionless_drop(
            bo=bo,
            r_needle_bar=r_needle / r0,
            rtol=rtol,
            atol=atol,
        )
        # If the dimensionless solver cannot produce a valid drop,
        # this Bond number cannot be used to calculate the volume.
        if not dim_sol["success"]:
            return np.nan
        # Convert the dimensionless volume into physical volume using
        # the apex radius of curvature, then calculate the relative
        # error compared with the required volume.
        return r0**3 * dim_sol["v_bar"] / volume - 1.0
    # Search for a Bond number where the volume error changes sign.
    # A sign change indicates that the required volume lies between
    # the two neighbouring Bond number values.
    bracket = None
    # Start with a relatively coarse search. If this does not find
    # a suitable interval, repeat using a finer grid.
    for n_scan in (40, 300):
        bo_grid = np.geomspace(bo_min, bo_max, n_scan)
        prev_bo = None
        prev_f = None
        for bo_val in bo_grid:
            bo_val = float(bo_val)
            f_val = volume_residual(bo_val)
            # If the solver cannot produce a valid drop at this Bond
            # number, reset the previous value so a root is not searched
            # across a region where no valid drop exists.
            if not np.isfinite(f_val):
                prev_bo = None
                prev_f = None
                continue
            # Check whether the current Bond number gives an exact root.
            if f_val == 0.0:
                bracket = (bo_val, bo_val)
                break
            # Check whether the volume error has changed sign between
            # the current and previous valid Bond number values.
            if prev_f is not None and prev_f * f_val < 0:
                bracket = (prev_bo, bo_val)
                break
            prev_bo = bo_val
            prev_f = f_val
        # Stop searching if a suitable interval has been found.
        if bracket is not None:
            break
    # If no sign change was found, there is no suitable interval
    # in which Brent's method can search for the required Bond number.
    if bracket is None:
        empty = np.array([])
        return {
            "bo": np.nan,
            "r0": np.nan,
            "ell_c": ell_c,
            "s_total": np.nan,
            "volume": volume,
            "r_needle_bar": np.nan,
            "s_bar": empty,
            "r_bar": empty,
            "z_bar": empty,
            "r": empty,
            "z": empty,
            "s": empty,
            "phi": empty,
            "success": False,
            "message": (
                "Could not bracket a Bond number root. The volume may "
                "be too large or too small for this needle, or the root may lie "
                "outside bo_bounds or be missed by the search grid."
            ),
        }
    # If both ends of the interval are identical, the exact root
    # has already been found. Otherwise, use Brent's method to refine
    # the Bond number until the required tolerance is reached.
    if bracket[0] == bracket[1]:
        bo_root = bracket[0]
    else:
        bo_root = float(
            brentq(volume_residual, bracket[0], bracket[1], xtol=xtol)
        )
    # Calculate the apex radius of curvature using the converged
    # Bond number, then convert the needle radius into dimensionless form.
    r0 = ell_c * np.sqrt(bo_root)
    r_needle_bar = r_needle / r0
    # Calculate the final dimensionless drop profile using the
    # Bond number found by the root-finding process.
    dim_sol = solve_dimensionless_drop(
        bo=bo_root,
        r_needle_bar=r_needle_bar,
        rtol=rtol,
        atol=atol,
    )
    # Check that the final profile was calculated successfully.
    if not dim_sol["success"]:
        raise RuntimeError(
            f"No valid profile at Bo={bo_root}: {dim_sol['message']}"
        )
    # Convert the dimensionless arc length and profile coordinates
    # back into physical units by multiplying by the apex radius.
    return {
        "bo": bo_root,
        "r0": r0,
        "ell_c": ell_c,
        "s_total": r0 * dim_sol["s_total_bar"],
        "volume": volume,
        "r_needle_bar": r_needle_bar,
        "s_bar": dim_sol["s_bar"],
        "r_bar": dim_sol["r_bar"],
        "z_bar": dim_sol["z_bar"],
        "r": r0 * dim_sol["r_bar"],
        "z": r0 * dim_sol["z_bar"],
        "s": r0 * dim_sol["s_bar"],
        "phi": dim_sol["phi"],
        "success": True,
        "message": "",
    }
def _print_heading(title):
    """Print a section heading so each task is easy to find in the output."""
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
def run_task_2():
    """
    Task 2: run examples and tests of the two main solvers.

    Call run_task_2() with no arguments. It prints two examples and
    six tests, and returns nothing.

    Solvers (both return a dictionary; check "success" first):
        solve_dimensionless_drop(bo, r_needle_bar)
            For a known Bo and dimensionless needle radius.
        solve_physical_drop(gamma, delta_rho, g, r_needle, volume)
            For known physical quantities, in SI units.

    Algorithms
    ----------
    Dimensionless: the apex values are known, so solve_ivp integrates
    forwards. An event locates the needle, so S_bar is not guessed.
    Physical: a scan brackets the volume error's sign change, then
    brentq finds Bo without needing derivatives.

    Checks
    ------
    Examples: show typical use (not an accuracy check).
    Test 1: exact sphere.
    Test 2: approach to the sphere as Bo -> 0.
    Test 3: force balance at nonzero Bo.
    Test 4: recovery of a known Bo (consistency check).
    Test 5: reporting of unsuccessful cases.
    Test 6: rejection of invalid inputs.

    The tests cover only the cases listed. See Task 4 for accuracy.

    Raises
    ------
    AssertionError
        If a check fails. Do not run with python -O, which disables
        assert statements.
    """
    def _spherical_cap(r_needle_bar):
        """
        Return the exact values for a drop without gravity (Bo = 0).

        The drop is part of a sphere of radius 1. It meets the needle
        above its widest point at S = pi - arcsin(r_needle_bar), its
        height is H = 1 - cos(S) and its volume is that of a spherical
        cap, V = pi H**2 (3 - H) / 3.

        Parameters
        ----------
        r_needle_bar : float
            Dimensionless needle radius, between 0 and 1.

        Returns
        -------
        numpy.ndarray
            The values [S_bar, height, V_bar].
        """
        # Upper crossing of the sphere r = sin(s), so S is above pi/2.
        S = np.pi - np.arcsin(r_needle_bar)
        # Height from z = 1 - cos(s), then the spherical cap volume.
        H = 1.0 - np.cos(S)
        return np.array([S, H, np.pi / 3.0 * H**2 * (3.0 - H)])
    def _solve_checked(solver, *args, **kwargs):
        """
        Call a solver and check that it found a solution.

        Parameters
        ----------
        solver : callable
            solve_dimensionless_drop or solve_physical_drop.
        *args, **kwargs
            Arguments passed on to the solver.

        Returns
        -------
        dict
            The successful solution.

        Raises
        ------
        AssertionError
            If success is False; the solver's message is included.
        """
        # Stop here if no solution was found, so that a test never
        # uses invalid results.
        sol = solver(*args, **kwargs)
        assert sol["success"], sol["message"]
        return sol
    def test_sphere():
        """
        Test 1: compare the numerical solution with the exact sphere.

        Why: this is a case with a known exact answer. Bo = 1e-14 is
        used because Bo = 0 returns the exact formula directly, which
        would not test the integrator. The effect of this tiny Bo is
        negligible compared with the pass limit.

        Method: for four needle radii, compare S_bar, height, V_bar
        and the r and z profiles with the sphere.

        Pass: every absolute error is below 1e-8, using rtol=1e-10
        and atol=1e-12.
        """
        print("\nTest 1: numerical integrator against the exact sphere")
        # Test several needle radii. Tight tolerances are used.
        for rn in [0.2, 0.4, 0.6, 0.8]:
            sol = _solve_checked(solve_dimensionless_drop, 1e-14, rn,
                                 rtol=1e-10, atol=1e-12)
            # Compare the three end values with the exact ones and keep
            # the largest absolute error.
            values = [sol["s_total_bar"], sol["z_bar"][-1], sol["v_bar"]]
            error = np.max(np.abs(values - _spherical_cap(rn)))
            # Also compare every output point: on the sphere,
            # r = sin(s) and z = 1 - cos(s).
            profile_error = max(
                np.max(np.abs(sol["r_bar"] - np.sin(sol["s_bar"]))),
                np.max(np.abs(sol["z_bar"] - 1.0 + np.cos(sol["s_bar"]))),
            )
            print(f"  r_n={rn}: max error in S, height, V = {error:.1e}, "
                  f"profile = {profile_error:.1e}")
            # Both the end values and the profile must pass.
            assert max(error, profile_error) < 1e-8
    def test_small_bond_number():
        """
        Test 2: check the approach to the sphere as Bo -> 0.

        Why: for small Bo, gravity is a small correction to the
        sphere, so the change in volume should be roughly
        proportional to Bo.

        Method: reduce Bo by a factor of 10 three times and compare
        each volume with the exact Bo = 0 value.

        Pass: each difference is about 10 times smaller than the one
        before (within 5 per cent). This checks a trend; it is not
        an exact solution for nonzero Bo.
        """
        print("\nTest 2: approach to the sphere as Bo -> 0 (r_n = 0.5)")
        # The reference is the Bo = 0 volume (item 2 of the array).
        exact_volume = _spherical_cap(0.5)[2]
        errors = []
        # Each Bo is 10 times smaller than the one before.
        for bo in [1e-2, 1e-3, 1e-4, 1e-5]:
            sol = _solve_checked(solve_dimensionless_drop, bo, 0.5,
                                 rtol=1e-11, atol=1e-13)
            errors.append(abs(sol["v_bar"] - exact_volume))
            print(f"  Bo={bo:.0e}: |V - V_sphere| = {errors[-1]:.3e}")
        # Divide each difference by the next one. A ratio near 10
        # shows that the difference is proportional to Bo.
        ratios = np.array(errors[:-1]) / np.array(errors[1:])
        print("  ratios (expected about 10): "
              + ", ".join(f"{x:.2f}" for x in ratios))
        assert np.allclose(ratios, 10.0, rtol=0.05)
    def test_force_balance():
        """
        Test 3: check a force balance identity at nonzero Bo.

        Why: there is no exact sphere to compare with here. From the
        ODEs,
            d(r sin(phi))/ds = (2 - Bo z) d(r**2 / 2)/ds.
        Integrating by parts from the apex gives, at every point,
            2 pi r sin(phi) = pi r**2 (2 - Bo z) + Bo V.
        The solver does not use this identity.

        Method: (a) at the needle, use the solver's own V_bar;
        (b) along the profile, recalculate V from the 500 output
        points with the trapezoidal rule.

        Pass: residual (a) is below 1e-7 and the largest residual
        (b) is below 1e-4. The limit for (b) is looser because the
        trapezoidal rule adds its own error.
        """
        print("\nTest 3: force balance along the whole profile (r_n = 0.5)")
        for bo in [0.1, 0.2, 0.3]:
            sol = _solve_checked(solve_dimensionless_drop, bo, 0.5,
                                 rtol=1e-10, atol=1e-12)
            # Short names make the identity easier to read.
            r, z, phi = sol["r_bar"], sol["z_bar"], sol["phi"]
            # V is only returned at the needle, so check the end point with
            # the solver's volume
            # (a) Left side minus right side at the last point (needle).
            residual = abs(2 * np.pi * r[-1] * np.sin(phi[-1])
                           - np.pi * r[-1]**2 * (2 - bo * z[-1])
                           - bo * sol["v_bar"])
            # Along the profile, rebuild V with the trapezoidal rule
            # f is dV/ds. Add up the area of each trapezium to get V at
            # every point, starting from V = 0 at the apex.
            f = np.pi * r**2 * np.sin(phi)
            V = np.concatenate(([0.0], np.cumsum(
                0.5 * (f[1:] + f[:-1]) * np.diff(sol["s_bar"]))))
            # (b) Largest mismatch in the identity over all output points.
            along = np.max(np.abs(2 * np.pi * r * np.sin(phi)
                                  - np.pi * r**2 * (2 - bo * z) - bo * V))
            print(f"  Bo={bo}: residual at needle = {residual:.1e}, "
                  f"along profile (trapezoidal V) = {along:.1e}")
            assert residual < 1e-7 and along < 1e-4
    def test_recover_known_bond_number():
        """
        Test 4: check that the physical solver recovers a known Bo.

        Method: choose Bo and r_needle_bar, solve the dimensionless
        problem, then convert to a physical needle radius and volume
        using R0 = ell_c sqrt(Bo). Give these to the physical solver.

        Pass: the recovered Bo is within 1e-7 of the chosen value.

        This tests the root search and unit conversions. Both steps
        use the same dimensionless solver, so it is a consistency
        check and not an independent check of the ODE solution.
        """
        print("\nTest 4: recover a known Bond number (water in air)")
        # Water in air, in SI units. ell_c is the capillary length.
        gamma, delta_rho, g = 0.072, 997.0, 9.81
        ell_c = np.sqrt(gamma / (delta_rho * g))
        # Step 1: make a problem for which the chosen Bo is the answer.
        for bo, rn_bar in [(0.1, 0.5), (0.2, 0.5), (0.3, 0.6)]:
            dim = _solve_checked(solve_dimensionless_drop, bo, rn_bar,
                                 rtol=1e-11, atol=1e-13)
            # Step 2: convert to physical units. The needle radius is
            # r0 * rn_bar and the volume is r0**3 * V_bar.
            r0 = ell_c * np.sqrt(bo)
            phys = _solve_checked(solve_physical_drop, gamma, delta_rho, g,
                                  rn_bar * r0, r0**3 * dim["v_bar"])
            # Step 3: compare the recovered Bo with the chosen one.
            error = abs(phys["bo"] - bo)
            print(f"  chosen Bo={bo}, recovered {phys['bo']:.10f}, "
                  f"error {error:.1e}")
            assert error < 1e-7
    def test_no_solution():
        """
        Test 5: check that unsuccessful cases are reported.

        Method: try a needle wider than the Bo = 0 sphere, a
        dimensionless case with no accepted needle crossing, and a
        very large physical volume.

        Pass: each returns success=False and the message is printed.
        This tests the reporting; it does not prove that no drop
        could exist.
        """
        print("\nTest 5: cases where no drop is found")
        # Each entry is description: (solver, arguments). The physical
        # arguments are gamma, delta_rho, g, r_needle and volume.
        cases = {
            "sphere narrower than needle": (
                solve_dimensionless_drop, (0.0, 1.2)),
            "Bo=0.4, r_n=0.5": (solve_dimensionless_drop, (0.4, 0.5)),
            "1000 microlitre drop on 0.5 mm radius needle": (
                solve_physical_drop, (0.072, 997.0, 9.81, 0.5e-3, 1e-6)),
        }
        # The solver is called directly, because failure is expected.
        for name, (solver, args) in cases.items():
            sol = solver(*args)
            print(f"  {name}: success={sol['success']}\n    {sol['message']}")
            assert not sol["success"]
    def test_invalid_inputs():
        """
        Test 6: check that invalid inputs are rejected.

        Method: try negative, zero, NaN, infinite and wrong-type
        values, a non-integer n_eval and bo_bounds with only one
        value. These are examples, not every possible invalid input.

        Pass: every call raises ValueError, and its message is
        printed.
        """
        print("\nTest 6: invalid inputs")
        # Each pair is (bo, r_needle_bar) with one invalid value.
        dimensionless = [(-0.1, 0.5), (np.nan, 0.5), (np.inf, 0.5),
                         (0.2, 0.0), (0.2, -1.0), (0.2, np.nan),
                         ("0.3", 0.6), (0.3, None)]
        # Each tuple is (gamma, delta_rho, g, r_needle, volume)
        # with one invalid value.
        physical = [(-0.07, 997.0, 9.81, 1e-3, 1e-8),
                    (0.07, 0.0, 9.81, 1e-3, 1e-8),
                    (0.07, 997.0, 9.81, 1e-3, -1e-8),
                    (0.07, 997.0, 9.81, np.nan, 1e-8),
                    (None, 997.0, 9.81, 1e-3, 1e-8)]
        # Pair every set of arguments with the solver it belongs to.
        cases = [(solve_dimensionless_drop, a) for a in dimensionless]
        cases += [(solve_physical_drop, a) for a in physical]
        # A ValueError is a pass. The else branch runs only if no
        # exception was raised, which means the test has failed.
        for solver, args in cases:
            try:
                solver(*args)
            except ValueError as error:
                print(f"  rejected: {error}")
            else:
                raise AssertionError(f"{solver.__name__}{args} was accepted")
        # Invalid optional arguments
        options = [
            (solve_dimensionless_drop, (0.3, 0.6), {"n_eval": 2.5}),
            (solve_physical_drop, (0.07, 997.0, 9.81, 1e-3, 1e-8),
             {"bo_bounds": (1.0,)}),
        ]
        # Apply the same check to the optional arguments.
        for solver, args, kwargs in options:
            try:
                solver(*args, **kwargs)
            except ValueError as error:
                print(f"  rejected: {error}")
            else:
                raise AssertionError(f"{solver.__name__} accepted {kwargs}")
    _print_heading("Task 2: Examples and tests")

    # Example 1: Bo and the dimensionless needle radius are known.
    # The main results are the arc length and volume. The profile is
    # also returned in sol1["r_bar"] and sol1["z_bar"].
    sol1 = _solve_checked(solve_dimensionless_drop, bo=0.2,
                          r_needle_bar=0.5)
    print("\nExample 1: dimensionless solver (Bo=0.2, r_n=0.5)")
    print(f"  S_bar = {sol1['s_total_bar']:.6f}, "
          f"V_bar = {sol1['v_bar']:.6f}")

    # Example 2: the physical quantities are known (SI units), and the
    # solver finds Bo. 0.0005 m is 0.5 mm; 8.0e-9 m^3 is 8 microlitres.
    # The profile in metres is in sol2["r"] and sol2["z"].
    sol2 = _solve_checked(solve_physical_drop, gamma=0.0728,
                          delta_rho=998.0, g=9.81, r_needle=0.0005,
                          volume=8.0e-9)
    print("\nExample 2: physical solver (r_n=0.5 mm, V=8 microlitres)")
    print(f"  Bo = {sol2['bo']:.6f}, "
          f"R0 = {sol2['r0'] * 1e3:.4f} mm, "
          f"S = {sol2['s_total'] * 1e3:.4f} mm")

    # Run the tests in order; a failed check stops the program.
    for test in [test_sphere, test_small_bond_number, test_force_balance,
                 test_recover_known_bond_number, test_no_solution,
                 test_invalid_inputs]:
        test()
    print("\nAll tests passed.")
def run_task_3a():
    """
    Solve and plot the dimensionless pendant drop for coursework task 3(a).

    The calculation uses Bo = 0.3 and a dimensionless needle radius
    of 0.6. It prints the total arc length, needle height and volume,
    then displays the drop profile.

    Returns
    -------
    dict
        Solution returned by solve_dimensionless_drop().
    """

    bo = 0.3
    r_needle_bar = 0.6

    # Calculate the dimensionless drop profile using the specified parameters.
    sol = solve_dimensionless_drop(
        bo=bo,
        r_needle_bar=r_needle_bar
    )

    # Stop if the solver was unable to calculate a valid drop profile.
    if not sol["success"]:
        raise RuntimeError(
            f"Task 3(a) failed: {sol['message']}"
        )

    # Extract the total arc length, final height and dimensionless volume.
    s_bar = sol["s_total_bar"]
    z_needle_bar = sol["z_bar"][-1]
    v_bar = sol["v_bar"]

    # Print the input parameters and calculated results.
    _print_heading("Task 3(a): Dimensionless drop")
    print(f"Bo                 = {bo:.6f}")
    print(f"r_needle_bar       = {r_needle_bar:.6f}")
    print(f"S_bar              = {s_bar:.8f}")
    print(f"z_bar(S_bar)       = {z_needle_bar:.8f}")
    print(f"V_bar              = {v_bar:.8f}")

    # Extract the radial and vertical coordinates of the drop profile.
    r = sol["r_bar"]
    z = sol["z_bar"]

    # Create the plot and mirror the profile about the vertical axis.
    fig, ax = plt.subplots(figsize=(7, 7))

    line, = ax.plot(r, z, linewidth=2.5, label="Drop profile")
    ax.plot(-r, z, linewidth=2.5, color=line.get_color())

    # Draw the needle above the point where the drop attaches.
    needle = Rectangle(
        (-r_needle_bar, z_needle_bar),
        2.0 * r_needle_bar,
        0.5,
        facecolor="grey",
        edgecolor="black",
        linewidth=1.5,
        label="Needle"
    )

    ax.add_patch(needle)

    # Show the requested results on the figure.
    ax.text(
        0.5, 0.4,
        f"$\\bar{{S}}$ = {s_bar:.4f}\n"
        f"$\\bar{{z}}(\\bar{{S}})$ = {z_needle_bar:.4f}\n"
        f"$\\bar{{V}}$ = {v_bar:.4f}",
        transform=ax.transAxes, ha="center", va="center",
        bbox={"facecolor": "white", "edgecolor": "grey"},
        zorder=3,
    )

    # Mark the vertical axis of symmetry.
    ax.axvline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=0.8
    )

    # Add axis labels and a title showing the parameters used.
    ax.set_xlabel(r"Dimensionless radius $\bar{r}$")
    ax.set_ylabel(r"Dimensionless height $\bar{z}$")
    ax.set_title(
        r"Task 3(a): $Bo=0.3$, $\bar{r}_n=0.6$"
    )

    # Keep the horizontal and vertical scales equal to preserve the
    # proportions of the calculated drop profile.
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))

    # Adjust the plot layout and display the figure.
    plt.tight_layout()
    plt.show()

    return sol
def run_task_3b():
    """
    Solve and plot the pendant drops for coursework task 3(b).

    For water in air, calculate the Bond number for Worthington
    numbers from 0.1 to 0.6, in steps of 0.05, using two needle
    radii.

    Produce:
        1. A Bond number versus Worthington number plot for both needles.
        2. A physical drop profile plot for each needle, showing
           Worthington numbers 0.1, 0.3 and 0.6.

    Physical profile coordinates are plotted in millimetres.

    Returns
    -------
    dict
        Results for each needle radius, including the Worthington
        number, volume, Bond number and physical solver solution.

    Raises
    ------
    RuntimeError
        If the physical solver fails for any requested case.
    """

    # Set the physical properties of water in air.
    gamma = 0.072       # N/m
    delta_rho = 997.0   # kg/m^3
    g = 9.81           # m/s^2

    # Set the two needle radii in metres.
    needle_radii = [
        0.825e-3,
        0.255e-3
    ]

    # Generate Worthington numbers from 0.1 to 0.6 in steps of 0.05.
    wo_values = np.round(
        np.arange(0.10, 0.6001, 0.05),
        2
    )

    # Select the Worthington numbers used for the physical profile plots.
    profile_wo_values = [0.1, 0.3, 0.6]

    results = {}

    _print_heading("Task 3(b): Water drops in air")

    # Calculate the Bond number for every Worthington number and needle radius.
    for r_needle in needle_radii:
        results[r_needle] = []

        # Table heading for this needle (1 uL = 1e-9 m^3).
        print(f"\nNeedle radius r_n = {r_needle * 1e3:.3f} mm")
        print(f"{'Wo':>6}{'V (uL)':>12}{'Bo':>14}")

        for wo in wo_values:
            # Calculate the maximum volume that can hang from the needle.
            v_max = (
                2.0 * np.pi * gamma * r_needle
                / (delta_rho * g)
            )

            # Calculate the drop volume corresponding to the current Worthington number.
            volume = wo * v_max

            # Solve for the physical drop and its corresponding Bond number.
            phys = solve_physical_drop(
                gamma=gamma,
                delta_rho=delta_rho,
                g=g,
                r_needle=r_needle,
                volume=volume
            )

            # Stop if the solver cannot find a valid solution for this case.
            if not phys["success"]:
                raise RuntimeError(
                    f"Task 3(b) failed for "
                    f"r_needle={r_needle * 1e3:.3f} mm, "
                    f"Wo={wo:.2f}: {phys['message']}"
                )

            # Store the inputs and calculated solution for later plotting.
            results[r_needle].append({
                "wo": float(wo),
                "volume": volume,
                "bo": phys["bo"],
                "solution": phys
            })

            # Print one table row: Worthington number, volume and Bond number.
            print(f"{wo:>6.2f}{volume * 1e9:>12.4f}{phys['bo']:>14.8f}")

    # Create a plot showing how the Bond number changes with Worthington number.
    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot the results for both needle radii on the same axes.
    for r_needle in needle_radii:
        wo_plot = [
            item["wo"]
            for item in results[r_needle]
        ]

        bo_plot = [
            item["bo"]
            for item in results[r_needle]
        ]

        ax.plot(
            wo_plot,
            bo_plot,
            marker="o",
            linewidth=2,
            label=f"Needle radius = {r_needle * 1e3:.3f} mm"
        )

    # Add axis labels, a title, grid and legend.
    ax.set_xlabel("Worthington number, Wo")
    ax.set_ylabel("Bond number, Bo")
    ax.set_title("Task 3(b): Bond number versus Worthington number")

    ax.grid(True, alpha=0.3)
    ax.legend()

    # Adjust the layout and display the Bond number plot.
    plt.tight_layout()
    plt.show()

    # Create a separate physical profile plot for each needle radius.
    for r_needle in needle_radii:
        fig, ax = plt.subplots(figsize=(7, 7))

        # Plot the drop profiles for the selected Worthington numbers.
        for wo in profile_wo_values:
            # Find the stored solution corresponding to this Worthington number.
            item = next(
                item
                for item in results[r_needle]
                if np.isclose(item["wo"], wo)
            )

            phys = item["solution"]

            # Check that the stored physical solution was successful.
            if not phys["success"]:
                raise RuntimeError(
                    f"Cannot plot unsuccessful profile "
                    f"for Wo={wo:.2f}"
                )

            # Convert to millimetres, measuring height from the needle tip
            # so that every drop hangs from the same needle.
            r_mm = np.asarray(phys["r"]) * 1000.0
            z_mm = (phys["z"] - phys["z"][-1]) * 1000.0

            # Plot the calculated drop profile.
            # Plot the right-hand side of the drop.
            line, = ax.plot(
                r_mm,
                z_mm,
                linewidth=2.2,
                label=f"Wo = {wo:.1f}"
            )

            # Mirror the profile using the same colour.
            ax.plot(
                -r_mm,
                z_mm,
                linewidth=2.2,
                color=line.get_color()
            )

        # Draw the needle once, with its tip at zero height.
        r_needle_mm = r_needle * 1000.0
        ax.add_patch(Rectangle(
            (-r_needle_mm, 0.0),
            2.0 * r_needle_mm,
            1.0,
            facecolor="grey",
            edgecolor="black",
            linewidth=1.0,
            alpha=0.5,
            label="Needle",
        ))

        # Mark the vertical axis of symmetry.
        ax.axvline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=0.8
        )

        # Add axis labels and identify the needle radius in the title.
        ax.set_xlabel("Radial position (mm)")
        ax.set_ylabel("Height relative to needle tip (mm)")

        ax.set_title(
            f"Physical pendant drops: "
            f"needle radius = {r_needle * 1e3:.3f} mm"
        )

        # Keep the horizontal and vertical scales equal to preserve the drop proportions.
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))

        # Adjust the layout and display the physical profile plot.
        plt.tight_layout()
        plt.show()

    return results
def solve_drop_bvp(bo, r_needle_bar, tol=1e-9):
    """
    Independent check: solve the same problem by collocation (solve_bvp).

    Arc length is rescaled with s_bar = S_bar * t, 0 <= t <= 1, so the
    unknown S_bar is a solve_bvp parameter. The initial guess is the
    Bo = 0 sphere, intended for the moderate Bo values tested here.

    Parameters
    ----------
    bo : float
        Dimensionless Bond number.
    r_needle_bar : float
        Dimensionless needle radius. Must be below 1, because the
        initial guess is the Bo = 0 sphere.
    tol : float, optional
        Residual tolerance passed to solve_bvp. Defaults to 1e-9.

    Returns
    -------
    values : numpy.ndarray
        The array [S_bar, z_bar(S_bar), V_bar].
    nodes : int
        Number of points in the final mesh.

    Raises
    ------
    RuntimeError
        If solve_bvp does not converge.

    Notes
    -----
    Inputs are not validated here; this function is only called by
    run_task_4 with known values.
    """
    def rhs(t, y, p):
        """ODEs rescaled to 0 <= t <= 1; p[0] is S_bar."""
        r, _, phi, _ = y
        sin_over_r = np.ones_like(r)          # limiting value at the apex
        away = np.abs(r) > 1e-10
        sin_over_r[away] = np.sin(phi[away]) / r[away]
        return p[0] * np.vstack([
            np.cos(phi),
            np.sin(phi),
            2.0 - bo * y[1] - sin_over_r,
            np.pi * r**2 * np.sin(phi),
        ])

    def bc(ya, yb, p):
        """Residuals of the five boundary conditions."""
        # r, z, phi, V vanish at the apex; r = r_needle_bar at the needle
        return np.array([ya[0], ya[1], ya[2], ya[3], yb[0] - r_needle_bar])

    t = np.linspace(0.0, 1.0, 50)
    S0 = np.pi - np.arcsin(r_needle_bar)
    s = S0 * t
    z = 1.0 - np.cos(s)
    guess = np.vstack([np.sin(s), z, s, np.pi / 3.0 * z**2 * (3.0 - z)])

    sol = solve_bvp(rhs, bc, t, guess, p=[S0], tol=tol, max_nodes=100000)
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed: {sol.message}")
    return np.array([sol.p[0], sol.y[1, -1], sol.y[3, -1]]), sol.x.size
def run_task_4():
    """
    Task 4: quantify accuracy and the effect of numerical parameters.

    A. Error against the exact sphere, varying the ODE tolerances.
    B. Self-convergence for task 3(a), varying the ODE tolerances.
    C. Comparison with an independent method (solve_bvp) for task 3(a).
    D. Effect of the apex starting offset eps_s.
    E. Effect of rtol and xtol on Bo for the task 3(b) end cases.
    F. Whole-profile accuracy and effect of n_eval for task 3(a).

    Discussion
    ----------
    The results below are for the cases tested and measure
    numerical error only, not how well the model matches a real
    drop. Against the exact sphere (A; Bo=1e-14, r_n=0.6), the
    errors in S_bar, height and V_bar at the default rtol=1e-9 and
    atol=1e-11 are at most about 2e-9. For task 3(a), where no
    exact solution is used, these values differ from a tighter run
    by about 1e-9 or less (B), and the 500-point profile differs
    by less than 2e-9 (F). Tightening rtol (with atol=rtol/100)
    generally reduces the error, but not smoothly. The adaptive
    RK45 pair (Dormand and Prince, 1980) controls an estimate of
    the local error in each step, so rtol is not a bound on the
    final error. The collocation solver solve_bvp, which controls
    a residual on an adaptive mesh (Kierzenka and Shampine, 2001),
    agrees with the tight shooting result to within 5e-13 at
    tol=1e-9 (C); its mesh grows from 50 points at tol=1e-3 to
    1540 at tol=1e-9 as the differences fall from about 2e-4.
    Reducing the apex offset eps_s to 1e-3 or below leaves
    differences of about 2e-10 or less (D). For the four task 3(b)
    cases tested, Bo at default settings is within about 2.4e-9
    of a tight-tolerance reference, while loose settings give
    errors of up to about 1.4e-5 (rtol=1e-4) or 2.1e-3
    (xtol=1e-2) (E). Finally, n_eval leaves the solver's S_bar and
    V_bar unchanged because it only sets where the solution is
    sampled (F). It does affect quantities calculated afterwards
    from those points: the error of a trapezoidal-rule volume
    falls from about 5e-4 with 50 points to 3e-7 with 2000, in
    line with second-order convergence.
    """
    def key_values(sol):
        """Return [S_bar, height, V_bar] from a successful solution."""
        if not sol["success"]:
            raise RuntimeError(sol["message"])
        return np.array([sol["s_total_bar"], sol["z_bar"][-1], sol["v_bar"]])

    def row(label, err):
        """Print one row of an error table."""
        print(f"{label:<12}" + "".join(f"{e:12.2e}" for e in err))

    _print_heading("Task 4: Numerical accuracy")
    print("Values in the tables are absolute differences or errors.")

    header = f"{'':<12}{'S_bar':>12}{'z_bar':>12}{'V_bar':>12}"
    rtols = [10.0**-k for k in range(3, 12)]

    # Exact spherical cap. Bo = 1e-14 (not 0) skips the analytic shortcut,
    # so the numerical integrator really is being tested.
    rn = 0.6
    S = np.pi - np.arcsin(rn)
    H = 1.0 - np.cos(S)
    exact = np.array([S, H, np.pi / 3.0 * H**2 * (3.0 - H)])

    ref = key_values(solve_dimensionless_drop(0.3, 0.6, rtol=1e-12,
                                              atol=1e-14))
    studies = [
        ("A: error against exact sphere, r_n=0.6", 1e-14, exact),
        ("B: task 3(a), difference from rtol=1e-12", 0.3, ref),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (title, bo, target) in zip(axes, studies):
        errors = np.array([
            np.abs(key_values(solve_dimensionless_drop(
                bo, 0.6, rtol=t, atol=0.01 * t)) - target)
            for t in rtols
        ])
        print(f"\n{title} (atol = rtol/100)\n{header}")
        for t, err in zip(rtols, errors):
            row(f"rtol={t:.0e}", err)
        for j, name in enumerate([r"$\bar S$", r"$\bar z(\bar S)$",
                                  r"$\bar V$"]):
            ax.loglog(rtols, errors[:, j], "o-", label=name)
        ax.loglog(rtols, rtols, "k--", label="error = rtol")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("rtol")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Absolute error")
    axes[0].invert_xaxis()
    axes[1].invert_xaxis()
    plt.tight_layout()
    plt.show()
    print("\nConclusion (A, B): errors generally fall as rtol is tightened, "
          "though not\nsmoothly. rtol controls the estimated error of each "
          "step, so it does not\nguarantee the final error. At the default "
          "rtol=1e-9, task 3(a) differs\nfrom the reference by about 1e-9 "
          "or less.")

    print("\nC: task 3(a), solve_bvp compared with the solve_ivp reference"
          f"\n{header}")
    for tol in [1e-3, 1e-5, 1e-7, 1e-9]:
        values, nodes = solve_drop_bvp(0.3, 0.6, tol)
        row(f"tol={tol:.0e}", np.abs(values - ref))
        print(f"{'':<12}mesh points: {nodes}")
    print("\nConclusion (C): at tol=1e-9, solve_bvp, a different numerical "
          "method,\nagrees with the reference to within 5e-13.")

    print("\nD: effect of apex offset eps_s (rtol=1e-12), vs eps_s=1e-6"
          f"\n{header}")
    for eps in [1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-5]:
        values = key_values(solve_dimensionless_drop(
            0.3, 0.6, eps_s=eps, rtol=1e-12, atol=1e-14))
        row(f"eps_s={eps:.0e}", np.abs(values - ref))
    print("\nConclusion (D): for eps_s of 1e-3 or less the differences are "
          "about 2e-10\nor less, so the default eps_s=1e-6 is small enough.")

    print("\nE: error in Bo for the task 3(b) end cases")
    for r_needle in [0.825e-3, 0.255e-3]:
        for wo in [0.1, 0.6]:
            volume = wo * 2 * np.pi * 0.072 * r_needle / (997.0 * 9.81)
            args = (0.072, 997.0, 9.81, r_needle, volume)

            def bo_for(**kwargs):
                """Solve the current case with the given settings."""
                # A narrower search range (all four roots lie inside it)
                # avoids many slow, unnecessary solves in this study
                sol = solve_physical_drop(*args, bo_bounds=(0.04, 0.5),
                                          **kwargs)
                if not sol["success"]:
                    raise RuntimeError(sol["message"])
                return sol

            best = bo_for(xtol=1e-12, rtol=1e-12, atol=1e-14)
            print(f"\nr_n={1e3 * r_needle:.3f} mm, Wo={wo}: "
                  f"reference Bo={best['bo']:.10f}")
            print(f"  default settings: "
                  f"{abs(bo_for()['bo'] - best['bo']):.2e}")
            for t in [1e-4, 1e-6, 1e-8, 1e-10]:
                err = abs(bo_for(xtol=1e-12, rtol=t,
                                 atol=0.01 * t)['bo'] - best['bo'])
                print(f"  rtol={t:.0e}: {err:.2e}")
            for xt in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]:
                err = abs(bo_for(xtol=xt, rtol=1e-12,
                                 atol=1e-14)['bo'] - best['bo'])
                print(f"  xtol={xt:.0e}: {err:.2e}")

            # Independent check of the final answer, including the volume
            values, _ = solve_drop_bvp(best["bo"], best["r_needle_bar"])
            vol_err = abs(best["r0"]**3 * values[2] / volume - 1.0)
            print(f"  solve_bvp relative volume mismatch: {vol_err:.2e}")

    print("\nConclusion (E): with default settings, Bo in these four cases "
          "is within\nabout 2.4e-9 of the reference. xtol is a stopping "
          "tolerance, so the final\nerror can be much smaller than xtol and "
          "need not change with every value.")

    # F: the whole profile, then the number of output points.
    default = solve_dimensionless_drop(0.3, 0.6)
    tight = solve_dimensionless_drop(0.3, 0.6, rtol=1e-12, atol=1e-14)
    key_values(default), key_values(tight)  # stop if either failed
    print("\nF: task 3(a) profile and n_eval. Default vs rtol=1e-12 "
          "(500 points, same fractions of S_bar)")
    for name in ["r_bar", "z_bar", "phi"]:
        difference = np.max(np.abs(default[name] - tight[name]))
        print(f"  max difference in {name:<6}{difference:.2e}")

    print(f"\n{'n_eval':>8}{'S_bar':>14}{'V_bar':>14}"
          f"{'trapezoidal V error':>22}")
    for n in [50, 100, 200, 500, 1000, 2000]:
        sol = solve_dimensionless_drop(0.3, 0.6, n_eval=n)
        key_values(sol)  # stop if the solve failed
        f = np.pi * sol["r_bar"]**2 * np.sin(sol["phi"])
        volume_trap = np.sum(0.5 * (f[1:] + f[:-1])
                             * np.diff(sol["s_bar"]))
        print(f"{n:>8}{sol['s_total_bar']:>14.8f}{sol['v_bar']:>14.8f}"
              f"{abs(volume_trap - sol['v_bar']):>22.2e}")
    print("\nConclusion (F): the profile differences are below 2e-9. n_eval "
          "does not\nchange the solver's S_bar or V_bar, but more points "
          "reduce the error of a\nvolume recalculated from them (about four "
          "times smaller from 50 to 100).")
def main():
    """
    Run all the coursework output in order: Task 2, 3(a), 3(b) and 4.

    Takes no arguments and returns nothing. Results are printed to the
    console and the figures are displayed with matplotlib.
    """
    # Task 2: examples and tests showing the solvers working.
    run_task_2()
    # Task 3(a): dimensionless drop.
    run_task_3a()
    # Task 3(b): physical drops.
    run_task_3b()
    # Task 4: numerical accuracy study.
    run_task_4()
if __name__ == "__main__":
    print("""
    ============================================================
    Coursework 2: Numerical Methods
    Pendant Drop Tensiometry
    ============================================================

    This coursework investigates the numerical modelling of
    pendant drops using the Young-Laplace equation.

    The shape of a pendant drop is governed by the balance
    between surface tension and gravity. By solving the
    governing equations as a system of ordinary differential
    equations, the drop profile and associated physical
    properties can be calculated numerically.

    The coursework develops numerical solvers to:
        1. Calculate dimensionless pendant-drop profiles for
           specified Bond numbers and needle radii.
        2. Determine the Bond number and drop profile for
           specified physical properties and drop volumes.
        3. Assess numerical accuracy through validation,
           convergence studies and comparison with alternative
           numerical methods.

    The model follows the work of Berry et al. (2015).

    ============================================================
    """)

    main()