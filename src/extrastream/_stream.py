import astropy.units as u
import gala.dynamics as gd
import gala.potential as gp
import numpy as np
from astropy.cosmology import default_cosmology
from gala.units import galactic
from scipy.integrate import cumulative_simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.special import erf

# Everything internal is in gala's "galactic" units: kpc, Myr, Msun (so kpc/Myr).
KMS = (1 * u.km / u.s).to_value(u.kpc / u.Myr)

# Ranges of the randomly drawn defaults
PROG_MASS_RANGE = (0.001, 0.01)  # in units of the host mass
MAX_APOCENTER = 0.5  # in units of r200; the smallest pericenter is the scale radius
MAX_INCLINATION = 45.0  # angle between the orbit normal and the z-axis [deg]
START_LOOKBACK_RANGE = (2000.0, 10000.0)  # [Myr]
RELEASE_DURATION = 2000.0  # [Myr]

MIN_RELEASE_RADIUS = 0.1  # in tidal radii; tracers drawn closer in are redrawn

SPRAY_METHODS = {
    "chen25": gd.ChenStreamDF,
    "fardal15": lambda **kw: gd.FardalStreamDF(gala_modified=False, **kw),
    "streakline": gd.StreaklineStreamDF,
}

PLUMMER_HALF_MASS = 1.3048  # 3D half-mass radius / scale radius


def create_stream(
    prog_mass=None,
    prog_w0=None,
    host_potential="nfw",
    host_mass=1e12,
    host_size=None,
    start_time=None,
    end_time=None,
    tracer_rate=1.0,
    method="chen25",
    dynamical_friction=False,
    prog_size=None,
    seed=None,
    return_params=False,
):
    """Generate a mock stellar stream around an external galaxy.

    Tracers are released from the progenitor between ``start_time`` and
    ``end_time`` in the combined gravity of the host and the progenitor. Over that
    interval the progenitor mass falls linearly from ``prog_mass`` to zero; the
    instantaneous mass sets the release conditions, the progenitor's pull on the
    tracers and the dynamical friction. From ``end_time`` the tracers move in the
    host alone until the present day, t = 0, when the stream is returned.

    All coordinates are centered on the host, which is held fixed at the origin.
    Plain numbers are read in the units listed below; astropy quantities are
    converted. Every parameter has a default, and some defaults are random draws,
    which ``seed`` makes reproducible.

    Parameters
    ----------
    prog_mass : float or Quantity, optional
        Progenitor mass at ``start_time`` [Msun]. By default drawn from the mass
        function dN/dM ~ M^-2 between 0.001 and 0.01 times ``host_mass``.
    prog_w0 : array_like, shape (6,), or gala PhaseSpacePosition, optional
        Present-day (t = 0) position and velocity of the progenitor, or of the orbit
        it would be on if it is already disrupted: x, y, z [kpc], vx, vy, vz [km/s].
        The orbit is traced back from here.
        By default a random orbit: two radii are drawn log-uniformly between
        ``host_size`` and half of the host's r200 (25 to 105 kpc for the default
        host), the smaller being the pericenter and the larger the apocenter. The
        orbit normal (the angular momentum vector) is uniform on the sphere within
        45 degrees of the z-axis, and the orbital phase is uniform in time. The radii
        describe the present orbit; with friction, it was wider before ``end_time``.
    host_potential : str
        Host profile. Only "nfw" is available.
    host_mass : float or Quantity
        Host M200 [Msun]: the mass inside the radius where the mean density is 200
        times today's critical density in astropy's default cosmology.
    host_size : float or Quantity, optional
        Host NFW scale radius [kpc]. By default set by ``host_mass`` through the
        mean z = 0 concentration-mass relation of Dutton & Maccio (2014), without
        scatter: 25 kpc for 1e12 Msun.
    start_time, end_time : float or Quantity, optional
        Start and end of the tracer release [Myr], relative to the present day and so
        negative in the past. By default ``start_time`` is uniform between 10 and
        2 Gyr ago and ``end_time`` is 2 Gyr after it. If only one is given, the other
        is set 2 Gyr from it.
    tracer_rate : float or Quantity
        Number of tracers released per Myr, leading and trailing tails combined.
        Tracers are released in leading + trailing pairs, evenly spaced in time.
    method : str
        Particle spray method: "chen25" (Chen et al. 2025, default), "fardal15"
        (Fardal et al. 2015) or "streakline" (Kuepper et al. 2012).
    dynamical_friction : bool
        Apply Chandrasekhar dynamical friction from the host to the progenitor.
    prog_size : float or Quantity, optional
        Plummer scale radius of the progenitor [kpc]. By default the tidal radius of
        ``prog_mass`` at the pericenter of the orbit through ``prog_w0``.
    seed : int or numpy.random.Generator, optional
        Seed for the random defaults and the release conditions.
    return_params : bool
        Also return the parameters that were used, including the random defaults.

    Returns
    -------
    ndarray, shape (n_tracers, 6)
        One row per tracer at the present day: x, y, z [kpc], vx, vy, vz [km/s].
        Rows are ordered by release time, alternating trailing and leading.
    params : dict
        Only if ``return_params``: the value of every parameter above except ``seed``,
        under the same names and in the same units. It also describes the orbit through
        ``prog_w0``: pericenter ``r_peri`` and apocenter ``r_apo`` [kpc], and
        ``inclination``, the angle between the orbit normal and the z-axis [deg].
    """
    rng = np.random.default_rng(seed)
    host_mass = _positive("host_mass", host_mass, u.Msun)
    if host_size is None:
        host_size = _scale_radius(host_mass)
    host_size = _positive("host_size", host_size, u.kpc)
    host = _lookup("host_potential", host_potential, {"nfw": _nfw})(host_mass, host_size)
    tracer_rate = _positive("tracer_rate", tracer_rate, 1 / u.Myr)
    spray = _lookup("method", method, SPRAY_METHODS)(random_state=rng)

    if prog_mass is None:
        prog_mass = _random_mass(host_mass, rng)
    prog_mass = _positive("prog_mass", prog_mass, u.Msun)
    t_start, t_end = _release_window(start_time, end_time, rng)
    duration = t_end - t_start
    if prog_w0 is None:
        w_today = _random_w0(host, host_size, MAX_APOCENTER * _r200(host_mass), rng)
    else:
        w_today = _parse_w0(prog_w0)
    r_peri, r_apo, L = _apsides(host, w_today)
    if prog_size is None:
        prog_size = _tidal_radius(host, r_peri, L, prog_mass)
    prog_size = _positive("prog_size", prog_size, u.kpc)

    def mass(t):
        return prog_mass * np.clip((t_end - t) / duration, 0, 1)

    # 1. Progenitor orbit, traced back from its present position
    friction = _chandrasekhar(host, host_size, prog_size) if dynamical_friction else None
    orbit, n_steps = _progenitor_orbit(host, w_today, t_start, 0.0, mass, friction)

    # 2. Release conditions
    n_release = max(1, round(tracer_rate * duration / 2))
    t_release = t_start + duration * np.arange(n_release) / n_release
    w0 = _release(spray, host, orbit(t_release), t_release, mass(t_release))

    # 3. Total potential: host + a Plummer sphere that follows the orbit and loses mass.
    # gala returns NaN outside the knots, so the last one sits just past t_end to
    # keep round-off in the integrator's final step inside the range.
    knots = np.linspace(t_start, t_end, max(int(np.ceil(duration)), 20 * n_steps) + 1)
    knots[-1] += 1e-6
    total = gp.CCompositePotential(
        host=host,
        progenitor=gp.TimeInterpolatedPotential(
            gp.PlummerPotential,
            time_knots=knots * u.Myr,
            m=mass(knots) * u.Msun,
            b=prog_size * u.kpc,
            origin=orbit(knots)[:3].T * u.kpc,
            units=galactic,
        ),
    )

    # 4. Integrate every pair from its release to end_time...
    w = np.concatenate([_integrate(total, w0[:, i], t, t_end) for i, t in enumerate(t_release)], 1)
    # ... and then all of them together, in the host alone, to the present day
    if t_end < 0:
        w = _integrate(host, w, t_end, 0.0)

    if not np.isfinite(w).all():
        raise RuntimeError("orbit integration failed for some tracers")
    w[3:] /= KMS
    if not return_params:
        return w.T
    normal = np.cross(w_today[:3], w_today[3:])
    return w.T, {
        "prog_mass": prog_mass,
        "prog_w0": w_today / [1, 1, 1, KMS, KMS, KMS],
        "host_potential": host_potential,
        "host_mass": host_mass,
        "host_size": host_size,
        "start_time": t_start,
        "end_time": t_end,
        "tracer_rate": tracer_rate,
        "method": method,
        "dynamical_friction": dynamical_friction,
        "prog_size": prog_size,
        "r_peri": r_peri,
        "r_apo": r_apo,
        "inclination": np.degrees(np.arctan2(np.hypot(normal[0], normal[1]), normal[2])),
    }


def _positive(name, value, unit):
    value = u.Quantity(value, unit).value
    if not (np.ndim(value) == 0 and np.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def _lookup(name, key, options):
    try:
        return options[key.lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"{name} must be one of {sorted(options)}, not {key!r}") from None


def _nfw(M200, r_s):
    return gp.NFWPotential.from_M200_c(
        M200 * u.Msun, _r200(M200) / r_s, rho_c=_rho_crit(), units=galactic
    )


def _rho_crit():
    return default_cosmology.get().critical_density0


def _r200(M200):
    return np.cbrt(3 * M200 * u.Msun / (4 * np.pi * 200 * _rho_crit())).to_value(u.kpc)


def _scale_radius(M200):
    """NFW scale radius from the c200-M200 relation of Dutton & Maccio (2014).

    The relation is in units of 1e12 Msun / h, with h = 0.671 in their cosmology.
    """
    return _r200(M200) / 10 ** (0.905 - 0.101 * np.log10(M200 * 0.671 / 1e12))


def _random_mass(host_mass, rng):
    """Draw from dN/dM ~ M^-2, which is uniform in 1/M."""
    low, high = PROG_MASS_RANGE
    return host_mass / rng.uniform(1 / high, 1 / low)


def _release_window(start, end, rng):
    if start is not None:
        start = u.Quantity(start, u.Myr).value
    if end is not None:
        end = u.Quantity(end, u.Myr).value
    if start is None:
        start = -rng.uniform(*START_LOOKBACK_RANGE) if end is None else end - RELEASE_DURATION
    if end is None:
        end = start + RELEASE_DURATION
    if not (np.isfinite(start) and np.isfinite(end) and end > start):
        raise ValueError("end_time must be later than start_time")
    if end > 0:
        raise ValueError("end_time must not be after the present day; past times are negative")
    return float(start), float(end)


def _random_w0(host, r_min, r_max, rng):
    """Draw an orbit from its apsides, then a phase and an orientation."""
    if not r_min < r_max:
        raise ValueError(
            f"host_size ({r_min:.3g} kpc) must be below half of r200 ({r_max:.3g} kpc) to "
            "draw a random orbit; pass prog_w0 instead"
        )
    peri, apo = np.sort(np.exp(rng.uniform(np.log(r_min), np.log(r_max), size=2)))
    phi_peri, phi_apo = _phi(host, peri), _phi(host, apo)
    L = np.sqrt(2 * (phi_apo - phi_peri) / (peri**-2 - apo**-2))
    energy = phi_peri + 0.5 * (L / peri) ** 2

    # Radial period, 2 int dr / v_r, with r = mid - half cos(theta)
    mid, half = (apo + peri) / 2, (apo - peri) / 2
    theta = (np.arange(64) + 0.5) * np.pi / 64
    r = mid - half * np.cos(theta)
    v_r = np.sqrt(2 * (energy - _phi(host, r)) - (L / r) ** 2)
    period = 2 * np.pi * np.mean(half * np.sin(theta) / v_r)

    # Start at pericenter and move on by a random fraction of the period
    w = np.array([[peri, 0, 0, 0, L / peri, 0]]).T
    w = _integrate(host, w, 0.0, rng.uniform(0, period))

    # The orbit is now in the x-y plane with its normal along z. Turn it within that
    # plane, tilt it, and turn the tilt direction.
    inclination = np.arccos(rng.uniform(np.cos(np.radians(MAX_INCLINATION)), 1))
    node, argument = rng.uniform(0, 2 * np.pi, size=2)
    rotation = Rotation.from_euler("ZXZ", [node, inclination, argument])
    return rotation.apply(w.reshape(2, 3)).ravel()


def _release(spray, host, w_prog, t, m):
    """Draw a trailing and a leading tracer at each time t. Return shape (6, n, 2).

    The release radius of Chen et al. (2025) is Gaussian, 1.6 +- 0.35 tidal radii, and
    the speed is the escape speed there. About one draw in 1e5 falls near or below zero,
    which gives an extreme or undefined speed, so those are drawn again.
    """
    orbit = gd.Orbit(
        w_prog[:3] * u.kpc,
        w_prog[3:] * u.kpc / u.Myr,
        t=t * u.Myr,
        hamiltonian=gp.Hamiltonian(host),
    )
    tracers = spray.sample(orbit, m * u.Msun)
    w = np.concatenate((tracers.xyz.to_value(u.kpc), tracers.v_xyz.to_value(u.kpc / u.Myr)))
    w = w.reshape(6, len(t), 2)

    L = np.linalg.norm(np.cross(w_prog[:3], w_prog[3:], axis=0), axis=0)
    r_tidal = _tidal_radius(host, np.linalg.norm(w_prog[:3], axis=0), L, m)
    distance = np.linalg.norm(w[:3] - w_prog[:3, :, None], axis=0)
    good = np.isfinite(w).all(axis=0) & (distance > MIN_RELEASE_RADIUS * r_tidal[:, None])
    redo = ~good.all(axis=1)
    if redo.any():
        new = _release(spray, host, w_prog[:, redo], t[redo], m[redo])
        w[:, redo] = np.where(good[redo], w[:, redo], new)
    return w


def _integrate(potential, w, t1, t2):
    """Integrate orbits w, shape (6, n), from t1 to t2."""
    final = potential.integrate_orbit(
        gd.PhaseSpacePosition(w[:3] * u.kpc, w[3:] * u.kpc / u.Myr),
        t=[t1, t2] * u.Myr,
        Integrator="dopri853",
        save_all=False,
    )
    return np.concatenate(
        (final.xyz.to_value(u.kpc), final.v_xyz.to_value(u.kpc / u.Myr))
    ).reshape(6, -1)


def _phi(host, r):
    r = np.atleast_1d(r)
    return host.energy(np.stack((r, 0 * r, 0 * r))).value.squeeze()


def _apsides(host, w):
    """Return the pericenter, apocenter and angular momentum of the orbit through w."""
    r = np.linalg.norm(w[:3])
    L = np.linalg.norm(np.cross(w[:3], w[3:]))
    energy = _phi(host, r) + 0.5 * w[3:] @ w[3:]

    def beyond_circular(s):  # sign of s minus the radius of the circular orbit of this L
        return s**3 * host.gradient([s, 0, 0]).value[0, 0] - L**2

    def forbidden(s):  # -v_r^2 / 2
        return _phi(host, s) + 0.5 * (L / s) ** 2 - energy

    def upper_bracket(func, high):
        while func(high) <= 0:
            high *= 2
        return high

    # v_r vanishes once on either side of the circular radius
    low = 1e-10 * r
    r_circ = brentq(beyond_circular, low, upper_bracket(beyond_circular, r), rtol=1e-14)
    if forbidden(r_circ) >= 0:  # circular orbit
        return r_circ, r_circ, L
    peri = brentq(forbidden, low, r_circ, xtol=1e-14, rtol=1e-14)
    if energy >= 0:
        return peri, np.inf, L
    return peri, brentq(forbidden, r_circ, upper_bracket(forbidden, r_circ), rtol=1e-14), L


def _tidal_radius(host, r, L, m):
    """(G m / (Omega^2 - d2Phi/dr2))^(1/3), as in the particle spray methods."""
    d2phi = host.hessian([r, 0 * r, 0 * r]).value[0, 0].reshape(np.shape(r))
    return np.cbrt(host.G * m / ((L / r**2) ** 2 - d2phi))


def _parse_w0(w0):
    """Return the progenitor position and velocity as (6,) in kpc and kpc/Myr."""
    if isinstance(w0, gd.PhaseSpacePosition):
        w0 = np.concatenate((w0.xyz.to_value(u.kpc), w0.v_xyz.to_value(u.km / u.s)))
        w0 = w0.squeeze()
    w0 = np.array(w0, dtype=float)
    if w0.shape != (6,) or not np.isfinite(w0).all():
        raise ValueError("prog_w0 must hold six finite numbers: x, y, z, vx, vy, vz")
    w0[3:] *= KMS
    x, v = w0[:3], w0[3:]
    if np.linalg.norm(np.cross(x, v)) <= 1e-6 * np.linalg.norm(x) * np.linalg.norm(v):
        raise ValueError(
            "prog_w0 is on a radial orbit through the host center, which has no "
            "tidal radius; give it some tangential velocity"
        )
    return w0


def _progenitor_orbit(host, w_end, t_start, t_end, mass, friction):
    """Integrate back from t_end. Return w(t), shape (6, n), and the step count."""

    def rhs(t, w):
        acc = -host.gradient(w[:3]).value[:, 0]
        if friction is not None:
            acc = acc + friction(w[:3], w[3:], mass(t))
        return np.concatenate((w[3:], acc))

    sol = solve_ivp(
        rhs,
        (t_end, t_start),
        w_end,
        method="DOP853",
        rtol=1e-10,
        atol=1e-10,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(f"progenitor orbit integration failed: {sol.message}")
    return sol.sol, len(sol.t)


def _chandrasekhar(host, host_size, prog_size):
    """Chandrasekhar friction for a host with isotropic Maxwellian velocities.

    The Coulomb logarithm is ln(1 + L^2) / 2, with L = r / max(r_half, G m / v^2).
    """
    G = host.G
    r_half = PLUMMER_HALF_MASS * prog_size

    # Velocity dispersion from the isotropic Jeans equation,
    # rho sigma^2 = int_r^inf rho |dPhi/dr| dr, integrated inwards in ln(r)
    r = np.geomspace(1e-5, 1e5, 8001) * host_size
    xyz = np.zeros((3, r.size))
    xyz[0] = r
    rho = host.density(xyz).value
    integrand = rho * host.gradient(xyz).value[0] * r
    ln_r = np.log(r)
    pressure = cumulative_simpson(integrand[::-1], x=-ln_r[::-1], initial=0)[::-1]
    inner = r <= 1e4 * host_size  # drop the outer edge, where the integral is truncated
    sigma = CubicSpline(ln_r[inner], np.sqrt(pressure[inner] / rho[inner]))

    def acceleration(x, v, m):
        r = np.linalg.norm(x)
        speed = np.linalg.norm(v)
        X = speed / (np.sqrt(2) * sigma(np.log(r)))
        slower = erf(X) - 2 * X / np.sqrt(np.pi) * np.exp(-(X**2))
        coulomb = 0.5 * np.log1p((r / max(r_half, G * m / speed**2)) ** 2)
        rho = host.density(x).value[0]
        return -4 * np.pi * G**2 * m * rho * coulomb * slower * v / speed**3

    return acceleration
