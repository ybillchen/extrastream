import inspect
from types import SimpleNamespace

import astropy.units as u
import gala.dynamics as gd
import gala.potential as gp
import numpy as np
import pytest
from astropy import constants as const
from astropy.cosmology import default_cosmology
from gala.units import galactic
from scipy.special import erf
from scipy.stats import kstest, uniform

import extrastream
from extrastream import _stream, create_stream

W0 = [30.0, 0.0, 10.0, 20.0, 120.0, 30.0]
KW = dict(
    prog_mass=1e6,
    prog_w0=W0,
    host_mass=1e12,
    host_size=20.0,
    start_time=-1000.0,
    end_time=0.0,
    tracer_rate=0.1,
    prog_size=0.004,
    seed=1,
)
HOST = _stream._nfw(1e12, 20.0)


def test_only_public_function():
    assert extrastream.__all__ == ["create_stream"]


@pytest.mark.parametrize("method", ["chen25", "fardal15", "streakline"])
@pytest.mark.parametrize("friction", [False, True])
def test_output(method, friction):
    stream = create_stream(**KW, method=method, dynamical_friction=friction)
    assert stream.shape == (100, 6)
    assert np.isfinite(stream).all()
    # The youngest pair is still next to the progenitor's current position
    assert np.linalg.norm(stream[-2:, :3] - W0[:3], axis=1).max() < 1.0


def test_defaults():
    stream = create_stream(seed=2)
    assert stream.shape == (2000, 6)  # 1 tracer per Myr for 2 Gyr
    np.testing.assert_array_equal(stream, create_stream(seed=2))
    assert not np.allclose(stream, create_stream(seed=3))


def test_return_params():
    stream, params = create_stream(seed=2, tracer_rate=0.1, return_params=True)
    np.testing.assert_array_equal(stream, create_stream(seed=2, tracer_rate=0.1))
    names = set(inspect.signature(create_stream).parameters) - {"seed", "return_params"}
    assert set(params) == names | {"r_peri", "r_apo", "inclination"}
    # They are complete: with streakline, which is not random, they fix the stream
    stream, params = create_stream(
        seed=2, tracer_rate=0.1, method="streakline", dynamical_friction=True, return_params=True
    )
    inputs = {name: params[name] for name in names}
    np.testing.assert_allclose(create_stream(**inputs), stream, atol=1e-3)


def test_inclination():
    for v, expected in (([0, 120, 0], 0), ([0, 0, 120], 90), ([0, 60, 60 * 3**0.5], 60)):
        kw = {**KW, "prog_w0": [30, 0, 0, *v], "tracer_rate": 0.002}
        assert create_stream(**kw, return_params=True)[1]["inclination"] == pytest.approx(expected)


def test_bad_releases_are_redrawn():
    """Undefined speeds and releases on top of the progenitor are replaced, others kept."""
    t = np.linspace(-1000, -500, 50)
    orbit, _ = _stream._progenitor_orbit(HOST, _stream._parse_w0(W0), -1000.0, 0.0, None, None)
    mass = np.full(t.size, 1e8)
    good = _stream._release(gd.ChenStreamDF(random_state=1), HOST, orbit(t), t, mass)

    class Spray:
        calls = []

        def __init__(self):
            self.df = gd.ChenStreamDF(random_state=1)

        def sample(self, orbit, mass):
            out = self.df.sample(orbit, mass)
            x, v = out.xyz.copy(), out.v_xyz.copy()
            if not self.calls:
                v[:, 6] = np.nan  # trailing tracer of release 3
                x[:, 41] = orbit.xyz[:, 20] + 1e-3 * u.kpc  # leading tracer of release 20
            self.calls.append(len(mass))
            return SimpleNamespace(xyz=x, v_xyz=v)

    w = _stream._release(Spray(), HOST, orbit(t), t, mass)
    assert Spray.calls == [50, 2]
    assert np.isfinite(w).all()
    changed = np.argwhere((w != good).any(axis=0))
    np.testing.assert_array_equal(changed, [[3, 0], [20, 1]])
    assert np.linalg.norm(w[:3, 20, 1] - orbit(t)[:3, 20]) > 0.1


def test_host_is_defined_by_m200():
    """The mean density inside r200 is 200 times critical, and r_s is host_size."""
    cosmology = default_cosmology.get()
    rho_crit = (3 * cosmology.H0**2 / (8 * np.pi * const.G)).to(u.Msun / u.kpc**3)
    r200 = np.cbrt(1e12 * u.Msun / (4 / 3 * np.pi * 200 * rho_crit)).to(u.kpc)
    enclosed = HOST.mass_enclosed([r200.value, 0, 0] * u.kpc)
    np.testing.assert_allclose(enclosed.to_value(u.Msun), 1e12, rtol=1e-3)
    assert HOST.parameters["r_s"].to_value(u.kpc) == pytest.approx(20)


def test_host_size_scaling():
    """Dutton & Maccio (2014): c200 = 8.04 at 1e12 Msun / h, with slope -0.101."""
    for mass, c in ((1e12 / 0.671, 8.035), (1e14 / 0.671, 8.035 * 100**-0.101)):
        assert _stream._r200(mass) / _stream._scale_radius(mass) == pytest.approx(c, rel=1e-3)


def test_random_mass():
    rng = np.random.default_rng(0)
    mass = np.array([_stream._random_mass(1e12, rng) for _ in range(5000)])
    # N(<M) for dN/dM ~ M^-2 between 1e9 and 1e10
    cdf = lambda m: (1 / 1e9 - 1 / m) / (1 / 1e9 - 1 / 1e10)
    assert mass.min() >= 1e9 and mass.max() <= 1e10
    assert kstest(mass, cdf).pvalue > 0.01


def test_random_orbit():
    rng = np.random.default_rng(0)
    low, high = 20, 0.5 * _stream._r200(1e12)  # scale radius and half of r200
    w = np.array([_stream._random_w0(HOST, low, high, rng) for _ in range(300)])
    apsides = []
    for wi in w:  # measure the apsides by integrating each orbit
        orbit = HOST.integrate_orbit(
            gd.PhaseSpacePosition(wi[:3] * u.kpc, wi[3:] * u.kpc / u.Myr),
            t=np.linspace(0, 6000, 3001) * u.Myr,
            Integrator="dopri853",
        )
        r = np.linalg.norm(orbit.xyz.to_value(u.kpc), axis=0)
        apsides.append((r.min(), r.max()))
        assert _stream._apsides(HOST, wi)[:2] == pytest.approx((r.min(), r.max()), rel=1e-3)
    apsides = np.log(np.array(apsides) / low) / np.log(high / low)
    assert apsides.min() > -1e-6 and apsides.max() < 1 + 1e-6
    # The smaller and larger of two uniform variables have CDFs 1 - (1 - x)^2 and x^2
    assert kstest(apsides[:, 0], lambda x: 1 - (1 - x) ** 2).pvalue > 0.01
    assert kstest(apsides[:, 1], lambda x: x**2).pvalue > 0.01

    # The orbit normal is uniform on the sphere within 45 degrees of +z
    normal = np.cross(w[:, :3], w[:, 3:])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    cos_max = np.cos(np.pi / 4)
    assert normal[:, 2].min() > cos_max
    assert kstest(normal[:, 2], uniform(cos_max, 1 - cos_max).cdf).pvalue > 0.01
    # Its azimuth and the position along the orbit, from the ascending node, are uniform
    node = np.stack((-normal[:, 1], normal[:, 0], 0 * normal[:, 0]), axis=1)
    along = np.sum(w[:, :3] * node, axis=1)
    ahead = np.sum(w[:, :3] * np.cross(normal, node), axis=1)
    for angle in (np.arctan2(normal[:, 1], normal[:, 0]), np.arctan2(ahead, along)):
        assert kstest(angle, uniform(-np.pi, 2 * np.pi).cdf).pvalue > 0.01


@pytest.mark.parametrize("host_mass", [1e11, 1e12, 1e13])
def test_default_orbit_scales_with_host(host_mass):
    for seed in range(5):
        _, params = create_stream(
            host_mass=host_mass, tracer_rate=0.001, seed=seed, return_params=True
        )
        r_max = 0.5 * _stream._r200(host_mass)
        assert params["host_size"] < params["r_peri"] < params["r_apo"] < r_max


def test_apsides_at_turning_points():
    """w0 exactly at pericenter, at apocenter and on a circular orbit."""
    v_circ = np.sqrt(30 * HOST.gradient([30.0, 0, 0]).value[0, 0])
    for factor in (0.7, 1.0, 1.3):
        peri, apo, _ = _stream._apsides(HOST, np.array([30.0, 0, 0, 0, factor * v_circ, 0]))
        assert peri == pytest.approx(30, rel=1e-6) if factor >= 1 else peri < 29
        assert apo == pytest.approx(30, rel=1e-6) if factor <= 1 else apo > 31
    # Faster than escape speed: a pericenter, but no apocenter
    peri, apo, _ = _stream._apsides(HOST, np.array([30.0, 0, 0, 0, 5 * v_circ, 0]))
    assert peri == pytest.approx(30, rel=1e-6) and apo == np.inf


def test_release_window():
    rng = np.random.default_rng(0)
    windows = np.array([_stream._release_window(None, None, rng) for _ in range(500)])
    np.testing.assert_allclose(windows[:, 1] - windows[:, 0], 2000)
    assert kstest(windows[:, 0], uniform(-10000, 8000).cdf).pvalue > 0.01
    assert _stream._release_window(-5000, None, rng) == (-5000, -3000)
    assert _stream._release_window(None, 0, rng) == (-2000, 0)


def test_default_prog_size():
    """The default size is the tidal radius at pericenter, here from NFW formulas."""
    w = np.array([40.0, 0, 0, 0, 0.15, 0])
    peri, _, L = _stream._apsides(HOST, w)
    m_scale = HOST.parameters["m"].value
    x = peri / 20
    enclosed = m_scale * (np.log(1 + x) - x / (1 + x))
    d2phi = HOST.G * (m_scale / 20**3 / (x * (1 + x) ** 2) - 2 * enclosed / peri**3)
    size = np.cbrt(HOST.G * 1e9 / (L**2 / peri**4 - d2phi))
    assert _stream._tidal_radius(HOST, peri, L, 1e9) == pytest.approx(size, rel=1e-6)

    kw = {**KW, "prog_mass": 1e9, "prog_w0": [*w[:3], *(w[3:] / _stream.KMS)]}
    np.testing.assert_allclose(
        create_stream(**{**kw, "prog_size": None}), create_stream(**{**kw, "prog_size": size}),
        atol=1e-5,
    )


def test_matches_gala_generator():
    """Without friction this is gala's MockStreamGenerator with a fading progenitor."""
    t = np.linspace(-1000, 0, 1001)
    mass = 1e6 * -t / 1000 * u.Msun
    n_particles = np.zeros(t.size, dtype=int)
    n_particles[:-1:20] = 1
    start = HOST.integrate_orbit(
        gd.PhaseSpacePosition(W0[:3] * u.kpc, W0[3:] * u.km / u.s),
        t=t[::-1] * u.Myr,
        Integrator="dopri853",
    )[-1]
    # Knots reach past both ends, because gala returns NaN outside them
    knots = np.linspace(-1001, 1, 1003)
    progenitor = gp.TimeInterpolatedPotential(
        gp.PlummerPotential,
        time_knots=knots * u.Myr,
        m=1e6 * -knots / 1000 * u.Msun,
        b=0.004 * u.kpc,
        units=galactic,
    )
    expected, _ = gd.MockStreamGenerator(
        gd.ChenStreamDF(random_state=1), HOST, progenitor_potential=progenitor
    ).run(start, mass, t=t * u.Myr, n_particles=n_particles)

    stream = create_stream(**KW)
    np.testing.assert_allclose(stream[:, :3].T, expected.xyz.to_value(u.kpc), atol=1e-4)
    np.testing.assert_allclose(stream[:, 3:].T, expected.v_xyz.to_value(u.km / u.s), atol=1e-2)


def test_friction_matches_closed_form():
    """Hernquist (1990) gives the velocity dispersion in closed form."""
    M, a, m = 1e12, 20.0, 1e9
    host = gp.HernquistPotential(m=M, c=a, units=galactic)
    G = host.G
    friction = _stream._chandrasekhar(host, a, prog_size=1.0)
    for r in (2.0, 20.0, 100.0):
        s = r / a
        sigma2 = G * M / (12 * a) * (
            12 * s * (1 + s) ** 3 * np.log((1 + s) / s)
            - s / (1 + s) * (25 + 52 * s + 42 * s**2 + 12 * s**3)
        )
        rho = M * a / (2 * np.pi * r * (r + a) ** 3)
        v = 0.15
        X = v / np.sqrt(2 * sigma2)
        log_lambda = 0.5 * np.log(1 + (r / max(1.3048, G * m / v**2)) ** 2)
        expected = -4 * np.pi * G**2 * m * rho * log_lambda / v**2
        expected *= erf(X) - 2 * X / np.sqrt(np.pi) * np.exp(-(X**2))
        acc = friction(np.array([r, 0, 0]), np.array([0, v, 0]), m)
        np.testing.assert_allclose(acc, [0, expected, 0], rtol=1e-4)


def test_friction_shrinks_orbit():
    """Traced back in time, a progenitor that feels friction starts further out."""
    kw = {**KW, "prog_mass": 2e10, "prog_size": 1.0, "tracer_rate": 0.002}
    w0 = _stream._parse_w0(W0)

    def energy_at_start(friction):
        orbit, _ = _stream._progenitor_orbit(
            HOST, w0, -1000.0, 0.0, lambda t: 2e10 * -t / 1000, friction
        )
        w = orbit(-1000.0)
        return HOST.energy(w[:3]).value[0] + 0.5 * np.sum(w[3:] ** 2)

    assert energy_at_start(_stream._chandrasekhar(HOST, 20.0, 1.0)) > energy_at_start(None)
    assert not np.allclose(create_stream(**kw), create_stream(**kw, dynamical_friction=True))


@pytest.mark.parametrize("friction", [False, True])
def test_evolves_to_present(friction):
    """A stream that ended 3 Gyr ago is the finished stream moved on by 3 Gyr."""
    def move(w, t):  # in the host alone
        orbit = HOST.integrate_orbit(
            gd.PhaseSpacePosition(w[:, :3].T * u.kpc, w[:, 3:].T * u.km / u.s),
            t=np.linspace(0, t, 1501) * u.Myr,
            Integrator="dopri853",
        )[-1]
        w = np.concatenate((orbit.xyz.to_value(u.kpc), orbit.v_xyz.to_value(u.km / u.s)))
        return w.reshape(6, -1).T

    kw = {**KW, "prog_mass": 1e9, "prog_size": 0.5, "dynamical_friction": friction}
    w0_then = move(np.array([W0]), -3000)[0]
    finished = create_stream(**{**kw, "prog_w0": w0_then})
    old = create_stream(**{**kw, "start_time": -4000, "end_time": -3000})
    assert not np.allclose(old, finished, atol=1)
    np.testing.assert_allclose(old, move(finished, 3000), atol=1e-2)


def test_no_kink_between_tails():
    """The progenitor fades to nothing, so the tails meet at its position.

    On a circular orbit a constant-mass progenitor leaves a step in radius of a few
    tidal radii between the tails, right up to the progenitor.
    """
    v_circ = np.sqrt(40 * HOST.gradient([40.0, 0, 0]).value[0, 0]) / _stream.KMS
    stream = create_stream(
        1e8, [40, 0, 0, 0, v_circ, 0], host_size=20, start_time=-2500, end_time=-500, seed=1
    )
    offset = np.hypot(stream[:, 0], stream[:, 1]) - 40
    angle = np.degrees(np.arctan2(stream[:, 1], stream[:, 0]))

    def step(low, high):
        trailing = offset[(angle > -high) & (angle < -low)]
        leading = offset[(angle > low) & (angle < high)]
        assert min(len(trailing), len(leading)) > 10
        return np.median(trailing) - np.median(leading)

    assert 0 < step(1, 4) < 0.5 * step(10, 20) < 3


def test_tails():
    """Trailing tracers (even rows) sit at higher energy than leading ones."""
    stream = create_stream(**KW)
    energy = (
        HOST.energy(stream[:, :3].T).to_value(u.km**2 / u.s**2)
        + 0.5 * np.sum(stream[:, 3:] ** 2, axis=1)
    )
    assert np.median(energy[::2]) > np.median(energy[1::2])


def test_units():
    reference = create_stream(**KW)
    quantities = create_stream(
        1e6 * u.Msun,
        gd.PhaseSpacePosition(W0[:3] * u.kpc, W0[3:] * u.km / u.s),
        "NFW",
        1e12 * u.Msun,
        20000 * u.pc,
        start_time=-1 * u.Gyr,
        end_time=0 * u.Gyr,
        tracer_rate=100 / u.Gyr,
        prog_size=4 * u.pc,
        seed=1,
    )
    np.testing.assert_allclose(quantities, reference, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "change, match",
    [
        ({"host_potential": "plummer"}, "host_potential"),
        ({"method": "spam"}, "method"),
        ({"prog_mass": 0}, "prog_mass"),
        ({"tracer_rate": -1}, "tracer_rate"),
        ({"end_time": -2000}, "later than start_time"),
        ({"start_time": 5000, "end_time": 6000}, "present day"),
        ({"prog_w0": [1, 2, 3]}, "prog_w0"),
        ({"prog_w0": [30, 0, 0, 100, 0, 0]}, "tidal radius"),
        ({"host_size": -1}, "host_size"),
        ({"host_size": 150, "prog_w0": None}, "half of r200"),
    ],
)
def test_bad_input(change, match):
    with pytest.raises(ValueError, match=match):
        create_stream(**{**KW, **change})
