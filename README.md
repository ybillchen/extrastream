# extrastream

Mock stellar streams around external galaxies, built on
[gala](https://gala.adrian.pw). The package has one function, `create_stream()`: it
disrupts a progenitor on an orbit around a host galaxy and returns the positions and
velocities of its stream today.

![Sixteen random streams around a 1e12 Msun galaxy](examples/stream_1e12_galaxy.png)

*Sixteen random streams around a galaxy with M200 = 10¹² Msun, made by
[examples/stream_1e12_galaxy.py](examples/stream_1e12_galaxy.py).*

## Install

You need Python 3.12 or newer. On Linux (x86-64) and Apple Silicon Macs (macOS 15 or
newer), run this in a clone of the repository:

```
pip install .
```

On Windows, install gala first; see [Windows](#windows).

## Use

Every parameter has a default, and several defaults are random:

```python
from extrastream import create_stream

stream = create_stream(seed=1)
x, y, z, vx, vy, vz = stream.T
```

`stream` is an array with one row per tracer: `x, y, z` in kpc and `vx, vy, vz` in km/s,
centered on the host. A stream of 2000 tracers takes a few seconds.

Set any parameter yourself, and add `return_params=True` to see the values that were
used:

```python
stream, params = create_stream(
    prog_mass=1e9,
    prog_w0=[30, 0, 10, 20, 120, 30],
    host_mass=1e12,
    start_time=-5000,
    end_time=-1000,
    dynamical_friction=True,
    return_params=True,
)
print(params["host_size"], params["r_peri"], params["r_apo"])
```

`params` holds every parameter below except `seed`, plus the pericenter `r_peri` and
apocenter `r_apo` in kpc, and the `inclination` of the orbit normal from the z-axis in
degrees.

## Parameters

Plain numbers are read in these units. Astropy quantities are converted.

| Parameter | Unit | Meaning | Default |
| --- | --- | --- | --- |
| `prog_mass` | Msun | progenitor mass at `start_time` | random, `dN/dM ∝ M⁻²` between 0.001 and 0.01 `host_mass` |
| `prog_w0` | kpc, km/s | progenitor `x, y, z, vx, vy, vz` today | random orbit, see below |
| `prog_size` | kpc | progenitor Plummer radius | tidal radius of `prog_mass` at pericenter |
| `host_potential` | | host profile | `"nfw"`, the only one for now |
| `host_mass` | Msun | host M200 | 1e12 |
| `host_size` | kpc | host scale radius | from the concentration–mass relation of Dutton & Macciò (2014); 25 kpc for 1e12 Msun |
| `start_time` | Myr | start of the tracer release; today is 0 and the past is negative | random, 10 to 2 Gyr ago |
| `end_time` | Myr | end of the release, when the progenitor is gone | 2 Gyr after `start_time` |
| `tracer_rate` | 1/Myr | tracers released per Myr, both tails combined | 1 |
| `method` | | `"chen25"`, `"fardal15"` or `"streakline"` | `"chen25"` |
| `dynamical_friction` | | friction from the host on the progenitor | `False` |
| `seed` | | seed for everything random | none |

The random orbit has:

- pericenter and apocenter drawn log-uniformly between `host_size` and half of r200,
  which is 25 to 105 kpc for the default host
- its normal, the angular momentum vector, within 45° of the z-axis
- a random phase, uniform in time

## Model

1. The progenitor orbit is traced back from `prog_w0` today to `start_time`, with
   Chandrasekhar friction if requested.
2. From `start_time` to `end_time` the progenitor mass falls linearly to zero.
3. Over the same time, tracers are released in leading and trailing pairs, evenly spaced
   in time. The release conditions use the progenitor mass at that moment.
4. The tracers feel the host and the progenitor, a Plummer sphere of fixed size and
   shrinking mass. After `end_time` they move in the host alone until today.

Release methods:

- `"chen25"`: Chen et al. (2025)
- `"fardal15"`: Fardal et al. (2015), with the published parameters
- `"streakline"`: Küpper et al. (2012)

Things to know:

- Chen et al. developed their method for globular cluster streams. The default
  progenitors are much more massive, so treat the detailed structure with caution.
- If the progenitor is gone by today, `prog_w0` is where it would be had it stayed on
  its orbit.
- The host is static, spherical and fixed at the origin. It does not respond to the
  progenitor.
- Tracers do not feel friction or each other.
- Friction matters most for massive progenitors. It assumes isotropic host velocities
  and a Coulomb logarithm of `ln(1 + L²) / 2`, where `L = r / max(r_half, G m / v²)`.
- In `"chen25"`, the release radius is Gaussian. About 1 tracer in 100,000 is drawn at a
  negative radius or within 0.1 tidal radii, and is drawn again.

## Development

```
pip install -e ".[test,examples]"
pytest
python examples/stream_1e12_galaxy.py
```
