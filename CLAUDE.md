# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Use the interpreter in the git-ignored `.venv`: `.venv/Scripts/python` on Windows, `.venv/bin/python` elsewhere.

```
python -m pip install -e ".[test,examples]"
python -m pytest                                                      # 40 s
python -m pytest tests/test_create_stream.py::test_no_kink_between_tails
python -m pytest -k "random or default"
python examples/stream_1e12_galaxy.py                                 # 35 s, rewrites the .png next to it
```

No linter or formatter is configured.

gala has no Windows wheels, so `pip install gala` tries to compile it there. If the git-ignored `wheels/` folder holds a gala wheel, install that first. Otherwise see "Windows" in `README.md`. gala must have GSL, or `TimeInterpolatedPotential` is unavailable.

## Architecture

The package exposes one function, `create_stream()`, and a test enforces that. All code is in `src/extrastream/_stream.py`. `create_stream()` runs these steps:

1. Fill in the defaults. The random ones use `_random_mass`, `_release_window` and `_random_w0`; their ranges are constants at the top of the file.
2. `_progenitor_orbit`: integrate the progenitor back from today (`t = 0`) to `start_time` with scipy, with `_chandrasekhar` friction if requested. Return a dense solution that the later steps evaluate.
3. `_release`: draw the tracers with a gala stream DF, using the mass at each release time.
4. Integrate each trailing + leading pair from release to `end_time` in a gala composite potential: the host plus a `TimeInterpolatedPotential` Plummer sphere that follows the orbit while its mass falls to zero.
5. Integrate all tracers together from `end_time` to today in the host alone.

gala's `MockStreamGenerator` is not used because it integrates the progenitor itself and has no dynamical friction. Without friction the results must agree, which `test_matches_gala_generator` checks.

## Conventions

- Internal units are gala's `galactic`: kpc, Myr, Msun, and velocities in kpc/Myr. Conversion to and from km/s (`KMS`) happens only in `_parse_w0` and at the end of `create_stream()`.
- Times are in Myr with today at 0 and the past negative. `prog_w0` is the position today, even if the progenitor is disrupted earlier.
- `host_mass` is M200, not gala's NFW scale mass. `_nfw` converts.
- One generator feeds all random draws, in the order mass, release window, orbit, tracers. Adding or reordering draws changes every seeded stream, including the example figure.
- Defaults are described in three places besides the code: the `create_stream()` docstring, the parameter table in `README.md`, and the tests. Change them together, then rerun the example.

## Pitfalls

- `TimeInterpolatedPotential` returns NaN outside its time knots, so the last knot sits 1e-6 Myr past `end_time`.
- gala's stream DFs skip releases with zero progenitor mass but leave rows of zeros for them. Release times therefore stop short of `end_time`, where the mass reaches zero.
- `ChenStreamDF` draws a Gaussian release radius that can be negative or near zero, giving NaN or runaway speeds in about 1 tracer in 100,000. `_release` redraws those. A bug of this kind shows up only over many seeds, so try dozens after changing the release or the defaults.
- `_tidal_radius` assumes `Omega^2 > d2Phi/dr2`. This always holds for NFW but can fail for near-radial orbits in cored profiles, so a new host profile needs a check there.
