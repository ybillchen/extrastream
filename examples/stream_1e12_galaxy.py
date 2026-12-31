"""Generate 16 random mock stellar streams in a galaxy with M200 = 1e12 Msun.

Run with:  python examples/stream_1e12_galaxy.py
It takes about half a minute. The figure is saved next to this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from extrastream import create_stream

# Only the host mass is chosen here. The host scale radius follows from it, and the
# progenitor mass, orbit and release times are drawn at random for each seed. To fix
# any of them, pass your own value, e.g. prog_mass=2e10.
SEEDS = range(16)
streams, params = [], []
for seed in SEEDS:
    # One row per tracer today: x, y, z [kpc], vx, vy, vz [km/s], centered on the host
    stream, used = create_stream(host_mass=1e12, seed=seed, return_params=True)
    streams.append(stream)
    params.append(used)
    print(f"seed {seed}: {len(stream)} tracers, progenitor mass {used['prog_mass']:.2g} Msun")


def scientific(value):
    number, exponent = f"{value:.1e}".split("e")
    return f"${number} \\times 10^{{{int(exponent)}}}$"


fig, axes = plt.subplots(4, 4, figsize=(12, 9.65), sharex=True, sharey=True)
fig.subplots_adjust(left=0.06, right=0.8, bottom=0.06, top=0.98, wspace=0.05, hspace=0.05)

# The same range in every panel: 99% of all tracers, plus a margin for the text
limit = 1.2 * np.percentile(np.abs(np.concatenate(streams)[:, :2]).max(axis=1), 99)
r_s = params[0]["host_size"]
angle = np.linspace(0, 2 * np.pi, 200)

for ax, seed, stream, p in zip(axes.flat, SEEDS, streams, params):
    ax.scatter(stream[:, 0], stream[:, 1], s=2, color="red", linewidths=0, label="Stream")
    ax.plot(r_s * np.cos(angle), r_s * np.sin(angle), color="#666666", label="Host scale radius")
    ax.plot(0, 0, "+", color="#191919", markersize=6)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set(xticks=[-100, 0, 100], yticks=[-100, 0, 100])

    # What differs between the realizations, in the corners
    start, end = -p["start_time"] / 1000, -p["end_time"] / 1000
    corners = {
        (0.03, 0.97): f"seed {seed}\n{scientific(p['prog_mass'])} $M_\\odot$",
        (0.97, 0.97): f"$r_\\mathrm{{peri}}$: {p['r_peri']:.1f} kpc\n"
        f"$r_\\mathrm{{apo}}$: {p['r_apo']:.1f} kpc",
        (0.03, 0.03): f"inclination: {p['inclination']:.0f}°\n"
        f"$r_\\mathrm{{Plummer}}$: {p['prog_size']:.1f} kpc",
        (0.97, 0.03): f"release:\n{start:.1f}–{end:.1f} Gyr ago",
    }
    for (left, bottom), text in corners.items():
        ax.text(
            left,
            bottom,
            text,
            transform=ax.transAxes,
            ha="left" if left < 0.5 else "right",
            va="bottom" if bottom < 0.5 else "top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.8, "linewidth": 0, "pad": 1},
        )

for ax in axes[-1]:
    ax.set_xlabel("x [kpc]")
for ax in axes[:, 0]:
    ax.set_ylabel("y [kpc]")

# What all realizations share
p = params[0]
shared = f"""\
Host
  profile: {p["host_potential"].upper()}
  $M_{{200}}$: {scientific(p["host_mass"])} $M_\\odot$
  scale radius: {p["host_size"]:.1f} kpc

Progenitor
  dynamical friction: {"on" if p["dynamical_friction"] else "off"}

Release
  duration: {(p["end_time"] - p["start_time"]) / 1000:g} Gyr
  rate: {p["tracer_rate"]:g} per Myr
  method: {p["method"]}"""
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    frameon=False,
    markerscale=4,
    loc="upper left",
    bbox_to_anchor=(0.805, 0.985),
)
fig.text(0.815, 0.9, shared, va="top", linespacing=1.4)

output = Path(__file__).with_suffix(".png")
fig.savefig(output, dpi=150)
print("saved", output)
