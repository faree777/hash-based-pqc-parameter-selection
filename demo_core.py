"""Picking hash-based signature parameters for a constrained device.

The benchmark really runs Lamport and W-OTS keygen/sign/verify from
experiment.py and counts every SHA-256 call.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import demo_kit
import experiment as ex

TITLE = "Two dials that disagree"

INTRO = """A hash-based signature has two dials that pull against each other.
Raising the Winternitz parameter **w** shrinks the signature but multiplies the
hashing needed to produce it. Which one matters depends on the device: a
long-range radio makes bytes expensive, a slow MCU makes hashes expensive.

**Set ρ — the cost of sending one byte, measured in hashes — and
the optimal w follows.** Everything in the table is counted from a real run."""

NOTE = """Counting hashes rather than timing them is what makes the rule
portable: measure your own device's ρ once and the choice follows exactly,
whatever your clock speed."""

WS = [1, 2, 4, 8]
PROFILES = {
    "custom (use the slider)": None,
    "LoRa (long range, expensive radio)": 3000.0,
    "BLE (short range)": 240.0,
    "Wi-Fi / wired (cheap link)": 4.0,
}

EXPLAIN = r"""**What the experiment does.** It really generates keys,
signs and verifies with Lamport and with W-OTS at four Winternitz parameters,
counting every SHA-256 call rather than timing it, then asks which parameter a
given device should actually use.

**The table** shows the trade-off directly: raising `w` shrinks the signature
and multiplies the hashing. Those are the two dials, and they move in opposite
directions. The energy column combines them for your device, and the arrow
marks the winner.

**The left plot** is total energy against ρ, the cost of transmitting one byte
expressed in hashes. One line per parameter choice; where the lines cross is
where the right answer changes. The red line is your device.

**The right plot** is the trade-off on its own, independent of any device:
every byte you save costs hashes, steeply.

**Why counting beats timing.** Counting makes the rule portable — measure ρ once
for your own hardware and the choice follows exactly, whatever your clock
speed. That is what the crossover table gives you.

**What to try.** Switch the profile from LoRa to Wi-Fi and watch the optimal
`w` move. A costly radio pays for hashing to save bytes; a cheap link does
not."""

CONTROLS = [
    {"id": "profile", "label": "Device profile", "type": "dropdown",
     "choices": list(PROFILES), "value": "BLE (short range)"},
    {"id": "rho", "label": "ρ — bytes-to-hashes energy ratio",
     "type": "slider", "min": 0.1, "max": 5000, "step": 0.1, "value": 240.0},
    {"id": "height", "label": "Merkle height (2^h signatures per key)",
     "type": "slider", "min": 2, "max": 16, "step": 1, "value": 10},
]

ACTIONS = [{"id": "run", "label": "Benchmark and choose the parameters",
            "primary": True}]

_BENCH = {}


def bench_all(trials=8):
    if not _BENCH:
        _BENCH["lamport"] = ex.bench(ex.Lamport(), trials=trials)
        for w in WS:
            _BENCH[w] = ex.bench(ex.WOTS(w), trials=trials)
    return _BENCH


def _energy(r, rho):
    """E(w) = bytes(w) * rho + hashes(w), both counted rather than timed."""
    return r["sig_bytes"] * rho + r["hashes_sign"]


def run(profile, rho, height):
    plt.close("all")
    if PROFILES.get(profile) is not None:
        rho = PROFILES[profile]
    b = bench_all()
    rows = [b[w] for w in WS]
    h = int(height)
    es = [_energy(r, rho) for r in rows]
    best = int(np.argmin(es))

    md = ["Each row is a real keygen + sign + verify with every SHA-256 call "
          "counted.\n",
          "| w | signature bytes | hashes to sign | hashes to verify | "
          f"energy at ρ={rho:g} | correct |",
          "|---|---|---|---|---|---|"]
    for i, (w, r) in enumerate(zip(WS, rows)):
        mark = " **← best**" if i == best else ""
        md.append(f"| {w} | {r['sig_bytes']:,} | {r['hashes_sign']:,.0f} | "
                  f"{r['hashes_verify']:,.0f} | {es[i]:,.0f}{mark} | "
                  f"{r['correct']} |")

    lam = b["lamport"]
    md.append(f"\nLamport, for reference: {lam['sig_bytes']:,} signature bytes.")
    md.append(f"\n**At ρ = {rho:g} the right choice is w = {WS[best]}**, "
              f"with a {rows[best]['sig_bytes']:,}-byte signature costing "
              f"{rows[best]['hashes_sign']:,.0f} hashes to produce.")

    md.append("\n### Where the answer changes\n")
    md.append("| comparison | ρ\\* threshold | rule |")
    md.append("|---|---|---|")
    for a, c in zip(rows, rows[1:]):
        r_star = ex.crossover_ratio_hashes(a, c)
        wa = a["scheme"].split("=")[1].rstrip(")")
        wc = c["scheme"].split("=")[1].rstrip(")")
        if np.isfinite(r_star):
            md.append(f"| w={wa} vs w={wc} | {r_star:,.1f} | "
                      f"use w={wc} when ρ > {r_star:,.1f} |")
        else:
            md.append(f"| w={wa} vs w={wc} | — | w={wc} is not smaller |")

    many = rows[best]["sig_bytes"] + rows[best]["pk_bytes"] + h * 32 + 4
    md.append(f"\n### Many-time signatures\n"
              f"Wrapping w={WS[best]} in a Merkle tree of height {h} gives "
              f"{2**h:,} signatures from one public key at **{many:,} bytes** "
              f"each: the one-time signature, its public key, {h} "
              f"authentication-path nodes and the index. Height costs 32 bytes "
              f"per level and doubles keygen work each time.")

    rhos = np.logspace(-1, 4, 240)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    for w, r in zip(WS, rows):
        ax[0].loglog(rhos, [_energy(r, x) for x in rhos], lw=2, label=f"w={w}")
    ax[0].axvline(rho, color="red", ls=":", lw=1.5, label="your device")
    ax[0].set_xlabel("ρ  =  cost of sending one byte, in hashes")
    ax[0].set_ylabel("energy per signature (hash units)")
    ax[0].set_title("Which parameter wins depends only on ρ")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3, which="both")

    ax[1].plot([r["sig_bytes"] for r in rows],
               [r["hashes_sign"] for r in rows], marker="o", lw=2)
    ax[1].set_xlabel("signature bytes")
    ax[1].set_ylabel("hashes to sign")
    ax[1].set_title("The two dials disagree")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    # the w=1 point sits against the right spine; let the placer find room
    demo_kit.label_points(ax[1], [r["sig_bytes"] for r in rows],
                          [r["hashes_sign"] for r in rows],
                          [f"w={w}" for w in WS])
    return "\n".join(md), fig


def call(action, v):
    return run(v["profile"], v["rho"], v["height"])
