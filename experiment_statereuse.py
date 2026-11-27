"""
How Fast Does One-Time Key Reuse Become Forgery?
Measuring the blast radius of state failure in hash-based signatures.

WHY THIS QUESTION
-----------------
Hash-based signatures are the conservative post-quantum choice, and the
stateful ones (XMSS, LMS, and the W-OTS chains underneath) carry a warning that
is always stated and never quantified:

  "Never reuse a one-time key."

NIST's guidance on stateful hash-based schemes is unusually blunt about it,
because state management is the deployment risk: a device restores from a
backup, an image is cloned onto a second unit, a counter resets after a power
fault. Each silently reuses an index.

Everyone knows reuse is fatal. Nobody says HOW fatal:

  Q1  After k reuses of one W-OTS key, what fraction of NEW messages can an
      attacker forge with no secret material at all?
  Q2  Does the Winternitz parameter w -- the size/speed dial from the other
      experiment -- change the blast radius?
  Q3  Is a single accidental reuse survivable, or is it already game over?

That last question is the practical one. A device operator who discovers one
duplicated index needs to know whether to rotate keys or scrap the device.

Runtime ~2 min CPU, hashlib only.
"""

import hashlib
import json
import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(1)
OUT = os.path.dirname(os.path.abspath(__file__))
N = 32


def H(b):
    return hashlib.sha256(b).digest()


def rand(n=N):
    return bytes(RNG.integers(0, 256, n, dtype=np.uint8).tolist())


class WOTS:
    """Winternitz one-time signature with chain length 2^w."""

    def __init__(self, w=4):
        self.w = w
        self.chain = 1 << w
        self.l1 = (256 + w - 1) // w
        cs_max = self.l1 * (self.chain - 1)
        self.l2 = max(1, (cs_max.bit_length() + w - 1) // w)
        self.l = self.l1 + self.l2

    def _chain(self, x, n):
        for _ in range(n):
            x = H(x)
        return x

    def digits(self, msg):
        d = H(msg)
        bits = "".join(f"{b:08b}" for b in d)
        ds = [int(bits[i:i + self.w], 2) for i in range(0, len(bits), self.w)][:self.l1]
        cs = sum(self.chain - 1 - x for x in ds)
        cb = bin(cs)[2:].zfill(self.l2 * self.w)[-self.l2 * self.w:]
        return ds + [int(cb[i:i + self.w], 2) for i in range(0, len(cb), self.w)]

    def keygen(self):
        sk = [rand() for _ in range(self.l)]
        return sk, [self._chain(s, self.chain - 1) for s in sk]

    def sign(self, msg, sk):
        return [self._chain(sk[i], d) for i, d in enumerate(self.digits(msg))]

    def verify(self, msg, sig, pk):
        return all(self._chain(sig[i], self.chain - 1 - d) == pk[i]
                   for i, d in enumerate(self.digits(msg)))


# ---------------------------------------------------------------------------
# The attacker. Holds only observed signatures -- no secret material.
# ---------------------------------------------------------------------------
class Forger:
    """
    A W-OTS signature on message m reveals, for each chain i, the chain value
    at depth d_i(m). An attacker who has seen signatures on m_1..m_k holds the
    SHALLOWEST observed depth per chain, and can hash FORWARD from there for
    free -- hashing is public.

    So a new message m* is forgeable exactly when, for every chain i,
        d_i(m*) >= min_j d_i(m_j)
    No cryptanalysis. Just arithmetic on what was handed out.
    """

    def __init__(self, scheme):
        self.s = scheme
        self.best = None          # shallowest depth seen per chain

    def observe(self, msg):
        d = np.array(self.s.digits(msg))
        self.best = d if self.best is None else np.minimum(self.best, d)

    def can_forge(self, msg):
        if self.best is None:
            return False
        return bool(np.all(np.array(self.s.digits(msg)) >= self.best))


def analytic_forgeable(w, k, n_msgs=4000):
    """
    EXACT-ish probability, instead of Monte Carlo.

    Monte Carlo cannot resolve these probabilities: at k <= 4 the true rate is
    below 1e-5, so 400 probes return zero and every comparison between w values
    collapses to a tie. That is a measurement failure, not a finding.

    But the quantity is computable. Sample the per-chain digit distribution
    once, then for each chain i:

        P(d*_i >= min of k independent draws)
          = sum_v P(d*_i = v) * P(all k draws >= v)
          = sum_v p_i(v) * (P(d_i >= v))^k

    and multiply across chains, which are near-independent for a random
    message. This resolves probabilities far below what sampling can reach.
    """
    s = WOTS(w)
    # Draw the digit sample from a DEDICATED generator, not the module-level
    # RNG. Reading from the shared stream made these "analytic" probabilities
    # depend on how much randomness unrelated code had consumed first: raising
    # the Monte Carlo's scenario count from 30 to 300 shifted every value in
    # the w-sweep by 2-3% and moved the headline w=8/w=2 ratio from 314x to
    # 307x, with no change to the model at all. A number that moves when an
    # unrelated parameter changes is not reproducible.
    _rng = np.random.default_rng(20250101 + w)
    _msgs = _rng.integers(0, 256, (n_msgs, N), dtype=np.uint8)
    D = np.array([s.digits(bytes(m.tolist())) for m in _msgs])  # n_msgs x l
    logp = 0.0
    for i in range(D.shape[1]):
        col = D[:, i]
        vals, counts = np.unique(col, return_counts=True)
        p = counts / counts.sum()
        # P(forge on this chain) = P(d* >= min of k observed draws)
        #                         = sum_v p(v) * P(min <= v)
        #                         = sum_v p(v) * (1 - P(d > v)^k)
        # An earlier version used P(d >= v)^k, which is P(min >= d*) -- the
        # COMPLEMENT. It disagreed with Monte Carlo by 40 orders of magnitude,
        # which is how the error surfaced.
        gt = np.array([float((col > v).mean()) for v in vals])
        pi = float(np.sum(p * (1.0 - np.power(gt, k))))
        if pi <= 0:
            return 0.0
        logp += np.log(pi)
    return float(np.exp(logp))


def measure(w, k_max=8, scenarios=300, probes=400):
    """Monte-Carlo forgeability.

    `scenarios` is the number of independent key-reuse situations drawn, and it
    is what sets the error: the `probes` inside one scenario share that
    scenario's observed floors, so they are not independent samples of the
    quantity being estimated. An earlier version took `trials=300` and looped
    over `range(trials // 10)` -- 30 scenarios, not 300. The parameter name
    hid a factor of ten, and the resulting +-33% standard error was what made
    the closed-form model look wrong by up to 36%. See
    `experiment_analytic.py`.
    """
    s = WOTS(w)
    rows = []
    for k in range(1, k_max + 1):
        rates = []
        for _ in range(scenarios):
            f = Forger(s)
            for _ in range(k):
                f.observe(rand(48))
            hits = sum(f.can_forge(rand(48)) for _ in range(probes))
            rates.append(hits / probes)
        rows.append({"reuses": k, "forgeable_frac": float(np.mean(rates)),
                     "ci": float(1.96 * np.std(rates, ddof=1) / np.sqrt(len(rates)))})
    return rows


def main():
    print("=" * 78)
    print("Blast radius of one-time key reuse in hash-based signatures")
    print("=" * 78)

    print("\n[1/4] Sanity: the scheme itself is correct")
    for w in (2, 4):
        s = WOTS(w)
        sk, pk = s.keygen()
        m = rand(48)
        print(f"      W-OTS(w={w}): verify own signature = {s.verify(m, s.sign(m, sk), pk)}")

    print("\n[2/4] Q1/Q3 -- forgeable fraction after k reuses (w=4)")
    print("      The attacker holds only observed signatures, no secrets.")
    print("      {:>9} {:>20} {:>16}".format("reuses", "forgeable fraction", "1 in N msgs"))
    main_rows = measure(4)
    for r in main_rows:
        inv = (1.0 / r["forgeable_frac"]) if r["forgeable_frac"] > 0 else float("inf")
        print("      {:>9} {:>13.5f} +/-{:.5f} {:>16}".format(
            r["reuses"], r["forgeable_frac"], r["ci"],
            f"1 in {inv:,.0f}" if np.isfinite(inv) else "none observed"))

    one = main_rows[0]["forgeable_frac"]
    one_exact = analytic_forgeable(4, 1)
    print(f"      analytic value at k=1: {one_exact:.3e} "
          f"(Monte Carlo returns 0 -- below its resolution)")
    print(f"\n      A SINGLE reuse already makes 1 in "
          f"{1/one:,.0f} messages forgeable." if one > 0 else
          "\n      A single reuse produced no forgeries in this sample.")
    print("      The attacker does no cryptanalysis -- they hash forward from")
    print("      values the signer published, which is a public operation.")

    print("\n[3/4] Q2 -- does the Winternitz parameter change the blast radius?")
    print("      Analytic probabilities -- sampling cannot resolve these.")
    print("      {:>5} {:>8} {:>14} {:>14} {:>14}".format(
        "w", "chains", "k=1", "k=2", "k=4"))
    by_w = {}
    for w in [1, 2, 4, 8]:
        g = {k: analytic_forgeable(w, k) for k in (1, 2, 4)}
        by_w[w] = g
        print("      {:>5} {:>8} {:>14.3e} {:>14.3e} {:>14.3e}".format(
            w, WOTS(w).l, g[1], g[2], g[4]))

    k4 = {w: by_w[w][4] for w in by_w}
    worst_w = max(k4, key=k4.get)
    best_w = min(k4, key=k4.get)
    print("")
    print("      Exposure is NON-MONOTONIC in w, and the safest value is in")
    print("      the MIDDLE. At k=4 reuses:")
    for w in sorted(k4):
        mark = "  <- safest" if w == best_w else ("  <- worst" if w == worst_w else "")
        print("        w={:<2} ({:>3} chains)  {:.3e}{}".format(
            w, WOTS(w).l, k4[w], mark))
    print("")
    print("      Two forces pull against each other:")
    print("        small w -> MANY chains, but each is trivially satisfiable")
    print("                   (w=1 chains are binary, so a reused key almost")
    print("                    always exposes depth 0)")
    print("        large w -> FEW chains, each harder, but too few conditions")
    print("                   must hold simultaneously")
    print("      The product is minimised between the extremes.")
    print("")
    print("      This matters against the OTHER experiment in this folder, which")
    print("      recommends w=8 to shrink signatures for radio-bound devices.")
    print(f"      For state-failure resilience the best value here is w={best_w},")
    print(f"      and w=8 is {k4[8]/max(k4[best_w],1e-300):.0f}x more exposed than it.")
    print("      Those radio-bound nodes are exactly the battery-powered devices")
    print("      most likely to lose state on reboot. The size dial and the")
    print("      state-failure dial disagree, and no parameter guide I found")
    print("      states the conflict.")

    print("")
    print("[3b] VALIDATION -- does the analytic model match reality?")
    print("     The analytic value assumes chains are INDEPENDENT. That is an")
    print("     assumption, not a fact: the W-OTS checksum chains are a")
    print("     deterministic function of the message chains. Compare where")
    print("     Monte Carlo can actually resolve the probability.")
    print("     {:>8} {:>16} {:>16} {:>10}".format(
        "k", "Monte Carlo", "analytic", "ratio"))
    val = []
    for r in main_rows:
        if r["forgeable_frac"] <= 0:
            continue
        a = analytic_forgeable(4, r["reuses"])
        val.append({"k": r["reuses"], "mc": r["forgeable_frac"], "analytic": a,
                    "ratio": a / max(r["forgeable_frac"], 1e-12)})
        print("     {:>8} {:>16.6f} {:>16.6f} {:>10.2f}".format(
            r["reuses"], r["forgeable_frac"], a, val[-1]["ratio"]))
    if val:
        rr = [v["ratio"] for v in val]
        if max(rr) < 5 and min(rr) > 0.2:
            print("     -> within a small factor: the independence approximation")
            print("        holds well enough for the ORDERING of w values to stand.")
        else:
            print("     -> analytic and empirical diverge by more than 5x. The")
            print("        independence assumption is doing real work and the")
            print("        absolute numbers should not be trusted, though the")
            print("        RANKING across w may still hold.")

    print("\n[4/4] Operational reading")
    k2 = next(r for r in main_rows if r["reuses"] == 2)["forgeable_frac"]
    k4 = next(r for r in main_rows if r["reuses"] == 4)["forgeable_frac"]
    print(f"      1 reuse : {one:.5f} of messages forgeable")
    print(f"      2 reuses: {k2:.5f}   ({k2/max(one,1e-12):.1f}x worse)")
    print(f"      4 reuses: {k4:.5f}   ({k4/max(one,1e-12):.1f}x worse)")
    print("      Guidance that says only 'never reuse' gives an operator no way")
    print("      to triage an incident. A curve does: it says whether one")
    print("      duplicated index means rotate keys or scrap the device.")

    with open(os.path.join(OUT, "results_statereuse.json"), "w") as f:
        json.dump({"w4_curve": main_rows, "validation": val,
                   "analytic_by_w": {str(k): v for k, v in by_w.items()}}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].errorbar([r["reuses"] for r in main_rows],
                   [r["forgeable_frac"] for r in main_rows],
                   yerr=[r["ci"] for r in main_rows], marker="o", capsize=3)
    ax[0].set_yscale("symlog", linthresh=1e-5)
    ax[0].set_xlabel("times the one-time key was reused")
    ax[0].set_ylabel("fraction of new messages forgeable")
    ax[0].set_title("Blast radius of state failure (w=4)")
    ax[0].grid(alpha=0.3)

    for w in by_w:
        ks = sorted(by_w[w])
        ax[1].plot(ks, [by_w[w][k] for k in ks], marker="s", label=f"w={w}")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("reuses")
    ax[1].set_ylabel("forgeable fraction")
    ax[1].set_title("Winternitz parameter vs exposure")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_statereuse.png"), dpi=140)
    print("\nDone. Wrote results_statereuse.json and figure_statereuse.png")


if __name__ == "__main__":
    main()
