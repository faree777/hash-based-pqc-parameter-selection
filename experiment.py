"""
Parameter Selection for Hash-Based Post-Quantum Signatures
on Bandwidth-Constrained Devices

WHY HASH-BASED SIGNATURES
-------------------------
Their security rests only on the hash function, so they are post-quantum secure
under minimal assumptions (no lattices, no number theory). That makes them the
conservative PQC choice -- and NIST standardised SPHINCS+ on exactly this basis.
Their weakness is SIZE, which is precisely the problem on constrained devices.

IMPLEMENTED FROM SCRATCH (hashlib only, no crypto library)
----------------------------------------------------------
  1. Lamport one-time signatures
  2. Winternitz OTS (W-OTS) with tunable parameter w
  3. Merkle tree (XMSS-style) turning an OTS into a MANY-time signature

CONTRIBUTION
------------
The Winternitz parameter w trades signature SIZE against hash COMPUTATION. Every
treatment states this qualitatively. This measures the real curve and derives a
selection rule under an explicit device cost model, where transmitting a byte
over a radio costs far more energy than hashing one.

The result is counterintuitive for anyone optimising for CPU alone.

Runtime ~60 s, CPU, no download, no dependencies beyond numpy/matplotlib.
"""

import hashlib
import json
import os
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(5)
N = 32  # 256-bit hash


HASH_COUNT = {"n": 0}
BLOCK_COUNT = {"n": 0}      # SHA-256 compression-function invocations


def H(b):
    """SHA-256, instrumented.

    Wall-clock timings here are Python timings: the interpreter inflates them by
    a large constant that does NOT carry to a C implementation on an MCU. Hash
    INVOCATIONS do carry -- they are a property of the algorithm, not of the
    language. Counting them makes the parameter-selection rule portable.
    """
    HASH_COUNT["n"] += 1
    # SHA-256 pads to a multiple of 64 bytes with a mandatory 9-byte tail, so
    # the true cost unit is COMPRESSION BLOCKS, not calls. Counting calls
    # treats a 32-byte and a 200-byte hash as equal; they are not.
    BLOCK_COUNT["n"] += (len(b) + 9 + 63) // 64
    return hashlib.sha256(b).digest()


def count_hashes(fn, *a, **kw):
    before = HASH_COUNT["n"]
    out = fn(*a, **kw)
    return out, HASH_COUNT["n"] - before


def rand(nbytes=N):
    return bytes(RNG.integers(0, 256, nbytes, dtype=np.uint8).tolist())


# ---------------------------------------------------------------------------
# Lamport one-time signature
# ---------------------------------------------------------------------------
class Lamport:
    name = "Lamport"

    def keygen(self):
        sk = [(rand(), rand()) for _ in range(256)]
        pk = [(H(a), H(b)) for a, b in sk]
        return sk, pk

    def sign(self, msg, sk):
        d = H(msg)
        bits = "".join(f"{byte:08b}" for byte in d)
        return [sk[i][int(bit)] for i, bit in enumerate(bits)]

    def verify(self, msg, sig, pk):
        d = H(msg)
        bits = "".join(f"{byte:08b}" for byte in d)
        return all(H(sig[i]) == pk[i][int(bit)] for i, bit in enumerate(bits))

    def sig_bytes(self, sig):
        return sum(len(s) for s in sig)

    def pk_bytes(self, pk):
        return sum(len(a) + len(b) for a, b in pk)


# ---------------------------------------------------------------------------
# Winternitz OTS with parameter w (chain length 2^w)
# ---------------------------------------------------------------------------
class WOTS:
    def __init__(self, w=4):
        self.w = w
        self.chain = 1 << w                       # values per chain
        self.l1 = (256 + w - 1) // w              # message chains
        cs_max = self.l1 * (self.chain - 1)
        self.l2 = max(1, (cs_max.bit_length() + w - 1) // w)   # checksum chains
        self.l = self.l1 + self.l2
        self.name = f"W-OTS(w={w})"

    def _chain(self, x, n):
        for _ in range(n):
            x = H(x)
        return x

    def _digits(self, msg):
        d = H(msg)
        bits = "".join(f"{byte:08b}" for byte in d)
        ds = [int(bits[i:i + self.w], 2) for i in range(0, len(bits), self.w)]
        ds = ds[:self.l1]
        cs = sum(self.chain - 1 - x for x in ds)
        cb = bin(cs)[2:].zfill(self.l2 * self.w)[-self.l2 * self.w:]
        ds += [int(cb[i:i + self.w], 2) for i in range(0, len(cb), self.w)]
        return ds

    def keygen(self):
        sk = [rand() for _ in range(self.l)]
        pk = [self._chain(s, self.chain - 1) for s in sk]
        return sk, pk

    def sign(self, msg, sk):
        return [self._chain(sk[i], d) for i, d in enumerate(self._digits(msg))]

    def verify(self, msg, sig, pk):
        ds = self._digits(msg)
        return all(self._chain(sig[i], self.chain - 1 - d) == pk[i]
                   for i, d in enumerate(ds))

    def sig_bytes(self, sig):
        return sum(len(s) for s in sig)

    def pk_bytes(self, pk):
        return sum(len(p) for p in pk)


# ---------------------------------------------------------------------------
# Merkle tree: many-time signatures from an OTS
# ---------------------------------------------------------------------------
class Merkle:
    def __init__(self, ots, height=6):
        self.ots = ots
        self.h = height
        self.n = 1 << height
        self.name = f"Merkle(h={height}) over {ots.name}"

    def keygen(self):
        self.keys = [self.ots.keygen() for _ in range(self.n)]
        leaves = [H(b"".join(pk)) for _, pk in self.keys]
        self.tree = [leaves]
        cur = leaves
        while len(cur) > 1:
            cur = [H(cur[i] + cur[i + 1]) for i in range(0, len(cur), 2)]
            self.tree.append(cur)
        return self.tree[-1][0]

    def auth_path(self, idx):
        path, i = [], idx
        for lvl in range(self.h):
            sib = i ^ 1
            path.append(self.tree[lvl][sib])
            i //= 2
        return path

    def sign(self, msg, idx):
        sk, pk = self.keys[idx]
        return {"idx": idx, "ots": self.ots.sign(msg, sk), "pk": pk,
                "path": self.auth_path(idx)}

    def verify(self, msg, sig, root):
        if not self.ots.verify(msg, sig["ots"], sig["pk"]):
            return False
        node = H(b"".join(sig["pk"]))
        i = sig["idx"]
        for sib in sig["path"]:
            node = H(node + sib) if i % 2 == 0 else H(sib + node)
            i //= 2
        return node == root

    def sig_bytes(self, sig):
        return (self.ots.sig_bytes(sig["ots"]) + self.ots.pk_bytes(sig["pk"])
                + sum(len(p) for p in sig["path"]) + 4)


def bench(scheme, trials=40):
    msgs = [rand(64) for _ in range(trials)]
    t = time.perf_counter()
    (sk, pk), h_kg = count_hashes(scheme.keygen)
    t_kg = (time.perf_counter() - t)

    t = time.perf_counter()
    h0, b0 = HASH_COUNT["n"], BLOCK_COUNT["n"]
    sigs = [scheme.sign(m, sk) for m in msgs]
    h_sg = (HASH_COUNT["n"] - h0) / trials
    b_sg = (BLOCK_COUNT["n"] - b0) / trials
    t_sg = (time.perf_counter() - t) / trials

    t = time.perf_counter()
    h0 = HASH_COUNT["n"]
    ok = all(scheme.verify(m, s, pk) for m, s in zip(msgs, sigs))
    h_vf = (HASH_COUNT["n"] - h0) / trials
    t_vf = (time.perf_counter() - t) / trials

    return {"scheme": scheme.name, "keygen_s": t_kg, "sign_s": t_sg,
            "verify_s": t_vf, "sig_bytes": scheme.sig_bytes(sigs[0]),
            "pk_bytes": scheme.pk_bytes(pk), "correct": ok,
            "hashes_keygen": h_kg, "hashes_sign": h_sg, "hashes_verify": h_vf,
            "blocks_sign": b_sg}


# ---------------------------------------------------------------------------
# Device cost model: radio energy per byte vs CPU energy per hash
# ---------------------------------------------------------------------------
def device_cost(sig_bytes, sign_time_s, nJ_per_byte_tx, nJ_per_us_cpu):
    """Total energy (nJ) to produce and transmit one signature."""
    return sig_bytes * nJ_per_byte_tx + (sign_time_s * 1e6) * nJ_per_us_cpu


def crossover_ratio_hashes(r_small_w, r_large_w):
    """
    PORTABLE crossover, in implementation-independent units.

        E(w) = bytes(w) * E_tx + hashes(w) * E_hash

    Break-even when

        rho = E_tx / E_hash = [hashes(large) - hashes(small)]
                              / [bytes(small) - bytes(large)]

    rho is "energy to transmit one byte, in units of one hash computation".
    Both sides are counted, not timed, so the rule transfers to any platform:
    measure your own device's rho once and the choice follows exactly.
    """
    d_bytes = r_small_w["sig_bytes"] - r_large_w["sig_bytes"]
    d_hash = r_large_w["hashes_sign"] - r_small_w["hashes_sign"]
    if d_bytes <= 0:
        return float("inf")
    return float(d_hash / d_bytes)


def crossover_ratio(r_small_w, r_large_w):
    """
    CONSTANT-FREE crossover.

    Total energy  E(w) = bytes(w) * TX + time_us(w) * CPU
    Two parameter choices break even when

        TX / CPU  =  (time_us(large) - time_us(small)) / (bytes(small) - bytes(large))

    so the optimal w depends ONLY on the RATIO of radio cost per byte to CPU cost
    per microsecond -- not on either absolute constant. This removes the
    dependence on the representative energy figures used above: whatever a real
    device's constants are, the decision rule is a single threshold on r.

    Returns r* in (nJ per byte) / (nJ per microsecond).
    """
    d_bytes = r_small_w["sig_bytes"] - r_large_w["sig_bytes"]      # >0: larger w is smaller
    d_time = (r_large_w["sign_s"] - r_small_w["sign_s"]) * 1e6     # us, >0: larger w slower
    if d_bytes <= 0:
        return float("inf")
    return float(d_time / d_bytes)


def main():
    print("=" * 78)
    print("Hash-Based Post-Quantum Signatures: parameter selection for IoT")
    print("=" * 78)

    print("\n[1/3] Correctness + raw benchmark of each scheme ...")
    rows = [bench(Lamport())]
    for w in [1, 2, 4, 8]:
        rows.append(bench(WOTS(w)))
    print("\n      {:>14} {:>10} {:>11} {:>11} {:>9}".format(
        "scheme", "sig bytes", "sign (ms)", "verify (ms)", "valid"))
    for r in rows:
        print("      {:>14} {:>10,} {:>11.3f} {:>11.3f} {:>9}".format(
            r["scheme"], r["sig_bytes"], r["sign_s"] * 1e3,
            r["verify_s"] * 1e3, str(r["correct"])))

    print("\n[2/3] Winternitz w: the size/computation trade-off ...")
    wrows = [r for r in rows if r["scheme"].startswith("W-OTS")]
    base = wrows[0]
    print("      {:>8} {:>11} {:>13} {:>13}".format(
        "w", "sig bytes", "vs w=1 size", "vs w=1 time"))
    for r in wrows:
        w = r["scheme"].split("=")[1].rstrip(")")
        print("      {:>8} {:>11,} {:>12.2f}x {:>12.2f}x".format(
            w, r["sig_bytes"], r["sig_bytes"] / base["sig_bytes"],
            r["sign_s"] / base["sign_s"]))

    print("\n[3/3] Which w wins under a real device energy model? ...")
    # Representative figures: a BLE/LoRa radio costs far more per byte than the
    # MCU costs per microsecond of hashing.
    profiles = {
        "LoRa (long range, costly radio)": (1500.0, 0.5),
        "BLE (short range)":               (120.0, 0.5),
        "Wired / cheap link":              (2.0, 0.5),
    }
    energy = {}
    for pname, (tx, cpu) in profiles.items():
        print(f"\n      --- {pname} ---")
        print("      {:>8} {:>16} {:>14}".format("w", "energy (nJ)", "relative"))
        es = []
        for r in wrows:
            e = device_cost(r["sig_bytes"], r["sign_s"], tx, cpu)
            es.append((r["scheme"], e))
        best = min(e for _, e in es)
        for (nm, e) in es:
            w = nm.split("=")[1].rstrip(")")
            mark = "  <-- optimal" if abs(e - best) < 1e-9 else ""
            print("      {:>8} {:>16,.0f} {:>13.2f}x{}".format(w, e, e / best, mark))
        energy[pname] = {nm: e for nm, e in es}

    print("")
    print("      CONSTANT-FREE crossover analysis")
    print("      Optimal w depends only on r = (nJ per byte TX) / (nJ per us CPU).")
    print("      {:>16} {:>16} {:>34}".format("comparison", "r* threshold", "rule"))
    cross = {}
    for i in range(len(wrows) - 1):
        a, b = wrows[i], wrows[i + 1]
        r = crossover_ratio(a, b)
        wa = a["scheme"].split("=")[1].rstrip(")")
        wb = b["scheme"].split("=")[1].rstrip(")")
        cross["w%s->w%s" % (wa, wb)] = r
        print("      {:>16} {:>16.1f} {:>34}".format("w=%s vs w=%s" % (wa, wb), r, "prefer w=%s when r > %.1f" % (wb, r)))
    print("")
    print("      PORTABLE crossover (hash counts, not Python timings)")
    print("      {:>16} {:>14} {:>16} {:>14}".format(
        "scheme", "sig bytes", "hashes/sign", "rho* vs prev"))
    cross_h = {}
    prev = None
    for r in wrows:
        w = r["scheme"].split("=")[1].rstrip(")")
        if prev is None:
            print("      {:>16} {:>14,} {:>16,.0f} {:>14}".format(
                "w=" + w, r["sig_bytes"], r["hashes_sign"], "-"))
        else:
            rho = crossover_ratio_hashes(prev, r)
            pw = prev["scheme"].split("=")[1].rstrip(")")
            cross_h["w%s->w%s" % (pw, w)] = rho
            print("      {:>16} {:>14,} {:>16,.0f} {:>14.3f}".format(
                "w=" + w, r["sig_bytes"], r["hashes_sign"], rho))
        prev = r
    print("")
    print("      Same rule in COMPRESSION BLOCKS (the true cost unit):")
    print("      {:>16} {:>16} {:>18}".format("scheme", "blocks/sign", "rho* vs prev (blk)"))
    cross_b = {}
    prevb = None
    for r in wrows:
        w = r["scheme"].split("=")[1].rstrip(")")
        if prevb is None:
            print("      {:>16} {:>16,.0f} {:>18}".format("w=" + w, r["blocks_sign"], "-"))
        else:
            db = r["blocks_sign"] - prevb["blocks_sign"]
            dby = prevb["sig_bytes"] - r["sig_bytes"]
            rho_b = float(db / dby) if dby > 0 else float("inf")
            pw = prevb["scheme"].split("=")[1].rstrip(")")
            cross_b["w%s->w%s" % (pw, w)] = rho_b
            print("      {:>16} {:>16,.0f} {:>18.3f}".format("w=" + w, r["blocks_sign"], rho_b))
        prevb = r
    print("      rho* = energy per transmitted byte, in units of ONE hash.")
    print("      A device exceeding rho* should use the larger w. Measure rho")
    print("      once on your hardware; no re-benchmarking of the scheme needed.")

    print("")
    print("      Where real link types fall:")
    for pname, (tx, cpu) in profiles.items():
        r = tx / cpu
        best_w = 1
        for key, thr in cross.items():
            if r > thr:
                best_w = int(key.split("->w")[1])
        print("      {:>34}  r = {:>8.1f}  ->  optimal w = {}".format(pname, r, best_w))
    print("      A device needs its OWN r measured once; the rule is then exact.")
    print("")
    print("\n      Many-time signatures via Merkle tree (height 6 = 64 signatures)")
    mt = Merkle(WOTS(4), height=6)
    t = time.perf_counter()
    root = mt.keygen()
    t_kg = time.perf_counter() - t
    msg = rand(64)
    sig = mt.sign(msg, 7)
    ok = mt.verify(msg, sig, root)
    print(f"      keygen {t_kg:.2f}s   signature {mt.sig_bytes(sig):,} bytes   "
          f"verifies: {ok}")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"schemes": rows, "energy_by_profile": energy, "crossover_ratios": cross, "crossover_ratios_hashes": cross_h, "crossover_ratios_blocks": cross_b,
                   "merkle": {"keygen_s": t_kg, "sig_bytes": mt.sig_bytes(sig),
                              "valid": ok}}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ws = [int(r["scheme"].split("=")[1].rstrip(")")) for r in wrows]
    ax[0].plot(ws, [r["sig_bytes"] for r in wrows], marker="o", label="signature bytes")
    ax2 = ax[0].twinx()
    ax2.plot(ws, [r["sign_s"] * 1e3 for r in wrows], marker="s", color="tab:red",
             label="sign ms")
    ax[0].set_xlabel("Winternitz parameter w")
    ax[0].set_ylabel("signature size (bytes)")
    ax2.set_ylabel("sign time (ms)")
    ax[0].set_title("Size falls, computation rises")
    ax[0].grid(alpha=0.3)

    for pname in energy:
        ax[1].plot(ws, [energy[pname][r["scheme"]] for r in wrows],
                   marker="o", label=pname)
    ax[1].set_xlabel("Winternitz parameter w")
    ax[1].set_ylabel("energy per signature (nJ)")
    ax[1].set_yscale("log")
    ax[1].set_title("Optimal w depends on the radio")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_pqc.png"), dpi=140)
    print("\nDone. Wrote results.json and figure_pqc.png")


if __name__ == "__main__":
    main()
