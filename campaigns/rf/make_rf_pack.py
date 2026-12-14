"""Synthetic RF IQ packs for the RF rounds (campaigns/rf/ROUNDS.md), in the core "fields" layout.

Why synthetic: every coordinate is then known EXACTLY (symbol timing, carrier offset, SNR,
modulation), so "is the coordinate real" is settled by construction rather than assumed -- the
weakness of the DNA round, whose reading frame had to be inferred.

Signal model, per record:
  random bits -> one of {BPSK, QPSK, 8PSK, 16QAM}, unit average power
  -> upsampled by SPS with a RAISED-COSINE pulse (rolloff 0.35): the received signal AFTER
     matched filtering, so samples at symbol centres are ISI-free constellation points and
     samples between them are not. That difference is what gives ABSOLUTE symbol phase content.
  -> random integer timing offset tau in [0, SPS), uniform random carrier phase,
     optional carrier frequency offset, AWGN at a per-record SNR.
  -> power-normalised per record, I and Q each quantised to 16 uniform levels on [-CLIP, CLIP]:
     token = 16 * qI + qQ, vocab 256, plus EOT = 256 (never emitted inside a record).

Fields written (per token, width 1):
  sym_phase  (n - tau) mod SPS, int8. 0 = a symbol centre. The ABSOLUTE timing phase; the token
             index mod SPS carries only the RELATIVE phase, because tau is random per record.
  snr_q      per-record SNR in whole dB, int8 (constant within a record).
  cfo_q      per-record CFO in cycles/sample * 1e4, rounded, int16 (0 when cfo_max == 0).
  mod        modulation index, int8.
  With --cfo-max > 0, two more (float32):
  cfo_turn       CFO_PERIOD * ((cfo * n) mod 1): the carrier offset's accumulated phase, so a
                 rotary plane at period CFO_PERIOD over it rotates attention by EXACTLY the
                 physical offset rotation 2*pi*cfo*(m - n) between two samples.
  cfo_turn_wrong the same ramp at ANOTHER record's cfo (a fixed derangement of records): same
                 geometry, same marginals, wrong physics -- the twin for cfo_turn.
  cfo_q_wrong, snr_q_wrong   the per-record constants of that same other record: twins for
                 the embedding arms (a within-record shuffle of a constant is the identity).

Deterministic: one numpy Generator seeded from --seed, records generated in order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

MODS = ("bpsk", "qpsk", "8psk", "16qam")
LEVELS = 16
CLIP = 1.6          # ~2.3 sd per component at unit complex power
EOT = LEVELS * LEVELS
CFO_PERIOD = 64.0


def constellation(name: str) -> np.ndarray:
    if name == "bpsk":
        c = np.array([1, -1], dtype=complex)
    elif name == "qpsk":
        c = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    elif name == "8psk":
        c = np.exp(1j * np.pi / 4 * np.arange(8))
    else:
        a = np.array([-3, -1, 1, 3])
        c = (a[:, None] + 1j * a[None, :]).ravel()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


def raised_cosine(sps: int, span: int, beta: float) -> np.ndarray:
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.sinc(t)
    den = 1 - (2 * beta * t) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(np.abs(den) < 1e-8, np.pi / 4 * np.sinc(1 / (2 * beta)), h * np.cos(np.pi * beta * t) / den)
    return h


def make_record(rng, sps, n, span, h, snr_lo, snr_hi, cfo_max, pre=0, derotate=False):
    """pre > 0: also receive `pre` samples BEFORE the token window (a preamble the model never
    sees), unquantised, and return a timing estimate from them as a 6th value. pre = 0 draws the
    same random numbers in the same order as before this option existed."""
    assert pre % sps == 0
    mod = int(rng.integers(len(MODS)))
    c = constellation(MODS[mod])
    n_sym = (n + pre) // sps + 2 * span + 2
    sym = c[rng.integers(len(c), size=n_sym)]
    up = np.zeros(n_sym * sps, dtype=complex)
    up[::sps] = sym
    x = np.convolve(up, h)                     # symbol k peaks at k*sps + span*sps
    tau = int(rng.integers(sps))
    start = span * sps + (span + 1) * sps - tau    # window index 0 is tau samples before a peak
    x = x[start:start + n + pre]               # peaks at window n where (n - tau) % sps == 0
    # (with pre > 0 the token window is the LAST n samples; pre % sps == 0 keeps the alignment)
    snr_db = int(rng.integers(snr_lo, snr_hi + 1))
    cfo = float(rng.uniform(-cfo_max, cfo_max)) if cfo_max > 0 else 0.0
    cfo_q = int(round(cfo * 1e4))
    cfo = cfo_q / 1e4                          # the field IS the truth, not a rounding of it
    m = n + pre
    k = np.arange(m)
    x = x * np.exp(1j * (2 * np.pi * cfo * k + rng.uniform(0, 2 * np.pi)))
    p_sig = np.mean(np.abs(x) ** 2)
    noise = np.sqrt(p_sig / 10 ** (snr_db / 10) / 2) * (rng.standard_normal(m) + 1j * rng.standard_normal(m))
    y = x + noise
    est_pre = None
    if pre:
        yp, y, k = y[:pre], y[pre:], np.arange(n)
        S = np.sum(np.abs(yp) ** 2 * np.exp(-2j * np.pi * np.arange(pre) / sps))
        tau_hat = int(np.round(-np.angle(S) * sps / (2 * np.pi))) % sps
        est_pre = ((k - tau_hat) % sps).astype(np.int8)
    if derotate:                               # receiver removes the KNOWN offset; no new draws
        y = y * np.exp(-2j * np.pi * cfo * k)
    y = y / np.sqrt(np.mean(np.abs(y) ** 2))
    q = lambda v: np.clip(np.floor((v + CLIP) / (2 * CLIP) * LEVELS), 0, LEVELS - 1).astype(np.int16)
    tok = (LEVELS * q(y.real) + q(y.imag)).astype(np.int16)
    phase = ((k - tau) % sps).astype(np.int8)
    if pre:
        return tok, phase, snr_db, cfo_q, mod, est_pre
    return tok, phase, snr_db, cfo_q, mod


def estimate_phase_causal(tok: np.ndarray, sps: int) -> np.ndarray:
    """What a receiver would know about symbol timing at each sample, from the PAST only.

    Oerder-Meyr square-law timing recovery, run as a growing window: for sample m, the
    estimate uses tokens 0..m-1 (dequantised to their bin centres, exactly what the model sees),
    S(m) = sum_{k<m} |y_k|^2 exp(-j 2 pi k / sps), tau_hat = (-arg S(m)) * sps / (2 pi), rounded.
    The signal's power peaks at symbol centres (k = tau mod sps), so arg S -> -2 pi tau / sps.
    Returns (m - tau_hat) mod sps as int8, -1 at m = 0 where nothing has been seen (the core
    field reader turns -1 into "absent"). Under the field reader's shift of 1, position t carries
    sample t+1's value, which uses samples <= t: no lookahead.
    """
    centre = (np.arange(LEVELS) + 0.5) / LEVELS * 2 * CLIP - CLIP
    y = centre[tok // LEVELS] + 1j * centre[tok % LEVELS]
    k = np.arange(len(tok))
    S = np.concatenate([[0], np.cumsum(np.abs(y) ** 2 * np.exp(-2j * np.pi * k / sps))[:-1]])
    tau_hat = np.round(-np.angle(S) * sps / (2 * np.pi)).astype(np.int64) % sps
    est = ((k - tau_hat) % sps).astype(np.int8)
    est[0] = -1
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sps", type=int, default=8)
    ap.add_argument("--len", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--snr", type=int, nargs=2, default=(5, 20))
    ap.add_argument("--cfo-max", type=float, default=0.0, help="cycles/sample")
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--span", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimate", action="store_true",
                    help="also write sym_phase_est, a causal Oerder-Meyr estimate of sym_phase")
    ap.add_argument("--preamble", type=int, default=0,
                    help="samples received before each record, never tokenised; writes "
                         "sym_phase_pre, an Oerder-Meyr estimate of sym_phase from them alone")
    ap.add_argument("--derotate", action="store_true",
                    help="remove the known carrier offset from the samples before quantising "
                         "(same random draws as without it, so records match sample for sample)")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "meta.json")):
        raise SystemExit(f"{a.out} already holds a pack; refusing to overwrite a content-addressed corpus")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    h = raised_cosine(a.sps, a.span, a.beta)
    N = a.n_train + a.n_val + a.n_test
    tok = np.empty(N * a.len, np.int16); ph = np.empty(N * a.len, np.int8)
    snr = np.empty(N * a.len, np.int8); cfo = np.empty(N * a.len, np.int16); md = np.empty(N * a.len, np.int8)
    pre_est = np.empty(N * a.len, np.int8) if a.preamble else None
    for r in range(N):
        out = make_record(rng, a.sps, a.len, a.span, h, a.snr[0], a.snr[1], a.cfo_max, a.preamble, a.derotate)
        sl = slice(r * a.len, (r + 1) * a.len)
        tok[sl], ph[sl], snr[sl], cfo[sl], md[sl] = out[:5]
        if a.preamble:
            pre_est[sl] = out[5]
    np.save(os.path.join(a.out, "tokens.npy"), tok)
    np.save(os.path.join(a.out, "tok_off.npy"), np.arange(0, (N + 1) * a.len, a.len, dtype=np.int64))
    fields = {"sym_phase": ph, "snr_q": snr, "cfo_q": cfo, "mod": md}
    if a.preamble:
        fields["sym_phase_pre"] = pre_est
    if a.estimate:
        fields["sym_phase_est"] = np.concatenate(
            [estimate_phase_causal(tok[r * a.len:(r + 1) * a.len], a.sps) for r in range(N)])
    if a.cfo_max > 0:
        rec_cfo = cfo[:: a.len].astype(np.float64) / 1e4
        perm = np.random.default_rng(a.seed + 1).permutation(N)
        while np.any(perm == np.arange(N)):                 # a derangement: nobody keeps its own
            fix = perm == np.arange(N)
            perm[fix] = np.roll(perm[fix], 1) if fix.sum() > 1 else (perm[fix] + 1) % N
        k = np.arange(a.len)
        ramp = lambda c: (CFO_PERIOD * np.mod(np.outer(c, k), 1.0)).astype(np.float32).ravel()
        fields["cfo_turn"] = ramp(rec_cfo)
        fields["cfo_turn_wrong"] = ramp(rec_cfo[perm])
        # Per-record constants cannot be shuffled WITHIN a record (that is the identity), so their
        # twins take another record's value under the same derangement.
        fields["cfo_q_wrong"] = np.repeat(cfo[:: a.len][perm], a.len).astype(np.int16)
        fields["snr_q_wrong"] = np.repeat(snr[:: a.len][perm], a.len).astype(np.int8)
    for name, arr in fields.items():
        np.save(os.path.join(a.out, f"{name}.npy"), arr)
    gen = open(__file__, "rb").read()
    meta = {
        "render": "iq16x16", "vocab_size": EOT + 1, "eot": EOT, "block_size": a.len, "seq_len": a.len,
        "n_records": N, "n_train": a.n_train, "n_val": a.n_val, "n_test": a.n_test,
        "n_tokens": int(N * a.len),
        "fields": {k: 1 for k in fields},
        "generator": {"script": "campaigns/rf/make_rf_pack.py",
                      "sha256": hashlib.sha256(gen).hexdigest(), "args": vars(a) | {"snr": list(a.snr)}},
        "signal": {"sps": a.sps, "pulse": "raised cosine (post matched filter)", "rolloff": a.beta,
                   "mods": list(MODS), "levels": LEVELS, "clip": CLIP,
                   "token": "16*qI + qQ, per-record unit power", "cfo_period": CFO_PERIOD},
        "licence": {"spdx": "CC0-1.0", "redistributable": True, "tags": ["rf", "iq", "synthetic"],
                    "attribution": "Synthetic, generated by campaigns/rf/make_rf_pack.py"},
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({k: meta[k] for k in ("n_records", "n_tokens", "vocab_size")}))


if __name__ == "__main__":
    main()
