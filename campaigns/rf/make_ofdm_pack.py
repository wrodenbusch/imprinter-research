"""Synthetic OFDM resource-grid packs for RF round 4 (campaigns/rf/ROUNDS.md), core "fields" layout.

Why the grid and not the time-domain waveform: the question is the image round's -- a real 2-D
grid, axial rotary versus row/column tables -- and the received resource grid IS a 2-D grid:
OFDM symbol t (row) x subcarrier f (column), read raster (t-major) into the token stream.

Per record:
  grid T x F (default 8 x 32). Resource elements: guard nulls at f = 0 and f = F-1; pilots (the
  known symbol 1+0j, boosted) at (t even, f = 2 mod 4); data elsewhere, one modulation per record
  drawn from {QPSK, 16QAM}.
  Channel: L multipath taps, exponential power-delay profile, integer delays in [0, F/4).
  H[t, f] = sum_l a_l exp(j 2 pi nu_l t) exp(-j 2 pi f d_l / F): across subcarriers the channel
  is a SUM OF ROTATIONS (one per delay), across symbols each tap rotates at its Doppler nu_l.
  Y = H X + AWGN at a per-record SNR; normalised to unit power per record; I and Q each
  quantised to 16 levels on +-CLIP; token = 16 qI + qQ, EOT = 256.

Fields (per token, width 1): ofdm_t, ofdm_f (the grid coordinates), re_kind (0 data, 1 pilot,
2 null), snr_q (dB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

LEVELS = 16
CLIP = 2.0
EOT = LEVELS * LEVELS
MODS = ("qpsk", "16qam")
PILOT_BOOST = 1.5


def constellation(name):
    if name == "qpsk":
        c = np.exp(1j * (np.pi / 4 + np.pi / 2 * np.arange(4)))
    else:
        a = np.array([-3, -1, 1, 3])
        c = (a[:, None] + 1j * a[None, :]).ravel()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


def layout(T, F):
    kind = np.zeros((T, F), np.int8)
    kind[0::2, 2::4] = 1
    kind[:, 0] = 2
    kind[:, F - 1] = 2
    return kind


def make_record(rng, T, F, L, snr_lo, snr_hi, nu_max, kind):
    mod = int(rng.integers(len(MODS)))
    c = constellation(MODS[mod])
    X = c[rng.integers(len(c), size=(T, F))]
    X[kind == 1] = PILOT_BOOST
    X[kind == 2] = 0
    d = rng.integers(0, F // 4, size=L)
    p = np.exp(-np.arange(L) / 1.5)
    p /= p.sum()
    a = np.sqrt(p / 2) * (rng.standard_normal(L) + 1j * rng.standard_normal(L))
    nu = rng.uniform(-nu_max, nu_max, size=L)
    t = np.arange(T)[:, None, None]
    f = np.arange(F)[None, :, None]
    H = np.sum(a * np.exp(2j * np.pi * nu * t) * np.exp(-2j * np.pi * f * d / F), axis=2)
    Y = H * X
    snr_db = int(rng.integers(snr_lo, snr_hi + 1))
    p_sig = np.mean(np.abs(Y[kind != 2]) ** 2)
    Y = Y + np.sqrt(p_sig / 10 ** (snr_db / 10) / 2) * (rng.standard_normal((T, F)) + 1j * rng.standard_normal((T, F)))
    Y = Y / np.sqrt(np.mean(np.abs(Y) ** 2))
    q = lambda v: np.clip(np.floor((v + CLIP) / (2 * CLIP) * LEVELS), 0, LEVELS - 1).astype(np.int16)
    tok = (LEVELS * q(Y.real) + q(Y.imag)).astype(np.int16).ravel()
    return tok, snr_db, mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--F", type=int, default=32)
    ap.add_argument("--taps", type=int, default=4)
    ap.add_argument("--nu-max", type=float, default=0.02, help="Doppler, cycles per OFDM symbol")
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--snr", type=int, nargs=2, default=(5, 25))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "meta.json")):
        raise SystemExit(f"{a.out} already holds a pack; refusing to overwrite a content-addressed corpus")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    T, F = a.T, a.F
    n = T * F
    N = a.n_train + a.n_val + a.n_test
    kind = layout(T, F)
    tok = np.empty(N * n, np.int16)
    snr = np.empty(N * n, np.int8)
    md = np.empty(N * n, np.int8)
    for r in range(N):
        t, s, m = make_record(rng, T, F, a.taps, a.snr[0], a.snr[1], a.nu_max, kind)
        sl = slice(r * n, (r + 1) * n)
        tok[sl], snr[sl], md[sl] = t, s, m
    tt, ff = np.meshgrid(np.arange(T), np.arange(F), indexing="ij")
    fields = {"ofdm_t": np.tile(tt.ravel().astype(np.int8), N),
              "ofdm_f": np.tile(ff.ravel().astype(np.int8), N),
              "re_kind": np.tile(kind.ravel(), N), "snr_q": snr, "mod": md}
    np.save(os.path.join(a.out, "tokens.npy"), tok)
    np.save(os.path.join(a.out, "tok_off.npy"), np.arange(0, (N + 1) * n, n, dtype=np.int64))
    for k, v in fields.items():
        np.save(os.path.join(a.out, f"{k}.npy"), v)
    meta = {
        "render": "ofdm_grid_iq16x16", "vocab_size": EOT + 1, "eot": EOT, "block_size": n, "seq_len": n,
        "n_records": N, "n_train": a.n_train, "n_val": a.n_val, "n_test": a.n_test, "n_tokens": int(N * n),
        "fields": {k: 1 for k in fields},
        "generator": {"script": "campaigns/rf/make_ofdm_pack.py",
                      "sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                      "args": vars(a) | {"snr": list(a.snr)}},
        "signal": {"T": T, "F": F, "taps": a.taps, "nu_max": a.nu_max, "mods": list(MODS),
                   "pilots": "t even, f = 2 mod 4, 1.5+0j", "nulls": "f = 0 and f = F-1",
                   "order": "raster, t-major", "levels": LEVELS, "clip": CLIP},
        "licence": {"spdx": "CC0-1.0", "redistributable": True, "tags": ["rf", "ofdm", "synthetic"],
                    "attribution": "Synthetic, generated by campaigns/rf/make_ofdm_pack.py"},
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({k: meta[k] for k in ("n_records", "n_tokens", "vocab_size")}))


if __name__ == "__main__":
    main()
