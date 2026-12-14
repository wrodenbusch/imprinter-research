"""Synthetic antenna-array packs for RF round 5 (campaigns/rf/ROUNDS.md), core "fields" layout.

A plane wave from angle theta reaches a uniform linear array (M elements, half-wavelength
spacing). Element m sees the same baseband signal rotated by m * phi, phi = pi sin(theta): the
per-element phase difference IS a rotation, the spatial analogue of round 3's carrier offset.

Per record:
  one single-carrier signal (make_rf_pack's modulations and raised-cosine pulse, sps 4, random
  integer timing and carrier phase), theta uniform in whole degrees on [-60, 60], per-element AWGN
  at a per-record SNR. Tokens are time-major with the element fastest: token (n, m) at index
  n * M + m. Power-normalised per record, I/Q quantised to 16 levels: token = 16 qI + qQ.

Fields (per token, width 1):
  elem        element index m (antenna position: the UWB paper's additive coordinate)
  angle_q     theta in whole degrees (per record)
  array_turn  STEER_PERIOD * ((m sin(theta) / 2) mod 1): the accumulated steering phase, so ONE
              rotary plane at period STEER_PERIOD rotates attention between elements m and m' by
              exactly the physical phase difference (m - m') phi
  array_turn_wrong, angle_q_wrong   the same, for ANOTHER record's angle (a fixed derangement)
  snr_q
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_rf_pack import CLIP, EOT, LEVELS, MODS, constellation, raised_cosine  # noqa: E402

STEER_PERIOD = 64.0


def make_record(rng, M, n_t, sps, span, h, snr_lo, snr_hi):
    mod = int(rng.integers(len(MODS)))
    c = constellation(MODS[mod])
    n_sym = n_t // sps + 2 * span + 2
    up = np.zeros(n_sym * sps, dtype=complex)
    up[::sps] = c[rng.integers(len(c), size=n_sym)]
    x = np.convolve(up, h)
    tau = int(rng.integers(sps))
    start = span * sps + (span + 1) * sps - tau
    s = x[start:start + n_t] * np.exp(1j * rng.uniform(0, 2 * np.pi))
    theta = int(rng.integers(-60, 61))
    phi = np.pi * np.sin(np.deg2rad(theta))
    m = np.arange(M)
    Y = s[:, None] * np.exp(1j * phi * m)[None, :]
    snr_db = int(rng.integers(snr_lo, snr_hi + 1))
    p = np.mean(np.abs(Y) ** 2)
    Y = Y + np.sqrt(p / 10 ** (snr_db / 10) / 2) * (rng.standard_normal(Y.shape) + 1j * rng.standard_normal(Y.shape))
    Y = Y / np.sqrt(np.mean(np.abs(Y) ** 2))
    q = lambda v: np.clip(np.floor((v + CLIP) / (2 * CLIP) * LEVELS), 0, LEVELS - 1).astype(np.int16)
    tok = (LEVELS * q(Y.real) + q(Y.imag)).astype(np.int16).ravel()
    return tok, theta, snr_db


def turn(theta_deg, M, n_t):
    m = np.arange(M)
    t = STEER_PERIOD * np.mod(m[None, :] * np.sin(np.deg2rad(theta_deg))[:, None] / 2, 1.0)
    return np.repeat(t[:, None, :], n_t, axis=1).reshape(len(theta_deg), -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--n-t", type=int, default=32)
    ap.add_argument("--sps", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--span", type=int, default=6)
    ap.add_argument("--n-train", type=int, default=60000)
    ap.add_argument("--n-val", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--snr", type=int, nargs=2, default=(0, 20))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "meta.json")):
        raise SystemExit(f"{a.out} already holds a pack; refusing to overwrite a content-addressed corpus")
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    h = raised_cosine(a.sps, a.span, a.beta)
    M, n_t = a.M, a.n_t
    n = M * n_t
    N = a.n_train + a.n_val + a.n_test
    tok = np.empty(N * n, np.int16)
    theta = np.empty(N, np.int16)
    snr = np.empty(N, np.int8)
    for r in range(N):
        tok[r * n:(r + 1) * n], theta[r], snr[r] = make_record(rng, M, n_t, a.sps, a.span, h, a.snr[0], a.snr[1])
    perm = np.random.default_rng(a.seed + 1).permutation(N)
    while np.any(perm == np.arange(N)):
        fix = perm == np.arange(N)
        perm[fix] = np.roll(perm[fix], 1) if fix.sum() > 1 else (perm[fix] + 1) % N
    fields = {
        "elem": np.tile(np.tile(np.arange(M, dtype=np.int8), n_t), N),
        "angle_q": np.repeat(theta.astype(np.int8), n),
        "angle_q_wrong": np.repeat(theta[perm].astype(np.int8), n),
        "array_turn": turn(theta, M, n_t).ravel(),
        "array_turn_wrong": turn(theta[perm], M, n_t).ravel(),
        "snr_q": np.repeat(snr, n),
    }
    np.save(os.path.join(a.out, "tokens.npy"), tok)
    np.save(os.path.join(a.out, "tok_off.npy"), np.arange(0, (N + 1) * n, n, dtype=np.int64))
    for k, v in fields.items():
        np.save(os.path.join(a.out, f"{k}.npy"), v)
    meta = {
        "render": "ula_iq16x16", "vocab_size": EOT + 1, "eot": EOT, "block_size": n, "seq_len": n,
        "n_records": N, "n_train": a.n_train, "n_val": a.n_val, "n_test": a.n_test, "n_tokens": int(N * n),
        "fields": {k: 1 for k in fields},
        "generator": {"script": "campaigns/rf/make_array_pack.py",
                      "sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                      "args": vars(a) | {"snr": list(a.snr)}},
        "signal": {"M": M, "n_t": n_t, "sps": a.sps, "spacing": "half wavelength",
                   "theta": "uniform whole degrees in [-60, 60]", "order": "time-major, element fastest",
                   "steer_period": STEER_PERIOD, "levels": LEVELS, "clip": CLIP},
        "licence": {"spdx": "CC0-1.0", "redistributable": True, "tags": ["rf", "array", "synthetic"],
                    "attribution": "Synthetic, generated by campaigns/rf/make_array_pack.py"},
    }
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=2, sort_keys=True)
    print(json.dumps({k: meta[k] for k in ("n_records", "n_tokens", "vocab_size")}))


if __name__ == "__main__":
    main()
