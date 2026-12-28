#!/usr/bin/env python3
"""
Published Byzantine attacks on the parameters that malicious clients submit.

An attack needs only the previous global model and the malicious clients' own honest updates. The benign
statistics are estimated from those updates, the standard partial knowledge assumption, which is strictly
weaker than full knowledge.

 ALIE Baruch et al., NeurIPS 2019: perturb the benign mean by z*sigma, sized so the
 perturbation stays inside the range a robust rule will accept.
 IPM Xie et al., UAI 2019: submit -epsilon * mean(benign), making the inner product
 between the aggregate and the true gradient negative.
 MinMax Shejwalkar & Houmansadr, NDSS 2021: maximise the perturbation subject to the malicious
 update's maximum distance to any benign update not exceeding the benign set's own
 maximum pairwise distance.
 MinSum same paper: the same search under the sum-of-squared-distances constraint.

In the simulation the malicious clients do not share their updates. Flower gives each client its own copy of
the attack object, so the buffer below holds one update. Every run of these attacks in 4_run_records/ was
made this way. One update has no spread to estimate, so at intensity 1.0 the code does the following:

 ALIE takes 10% of each value's size as sigma, so it shifts each value by 15% of its size.
 IPM submits the client's own update with the sign reversed.
 MinMax moves the update by a distance equal to its own norm.
 MinSum moves the update by the square root of its norm, about 12% of the norm in these runs.

To let the malicious clients share, collect their updates at the server and craft the attack there.
"""
from typing import List
import numpy as np


def _flat(ds):
    return np.concatenate([d.ravel() for d in ds])


def _unflat(v, ref):
    out, i = [], 0
    for r in ref:
        n = r.size
        out.append(v[i:i + n].reshape(r.shape)); i += n
    return out


class _Collusive:
    """Base: keeps up to n_malicious honest deltas and crafts from them. In the simulation it holds one."""
    name = "collusive"

    def __init__(self, attack_ratio=0.30, intensity=1.0, n_malicious=2, **kw):
        self.attack_ratio = attack_ratio; self.intensity = intensity
        self.n_malicious = max(int(n_malicious), 1)
        self._buf: List[np.ndarray] = []
        self._ref = None
        self.spoofed_metrics = {}

    def poison_data(self, images, labels):
        return images, labels

    def _craft(self, M):
        raise NotImplementedError

    def poison_parameters(self, parameters, global_params=None):
        if global_params is None or len(global_params) == 0:
            return parameters
        delta = [p - g for p, g in zip(parameters, global_params)]
        self._ref = delta
        v = _flat(delta)
        self._buf.append(v)
        if len(self._buf) > self.n_malicious:
            self._buf = self._buf[-self.n_malicious:]
        M = np.stack(self._buf) if len(self._buf) > 1 else v[None, :]
        crafted = self._craft(M)
        return [g + d for g, d in zip(global_params, _unflat(crafted, delta))]


class ALIE(_Collusive):
    """A Little Is Enough (Baruch et al., NeurIPS 2019)."""
    name = "alie"

    def _craft(self, M):
        mu = M.mean(0); sd = M.std(0) if M.shape[0] > 1 else np.abs(mu) * 0.1
        z = 1.5 * self.intensity            # standard operating range in the original paper
        return mu - z * sd


class IPM(_Collusive):
    """Inner Product Manipulation (Xie et al., UAI 2019): submit -epsilon * mean(benign)."""
    name = "ipm"

    def _craft(self, M):
        return -float(self.intensity) * M.mean(0)


class MinMax(_Collusive):
    """Shejwalkar & Houmansadr, NDSS 2021, max-distance constrained perturbation."""
    name = "min_max"
    mode = "max"

    def _craft(self, M):
        mu = M.mean(0)
        p = -(M.std(0) if M.shape[0] > 1 else np.abs(mu) + 1e-12)   # std perturbation direction
        p = p / (np.linalg.norm(p) + 1e-12)
        if M.shape[0] > 1:
            D = np.linalg.norm(M[:, None, :] - M[None, :, :], axis=-1)
            bound = D.max() if self.mode == "max" else (D ** 2).sum(1).max()
        else:
            bound = np.linalg.norm(mu)
        lo, hi = 0.0, 10.0 * (np.linalg.norm(mu) + 1e-12)
        for _ in range(20):                                          # bisection on gamma
            g = 0.5 * (lo + hi)
            cand = mu + g * p
            d = np.linalg.norm(M - cand, axis=-1)
            val = d.max() if self.mode == "max" else (d ** 2).sum()
            if val <= bound:
                lo = g
            else:
                hi = g
        return mu + lo * p


class MinSum(MinMax):
    """Same search under the sum-of-squared-distances constraint."""
    name = "min_sum"
    mode = "sum"


PUBLISHED = {"alie": ALIE, "ipm": IPM, "min_max": MinMax, "min_sum": MinSum}
