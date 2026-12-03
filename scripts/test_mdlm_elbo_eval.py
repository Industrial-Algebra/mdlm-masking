#!/usr/bin/env python3
"""Estimator contract for scripts/mdlm_elbo_eval.py (metric B).

The published v2 numbers were produced by the CAPPED estimator (weight cap
1/t_min, t_min=0.05). These tests pin what each estimator is:

* capped   -- reproduces the v2 numbers; biased LOW; NOT an upper bound on NLL.
* unbiased -- importance-sampled (Beta(1/2,1) proposal, t = u^2); E[estimate] = NELBO >= NLL.

Pure-torch tests: no checkpoint, no lm-eval (the model import is lazy).

The Monte-Carlo tests are the ones that matter: they arbitrate between the
author's mental model and the code. An earlier draft drew the arcsine law
Beta(1/2,1/2) under a Beta(1/2,1) multiplier; the single-token test returned
exactly 4/pi and the proposal-CDF test pinned which side was wrong.

Run: TMPDIR=$PWD/target/tmp python3 -m unittest scripts.test_mdlm_elbo_eval
"""
from __future__ import annotations

import importlib.util
import math
import random
import unittest
from pathlib import Path

import torch


def _load(name):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _load("mdlm_elbo_eval")

LIN = (m.alpha_linear, m.alpha_prime_linear)
QUAD = (m.alpha_quad, m.alpha_prime_quad)
W_CAP = 20.0  # the v2 run's cap (t_min = 0.05)


def _mc_single_token(estimator, n, seed, ce=1.7):
    """K=1: CE is constant in t (no mask-pattern dependence).

    E[est] = int_0^1 multiplier(t) * P(token masked at t) * CE dt
           = CE * int_0^1 min(1/t, 20) * t dt  = 0.975 * CE   (capped)
           = CE                                          (unbiased)
    """
    rng = random.Random(seed)
    ts = [rng.random() for _ in range(n)] if estimator == "capped" else m.draw_times(n, rng)
    w = torch.tensor([m.sample_weight(*LIN, t, estimator, W_CAP) for t in ts])
    mbool = torch.tensor([[rng.random() < t] for t in ts])
    return m.nelbo_per_sample(torch.full((n, 1), ce), mbool, w).mean().item() / ce


class CappedEstimator(unittest.TestCase):
    def test_single_token_is_biased_low_by_the_cap(self):
        ratio = _mc_single_token("capped", 400_000, seed=0)
        # int_0^1 min(1/t, 20) * t dt = 0.025 + 0.95 = 0.975
        self.assertAlmostEqual(ratio, 0.975, delta=0.004)

    def test_single_token_is_not_an_upper_bound_on_nll(self):
        """The v2 paper labels metric B 'upper bounds' -- false under the cap."""
        ratio = _mc_single_token("capped", 400_000, seed=1)
        self.assertLess(ratio, 1.0)

    def test_respects_cap(self):
        for t in (0.0, 1e-9, 1e-4, 0.01, 0.049, 0.05, 0.051, 0.5, 0.999):
            w = m.sample_weight(*LIN, t, "capped", W_CAP)
            expected = W_CAP if t == 0.0 else min(1.0 / t, W_CAP)
            self.assertLessEqual(w, W_CAP)
            self.assertAlmostEqual(w, expected, delta=1e-9)
        for sched in (LIN, QUAD):
            self.assertEqual(m.weight(*sched, 0.0, W_CAP), W_CAP)  # t=0: capped, never inf
            self.assertEqual(m.weight(*sched, 0.0, None), float("inf"))


class UnbiasedEstimator(unittest.TestCase):
    def test_single_token_recovers_nll(self):
        ratio = _mc_single_token("unbiased", 1_000_000, seed=2)
        self.assertAlmostEqual(ratio, 1.0, delta=0.004)

    def test_draw_times_follow_the_proposal(self):
        # CDF of density 1/(2*sqrt(t)) is F(x) = sqrt(x)  (NOT the arcsine law,
        # whose CDF (2/pi)*asin(sqrt(x)) would give 1/3 at x=0.25)
        rng = random.Random(3)
        ts = m.draw_times(200_000, rng)
        for x in (0.01, 0.0625, 0.25, 0.5, 0.81):
            self.assertAlmostEqual(sum(t < x for t in ts) / len(ts), math.sqrt(x), delta=0.005)
        self.assertTrue(all(1e-12 <= t <= 1.0 for t in ts))

    def test_weights_finite_near_zero_both_schedules(self):
        for sched in (LIN, QUAD):
            for t in (1e-12, 1e-9, 1e-6, 1e-3, 0.5, 1.0 - 1e-9):
                w = m.sample_weight(*sched, t, "unbiased", W_CAP)
                self.assertTrue(math.isfinite(w), f"{sched[0].__name__} t={t}: {w}")
                self.assertGreater(w, 0.0)

    def test_uncapped_weight_formula(self):
        # w(t) = -alpha'(t) / (1 - alpha(t))
        for t in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(m.weight(*LIN, t, None), 1.0 / t, delta=1e-12)
            self.assertAlmostEqual(m.weight(*QUAD, t, None), 2 * (1 - t) / (1 - (1 - t) ** 2), delta=1e-12)

    def test_importance_multiplier_is_weight_over_proposal(self):
        for t in (0.01, 0.3, 0.7):
            q = 1.0 / (2 * math.sqrt(t))
            self.assertAlmostEqual(m.sample_weight(*LIN, t, "unbiased", W_CAP), (1.0 / t) / q, delta=1e-12)


class MultiTokenAgainstQuadrature(unittest.TestCase):
    """K=3 with CE depending on the WHOLE mask pattern (the realistic case)."""

    K = 3

    def _ce(self, pattern):
        # more tokens masked -> less context -> harder
        return [3.0 + 0.5 * sum(pattern) if b else 0.0 for b in pattern]

    def _exact(self, wf, n=20_000):
        """int_0^1 wf(t) * E_M[ce_sum | t] dt, expectation over all 2^K patterns."""
        tot = 0.0
        for i in range(n):
            t = (i + 0.5) / n
            e = 0.0
            for p in range(2 ** self.K):
                pat = [(p >> k) & 1 for k in range(self.K)]
                pr = math.prod(t if b else 1 - t for b in pat)
                e += pr * sum(self._ce(pat))
            tot += wf(t) * e
        return tot / n

    def _mc(self, estimator, n, seed):
        rng = random.Random(seed)
        ts = [rng.random() for _ in range(n)] if estimator == "capped" else m.draw_times(n, rng)
        w = torch.tensor([m.sample_weight(*LIN, t, estimator, W_CAP) for t in ts])
        mbool = torch.tensor([[rng.random() < t for _ in range(self.K)] for t in ts])
        ce = torch.tensor([self._ce([bool(b) for b in row]) for row in mbool])
        return m.nelbo_per_sample(ce, mbool, w).mean().item()

    def test_unbiased_matches_quadrature(self):
        exact = self._exact(lambda t: m.weight(*LIN, t, None))
        self.assertAlmostEqual(self._mc("unbiased", 400_000, seed=4) / exact, 1.0, delta=0.01)

    def test_capped_matches_its_own_biased_target_and_sits_below(self):
        exact_uncapped = self._exact(lambda t: m.weight(*LIN, t, None))
        exact_capped = self._exact(lambda t: m.weight(*LIN, t, W_CAP))
        mc = self._mc("capped", 400_000, seed=5)
        self.assertAlmostEqual(mc / exact_capped, 1.0, delta=0.01)
        self.assertLess(exact_capped, exact_uncapped)
        self.assertLess(mc, exact_uncapped)


class NelboPerSample(unittest.TestCase):
    def test_unmasked_positions_carry_zero(self):
        ce = torch.tensor([[5.0, 7.0, 9.0]])
        mbool = torch.tensor([[True, False, True]])
        out = m.nelbo_per_sample(ce, mbool, torch.tensor([2.0]))
        self.assertEqual(out.tolist(), [28.0])  # 2 * (5 + 9); the 7 is unmasked


if __name__ == "__main__":
    unittest.main()
