#!/usr/bin/env python3
"""Estimator contract for scripts/mdlm_elbo_eval.py (metric B).

The published v2 numbers were produced by the CAPPED estimator (weight cap
1/t_min, t_min=0.05). These tests pin what each estimator is:

* capped   -- replays the v2 EXPERIMENT (with --time-grid shared-v2 --dtype bf16; the v2
              realization also depended on bf16 kernel behaviour); biased LOW by a model-,
              schedule- and pattern-dependent amount (for the v2 cap 20: 2.500% of the NELBO
              for one token under the linear schedule, 4.836% under the quadratic; 4.92% vs
              0.083% on the single- vs fully-masked patterns of two tokens; 25% for one token
              at cap 2); NOT an upper bound; NOT schedule-invariant; NOT a common factor
              across models or schedules (no unconditional bound on the differential bias).
* unbiased -- importance-sampled (Beta(1/2,1) proposal); E[estimate] = NELBO.
              The NELBO is an upper bound on the NLL; a finite-sample ESTIMATE
              of it is not a certified bound.

Two reviewers (PR #3 r2, PR #15 r1) found the "same factor on both cells" and
"estimate is a bound" overclaims; their counterexamples are encoded here.

Pure-torch tests: no checkpoint, no lm-eval (the model import is lazy).

Run: TMPDIR=$PWD/target/tmp python3 -B -m unittest scripts.test_mdlm_elbo_eval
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

LIN = m.SCHEDULES["linear"]
QUAD = m.SCHEDULES["quad"]
W_CAP = 20.0  # the v2 run's cap (t_min = 0.05)


def _mc_single_token(estimator, n, seed, ce=1.7):
    """K=1: CE is constant in t (no mask-pattern dependence).

    E[est] = int_0^1 multiplier(t) * P(token masked at t) * CE dt
           = CE * int_0^1 min(1/t, 20) * t dt  = 0.975 * CE   (capped, linear)
           = CE                                          (unbiased)
    """
    rng = random.Random(seed)
    ts = [rng.random() for _ in range(n)] if estimator == "capped" else m.draw_times(n, rng)
    w = torch.tensor([m.sample_weight(*LIN, t, estimator, W_CAP) for t in ts])
    mbool = torch.tensor([[rng.random() < t] for t in ts])
    return m.nelbo_per_sample(torch.full((n, 1), ce), mbool, w).mean().item() / ce


def _nelbo_two_tokens(c1, c2, wf, n=400_000):
    """Per-token NELBO for K=2: CE is c1 for a token masked alone, c2 when both are.

    exact:  int_0^1 w(t) * [2 t (1-t) c1 + 2 t^2 c2] dt / 2  == (c1 + c2) / 2  (uncapped)
    """
    tot = 0.0
    for i in range(n):
        t = (i + 0.5) / n
        tot += wf(t) * 2 * t * ((1 - t) * c1 + t * c2)
    return tot / n / 2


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

    def test_bias_is_model_dependent_and_can_reverse_a_small_gap(self):
        """PR #15 r1 / PR #3 r2 counterexample: no 'same factor on both cells'.

        The cap removes about c1/40 per token (c1 = CE when a token is masked
        ALONE), which differs between models; a comparison of capped scores can
        flip a small gap even when CE grows with co-masking in both models.
        """
        g = ((2.0, 3.02), (1.0, 4.0))  # (c1, c2) for gated, uniform
        exact = [_nelbo_two_tokens(c1, c2, lambda t: m.weight(*LIN, t, None)) for c1, c2 in g]
        capped = [_nelbo_two_tokens(c1, c2, lambda t: m.weight(*LIN, t, W_CAP)) for c1, c2 in g]
        self.assertAlmostEqual(exact[0], 2.51, delta=1e-6)
        self.assertAlmostEqual(exact[1], 2.5, delta=1e-6)
        self.assertAlmostEqual(capped[0], 2.459575, delta=1e-5)
        self.assertAlmostEqual(capped[1], 2.47375, delta=1e-5)
        self.assertGreater(exact[0] - exact[1], 0.0)   # gated above uniform, uncapped
        self.assertLess(capped[0] - capped[1], 0.0)    # reversed under the cap

    def test_cap_bias_is_at_most_2_5_percent_of_nelbo(self):
        """The bound that DOES hold: bias <= 0.025 * NELBO per cell (CE growing with co-masking)."""
        for c1, c2 in ((2.0, 3.02), (1.0, 4.0), (0.5, 9.0), (7.0, 7.5)):
            exact = _nelbo_two_tokens(c1, c2, lambda t: m.weight(*LIN, t, None))
            capped = _nelbo_two_tokens(c1, c2, lambda t: m.weight(*LIN, t, W_CAP))
            self.assertLess(capped, exact)
            self.assertLessEqual((exact - capped) / exact, 0.025 + 1e-9)

    def test_not_schedule_invariant(self):
        """Under the cap the two schedules target different quantities (PR #3 r2)."""
        n = 400_000
        lin = sum(m.weight(*LIN, (i + 0.5) / n, W_CAP) * (i + 0.5) / n for i in range(n)) / n
        quad = sum(m.weight(*QUAD, (i + 0.5) / n, W_CAP) * ((i + 0.5) / n) * (2 - (i + 0.5) / n) for i in range(n)) / n
        self.assertAlmostEqual(lin, 0.975, delta=0.004)
        self.assertAlmostEqual(quad, 0.9516354296753082, delta=0.004)
        self.assertGreater(abs(lin - quad), 0.01)


class UnbiasedEstimator(unittest.TestCase):
    def test_single_token_recovers_nll(self):
        ratio = _mc_single_token("unbiased", 1_000_000, seed=2)
        self.assertAlmostEqual(ratio, 1.0, delta=0.004)

    def test_draw_times_follow_the_proposal(self):
        # CDF of density 1/(2*sqrt(t)) is F(x) = sqrt(x)  (NOT the arcsine law)
        rng = random.Random(3)
        ts = m.draw_times(200_000, rng)
        for x in (0.01, 0.0625, 0.25, 0.5, 0.81):
            self.assertAlmostEqual(sum(t < x for t in ts) / len(ts), math.sqrt(x), delta=0.005)
        self.assertTrue(all(m.MIN_T <= t <= 1.0 for t in ts))

    def test_sample_times_is_the_production_path_and_is_floored(self):
        us = [0.0, 1e-9, 1e-200, 0.5, 1.0 - 1e-16]
        self.assertEqual(m.sample_times(us, "capped"), us)
        ts = m.sample_times(us, "unbiased")
        self.assertEqual(ts[:3], [m.MIN_T, m.MIN_T, m.MIN_T])
        self.assertAlmostEqual(ts[3], 0.25, delta=1e-12)
        self.assertLessEqual(ts[4], 1.0)
        with self.assertRaises(ValueError):
            m.sample_times(us, "arcsine-mismatch")

    def test_production_endpoints_are_finite_both_schedules(self):
        """PR #15 r1: 1.0-(1.0-t) used to round to 0 below ~1e-16 -> inf -> NaN."""
        for u in (0.0, 1e-9, 1e-18, 1e-300):
            t = m.sample_times([u], "unbiased")[0]
            for sched in (LIN, QUAD):
                mp = m.mask_prob(*sched, t)
                self.assertTrue(0.0 <= mp <= 1.0, f"{u=} {sched[0].__name__} mask_prob={mp}")
                w = m.sample_weight(*sched, t, "unbiased", W_CAP)
                self.assertTrue(math.isfinite(w), f"{u=} {sched[0].__name__} weight={w}")
                # an unmasked draw must contribute exactly 0, never NaN
                val = m.nelbo_per_sample(torch.tensor([[3.0]]), torch.tensor([[False]]), torch.tensor([w]))
                self.assertEqual(val.item(), 0.0)

    def test_weights_finite_near_zero_both_schedules(self):
        for sched in (LIN, QUAD):
            for t in (1e-12, 1e-9, 1e-6, 1e-3, 0.5, 1.0 - 1e-9):
                w = m.sample_weight(*sched, t, "unbiased", W_CAP)
                self.assertTrue(math.isfinite(w), f"{sched[0].__name__} t={t}: {w}")
                self.assertGreater(w, 0.0)

    def test_one_minus_alpha_is_written_stably(self):
        for t in (1e-18, 1e-12, 0.3, 0.999999):
            self.assertAlmostEqual(m.SCHEDULES["linear"][2](t), t, delta=1e-15 + 1e-6 * t)
            self.assertAlmostEqual(m.SCHEDULES["quad"][2](t), t * (2 - t), delta=1e-15 + 1e-6 * t)

    def test_uncapped_weight_formula(self):
        # w(t) = -alpha'(t) / (1 - alpha(t))
        for t in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(m.weight(*LIN, t, None), 1.0 / t, delta=1e-12)
            self.assertAlmostEqual(m.weight(*QUAD, t, None), 2 * (1 - t) / (1 - (1 - t) ** 2), delta=1e-12)
        self.assertAlmostEqual(m.weight(*LIN, 1e-18, None) / 1e18, 1.0, delta=1e-12)

    def test_importance_multiplier_is_weight_over_proposal(self):
        for t in (0.01, 0.3, 0.7):
            q = 1.0 / (2 * math.sqrt(t))
            self.assertAlmostEqual(m.sample_weight(*LIN, t, "unbiased", W_CAP), (1.0 / t) / q, delta=1e-12)


class EstimateIsNotABound(unittest.TestCase):
    """PR #15 r1 / PR #3 r2: only the EXPECTATION equals the NELBO."""

    def test_single_unmasked_draw_yields_zero_below_the_nll(self):
        t = 0.25
        w = m.sample_weight(*LIN, t, "unbiased", W_CAP)
        est = m.nelbo_per_sample(torch.tensor([[1.7]]), torch.tensor([[False]]), torch.tensor([w]))
        self.assertEqual(est.item(), 0.0)  # true NLL is 1.7: the estimate is not a certified bound

    def test_metadata_distinguishes_estimate_from_bound(self):
        ub = m.estimator_metadata("unbiased")
        self.assertTrue(ub["estimator_unbiased_for_nelbo"])
        self.assertFalse(ub["estimate_is_a_certified_bound"])
        self.assertNotIn("upper_bound_on_nll", ub)
        self.assertIn("upper bound on the NLL", ub["objective"])
        cap = m.estimator_metadata("capped", 20.0)
        self.assertFalse(cap["estimator_unbiased_for_nelbo"])
        self.assertFalse(cap["estimate_is_a_certified_bound"])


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


class TimeGridPerExample(unittest.TestCase):
    """R3-F2: a time grid drawn once and shared by all examples contributes a common
    error that the across-example standard error cannot see (for seed 1337 the shared
    linear grid put a constant-CE unbiased estimate at 0.940 -- a -6% error reported
    as +-0.001). Grids are therefore drawn PER EXAMPLE and STRATIFIED."""

    S = 100

    def _stat(self, times, estimator, sched="linear"):
        a, ap, oma = m.SCHEDULES[sched]
        cap = 20.0 if estimator == "capped" else None
        return sum(m.sample_weight(a, ap, oma, t, estimator, cap) * m.mask_prob(a, ap, oma, t)
                   for t in times) / len(times)

    def test_per_example_grids_average_to_the_target(self):
        for est, target in (("unbiased", 1.0), ("capped", 0.975)):
            stats = [self._stat(m.example_time_grid(1337, i, self.S, est), est) for i in range(200)]
            mean = sum(stats) / len(stats)
            sd = (sum((s - mean) ** 2 for s in stats) / len(stats)) ** 0.5
            self.assertLess(abs(mean - target), 0.01, (est, mean))
            self.assertLess(sd, 0.03, (est, sd))

    def test_the_shared_unstratified_grid_was_the_problem(self):
        # the v2 construction: one unstratified grid for every example, seed 1337
        rng = random.Random("1337-tgrid")
        shared = m.sample_times([rng.random() for _ in range(self.S)], "unbiased")
        self.assertGreater(abs(self._stat(shared, "unbiased") - 1.0), 0.03)

    def test_grids_are_stratified_and_example_specific(self):
        g0 = m.example_time_grid(1337, 0, self.S, "unbiased")
        g1 = m.example_time_grid(1337, 1, self.S, "unbiased")
        self.assertNotEqual(g0, g1)
        # systematic in u (the strata are equal-probability in the PROPOSAL, i.e. t = u^2 is
        # Beta(1/2,1) for the unbiased map), so the even-spread check is on u = sqrt(t)
        s = sorted(x ** 0.5 for x in g0)
        gaps = [b - a for a, b in zip(s, s[1:])]
        self.assertLess(max(gaps), 3.0 / self.S)  # systematic, jittered: no big holes
        self.assertEqual(len(g0), self.S)
        # the per-example grid is reproducible from (seed, example index) alone
        self.assertEqual(g0, m.example_time_grid(1337, 0, self.S, "unbiased"))

    def test_capped_grids_are_stratified_too(self):
        g = m.example_time_grid(1337, 7, self.S, "capped")
        s = sorted(g)
        self.assertLess(max(b - a for a, b in zip(s, s[1:])), 3.0 / self.S)


class ResumablePartialResults(unittest.TestCase):
    """A 5-hour fp32 run must survive being killed: per-example results are checkpointed
    every --save-every examples and a rerun with --resume skips exactly the examples
    already done, refusing to resume from a checkpoint of a different experiment."""

    def _ckpt(self, name, weights=b"w"):
        """A minimal checkpoint directory (config + tiny weight shard) for identity tests."""
        import tempfile, os, json
        d = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"ckpt-{name}-{os.getpid()}")
        os.makedirs(d, exist_ok=True)
        json.dump({"name": name}, open(os.path.join(d, "config.json"), "w"))
        open(os.path.join(d, "model.safetensors"), "wb").write(weights)
        return d

    def _tmp(self, name):
        import tempfile, os
        d = os.environ.get("TMPDIR", "/tmp")
        return os.path.join(d, name)

    def test_roundtrip_and_resume_plan(self):
        import os
        cfg = {"samples": 100, "estimator": "unbiased", "dtype": "float32", "time_grid": "x", "seed": 1337}
        path = self._tmp("partial-test.json")
        m.write_partial(path, done=3, per_ex=[[1.0, 1, 5], [2.0, 2, 9], [3.0, 1, 4]], cfg=cfg)
        state = m.load_partial(path, cfg)
        self.assertEqual(state["done"], 3)
        self.assertEqual(state["per_example"], [[1.0, 1, 5], [2.0, 2, 9], [3.0, 1, 4]])
        start, per_ex = m.resume_plan(10, state)
        self.assertEqual((start, per_ex), (3, [[1.0, 1, 5], [2.0, 2, 9], [3.0, 1, 4]]))
        # nothing done yet / no checkpoint
        self.assertEqual(m.resume_plan(10, None), (0, []))
        # a checkpoint longer than the dataset is an error, not silently truncated
        with self.assertRaises(ValueError):
            m.resume_plan(2, state)
        os.remove(path)

    def test_refuses_to_resume_a_different_experiment(self):
        import os
        cfg = {"samples": 100, "estimator": "unbiased", "dtype": "float32", "time_grid": "x", "seed": 1337}
        path = self._tmp("partial-test2.json")
        m.write_partial(path, done=1, per_ex=[[1.0, 1, 5]], cfg=cfg)
        with self.assertRaises(ValueError):
            m.load_partial(path, dict(cfg, dtype="bf16"))
        os.remove(path)

    def test_experiment_identity_includes_checkpoint_cap_and_dataset(self):
        """R5-F3: a partial from model A must never be resumed for model B, nor for a
        different cap or a different dataset, even at the same seed/samples/dtype."""
        import os
        ids = [([1, 2, 3], 1), ([4, 5], 1), ([6], 0)]  # (token ids, n_ctx) pairs as in main()
        ckA, ckB = self._ckpt("A"), self._ckpt("B")
        base = m.experiment_identity(checkpoint=ckA, t_min=0.05, w_cap=20.0, encoded=ids,
                                     samples=100, estimator="capped", dtype="bf16", time_grid="per-example",
                                     seed=1337, schedule="linear")
        self.assertEqual(base, m.experiment_identity(ckA, 0.05, 20.0, ids, 100, "capped", "bf16", "per-example", 1337, "linear"))
        for changed in (dict(checkpoint=ckB), dict(w_cap=40.0), dict(encoded=[([1, 2, 3, 9], 1), ([4, 5], 1), ([6], 0)]),
                        dict(encoded=[([1, 2, 3], 1), ([4, 5], 1), ([6, 0], 0)])):  # same length, different content
            self.assertNotEqual(base, m.experiment_identity(changed.get("checkpoint", ckA),
                                                             changed.get("t_min", 0.05), changed.get("w_cap", 20.0),
                                                             changed.get("encoded", ids), 100, "capped", "bf16",
                                                             "per-example", 1337, "linear"))

    def test_malformed_partial_is_rejected(self):
        """R5-F6: negative progress, more records than examples done, short records, K < 1."""
        import os, json
        cfg = {"samples": 100, "estimator": "unbiased", "dtype": "float32", "time_grid": "x", "seed": 1337}
        path = self._tmp("partial-test3.json")
        good = {"done": 3, "per_example": [[1.0, 1, 5], [2.0, 2, 9]], "config": cfg}  # one K=0 example omitted: fine
        json.dump(good, open(path, "w")); self.assertEqual(m.resume_plan(10, m.load_partial(path, cfg))[0], 3)
        for bad in (dict(good, done=-1), dict(good, done=1), dict(good, per_example=[[1.0, 1], [2.0, 2, 9]]),
                    dict(good, per_example=[[1.0, 0, 5], [2.0, 2, 9]]), dict(good, per_example=[[1.0, 1, 5], [2.0, 2, -1]])):
            json.dump(bad, open(path, "w"))
            with self.assertRaises(ValueError, msg=str(bad)):
                m.resume_plan(10, m.load_partial(path, cfg))
        os.remove(path)

    def test_checkpoint_identity_is_the_weights_not_the_path(self):
        """R8-F2: replacing the weights at the same path must invalidate a stale checkpoint."""
        import tempfile, os, json
        d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
        ck = os.path.join(d, "checkpoint"); os.makedirs(ck)
        json.dump({"a": 1}, open(os.path.join(ck, "config.json"), "w"))
        open(os.path.join(ck, "model.safetensors"), "wb").write(b"weights-v1")
        f1 = m.checkpoint_fingerprint(ck)
        self.assertEqual(f1, m.checkpoint_fingerprint(ck))                       # stable
        open(os.path.join(ck, "model.safetensors"), "wb").write(b"weights-v2")   # same path, new weights
        self.assertNotEqual(f1, m.checkpoint_fingerprint(ck))
        f2 = m.checkpoint_fingerprint(ck)
        json.dump({"a": 2}, open(os.path.join(ck, "config.json"), "w"))          # config change counts too
        self.assertNotEqual(m.checkpoint_fingerprint(ck), f2)                     # R11-F4: compared with the digest immediately before
        enc = [([1, 2, 3], 1), ([4, 5], 1)]
        id1 = m.experiment_identity(ck, 0.05, 20.0, enc, 100, "u", "bf16", "per-example", 1, "linear")
        open(os.path.join(ck, "model.safetensors"), "wb").write(b"weights-v3")
        self.assertNotEqual(id1, m.experiment_identity(ck, 0.05, 20.0, enc, 100, "u", "bf16", "per-example", 1, "linear"))
        import shutil; shutil.rmtree(d)

    def test_fingerprint_includes_context_boundaries(self):
        """R6-F1: same ids, different context/continuation split -> different experiment."""
        ck = self._ckpt("C")
        a = m.experiment_identity(ck, 0.05, 20.0, [([1, 2, 3, 4], 2), ([5, 6], 1)], 100, "u", "bf16", "per-example", 1, "linear")
        b = m.experiment_identity(ck, 0.05, 20.0, [([1, 2, 3, 4], 3), ([5, 6], 1)], 100, "u", "bf16", "per-example", 1, "linear")
        self.assertNotEqual(a["dataset_sha256"], b["dataset_sha256"])

    def test_non_finite_negative_and_fractional_records_are_rejected(self):
        """R6-F4."""
        import os, json
        cfg = {"x": 1}
        path = self._tmp("partial-test4.json")
        base = {"done": 1, "per_example": [[1.0, 1, 5, 0.5]], "config": cfg}
        json.dump(base, open(path, "w")); self.assertEqual(m.resume_plan(5, m.load_partial(path, cfg))[0], 1)
        for bad in ([[float("nan"), 1, 5, 0.5]], [[float("inf"), 1, 5, 0.5]], [[-1.0, 1, 5, 0.5]],
                    [[1.0, 1.5, 5, 0.5]], [[1.0, 1, 2.5, 0.5]], [[1.0, True, 5, 0.5]], [[1.0, 1, 5, -0.5]]):
            json.dump(dict(base, per_example=bad), open(path, "w"))
            with self.assertRaises(ValueError, msg=str(bad)):
                m.resume_plan(5, m.load_partial(path, cfg))
        os.remove(path)


class MonteCarloStandardError(unittest.TestCase):
    """R6-F3: the example-cluster SE is the across-example dispersion, NOT the Monte-Carlo
    error of the estimate on this benchmark. The MC error comes from the per-example sample
    SDs and is reported separately (se_monte_carlo)."""

    def test_deterministic_estimates_have_zero_mc_error_but_nonzero_cluster_se(self):
        pairs = [(1.0, 1, 5, 0.0, 0.0), (3.0, 1, 5, 0.0, 0.0), (5.0, 1, 5, 0.0, 0.0), (7.0, 1, 5, 0.0, 0.0)]
        r, se_cluster = m.ratio_estimate_and_se(pairs)
        self.assertEqual(r, 4.0)
        self.assertAlmostEqual(se_cluster, math.sqrt(20 / 3) / 2, places=12)  # across-example dispersion
        self.assertEqual(m.ratio_mc_se(pairs, samples=100), (0.0, 0.0))

    def test_mc_se_from_sample_sds(self):
        # sd^2 = 9 and 16, samples 100: sqrt(25/100) / 4 tokens = 0.125 under either estimator
        self.assertEqual(m.ratio_mc_se([(1.0, 1, 5, 3.0, 3.0), (2.0, 3, 9, 4.0, 4.0)], 100), (0.125, 0.125))
        # 4-field records (round-6 checkpoints): conservative estimate only; design-based unavailable
        se, se_c = m.ratio_mc_se([(1.0, 1, 5, 3.0), (2.0, 3, 9, 4.0)], 100)
        self.assertTrue(math.isnan(se)); self.assertAlmostEqual(se_c, 0.125, places=12)
        # R8-F1: 3-field records carry NO spread -> unavailable is NaN, never a confident 0
        self.assertTrue(all(math.isnan(x) for x in m.ratio_mc_se([(1.0, 1, 5), (2.0, 3, 9)], 100)))
        self.assertTrue(all(math.isnan(x) for x in m.ratio_mc_se([(1.0, 1, 5), (2.0, 3, 9, 1.0, 1.0)], 100)))
        self.assertTrue(all(math.isnan(x) for x in m.ratio_mc_se([(1.0, 0, 0, 1.0)], 100)))

    def test_two_design_based_variance_estimators(self):
        """R7-F1: under the STRATIFIED per-example grid, sd^2/S is biased UP by the between-stratum
        mean differences (conservative in expectation); the successive-difference estimator for a
        systematic sample is approximately unbiased. Checked by simulation on the real grid."""
        import torch
        a, ap, oma = m.SCHEDULES["linear"]
        S, R = 100, 3000
        gen = torch.Generator().manual_seed(7)
        grids = [m.example_time_grid(1337, i, S, "unbiased") for i in range(R)]
        mp = torch.tensor([[m.mask_prob(a, ap, oma, t) for t in g] for g in grids])       # [R, S]
        w = torch.tensor([[m.sample_weight(a, ap, oma, t, "unbiased", None) for t in g] for g in grids])
        X = w * (torch.rand(R, S, generator=gen) < mp).float()                            # CE = 1, K = 1
        var_true = X.mean(dim=1).var(unbiased=True).item()
        est = [m.mc_variance_estimators(X[r].tolist()) for r in range(R)]
        v_sd2 = sum(e["var_sd2_over_s"] for e in est) / R
        v_sys = sum(e["var_successive_differences"] for e in est) / R
        self.assertLess(abs(v_sys / var_true - 1), 0.10, (v_sys, var_true))
        self.assertGreater(v_sd2 / var_true, 1.05, (v_sd2, var_true))                      # conservative
    def test_samples_below_two_are_rejected(self):
        """R7-F3: with S=1 the sample SD is 0 and the MC error would be reported as 0."""
        import subprocess, sys
        r = subprocess.run([sys.executable, "scripts/mdlm_elbo_eval.py", "--checkpoint", "x", "--samples", "1",
                            "--output", "/tmp/never.json"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--samples", r.stderr)

    def test_mc_se_unavailable_under_a_shared_grid(self):
        """R7-F2: under shared-v2 every example sees the SAME grid; its error is common to all
        examples and cannot be estimated from within-example spread -> NaN, with a note."""
        self.assertTrue(all(math.isnan(x) for x in m.ratio_mc_se([(1.0, 1, 5, 0.3, 0.4)], 100, time_grid="shared-v2")))
        self.assertAlmostEqual(m.ratio_mc_se([(1.0, 1, 5, 0.3, 0.4)], 100, time_grid="per-example")[0], 0.04, places=12)

    def test_cap_loss_table_is_cap_aware(self):
        """R7-F4: the metadata's loss figures must follow the configured cap."""
        t20 = m.cap_loss_table(20.0)
        self.assertAlmostEqual(t20["single_token_linear"], 2.500, places=3)
        self.assertAlmostEqual(t20["single_token_quadratic"], 4.836, places=3)
        self.assertAlmostEqual(t20["two_token_single_mask_linear"], 4.917, places=3)
        self.assertAlmostEqual(t20["two_token_fully_masked_linear"], 0.0833, places=3)
        self.assertAlmostEqual(m.cap_loss_table(2.0)["single_token_linear"], 25.000, places=3)

    def test_fingerprint_covers_tokenizer_files(self):
        """R9-F2: the mask token id comes from the tokenizer; a tokenizer-only change (same
        weights, same config, same text->ids) must still change the checkpoint identity."""
        import tempfile, os, json, shutil
        d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp")); ck = os.path.join(d, "checkpoint"); os.makedirs(ck)
        json.dump({"a": 1}, open(os.path.join(ck, "config.json"), "w"))
        open(os.path.join(ck, "model.safetensors"), "wb").write(b"w")
        open(os.path.join(ck, "tokenizer.json"), "w").write('{"mask_id": 2}')
        open(os.path.join(ck, "optimizer.pt"), "wb").write(b"opt")   # training-only: excluded
        f1 = m.checkpoint_fingerprint(ck)
        open(os.path.join(ck, "optimizer.pt"), "wb").write(b"opt-changed")
        self.assertEqual(f1, m.checkpoint_fingerprint(ck))              # optimizer state is irrelevant
        open(os.path.join(ck, "tokenizer.json"), "w").write('{"mask_id": 3}')
        self.assertNotEqual(f1, m.checkpoint_fingerprint(ck))
        shutil.rmtree(d)


class OutputFields(unittest.TestCase):
    """R9-F3/F4: output values must be what they claim, or explicitly unavailable."""

    def test_ppl_is_not_silently_capped(self):
        self.assertAlmostEqual(m.ppl_of(21.0), math.exp(21.0), places=6)
        self.assertAlmostEqual(m.ppl_of(3.0), math.exp(3.0), places=12)

    def test_ppl_overflows_to_inf_without_raising(self):
        """R10-F2: a finite NELBO of 710 must not abort the run before the JSON is written."""
        self.assertEqual(m.ppl_of(710.0), float("inf"))
        self.assertEqual(m.ppl_of(2000.0), float("inf"))

    def test_bits_per_token_and_per_character_are_different_quantities(self):
        """R10-F1: the paper's 'bpc' (4.76 / 5.64) is bits per TOKEN; bits per CHARACTER for the
        LAMBADA continuations (1.26 tokens each, 6.67 chars each incl. the leading space) is
        ~0.90 / 1.07. The JSON must name both."""
        enc = [([1, 2, 3, 4], 2), ([5, 6, 7], 1), ([8], 1)]            # K = 2, 2, 0
        conts = [" Paris", " is hot", ""]                                # 6 and 7 chars; the K=0 one unscored
        per_tok, per_char = m.bits_per(enc, conts, nelbo_total=10.0 * math.log(2))
        self.assertAlmostEqual(per_tok, 10.0 / 4, places=12)            # 10 bits over 4 scored tokens
        self.assertAlmostEqual(per_char, 10.0 / 13, places=12)          # 10 bits over 13 scored chars

    def test_schedule_invariance_unavailable_when_both_zero(self):
        inv = m.schedule_invariance(0.0, 0.0)
        self.assertTrue(math.isnan(inv["rel_disagreement"]))
        self.assertIsNone(inv["ok"])
        self.assertIn("unavailable", inv["note"])
        inv = m.schedule_invariance(3.30, 3.44)
        self.assertAlmostEqual(inv["rel_disagreement"], 0.14 / 3.44, places=12)
        self.assertTrue(inv["ok"])


class RatioStandardError(unittest.TestCase):
    """R4-F2: the reported NELBO is the token-weighted ratio Σ nb_i / Σ K_i; its standard
    error must be the example-cluster (delta-method) SE of THAT ratio, not the SE of the
    unweighted mean of per-token values (a different estimand when K varies)."""

    def test_reviewer_example(self):
        # (NELBO, tokens) = (0,1),(6,3),(0,1),(6,3): ratio 1.5, ratio SE 0.4330 (not 0.5774)
        pairs = [(0.0, 1), (6.0, 3), (0.0, 1), (6.0, 3)]
        r, se = m.ratio_estimate_and_se(pairs)
        self.assertAlmostEqual(r, 1.5, places=9)
        self.assertAlmostEqual(se, 0.4330127019, places=8)
        # the unweighted-mean SE the v2 code reported for these data is a different number
        per_tok = [nb / k for nb, k in pairs]
        mu = sum(per_tok) / 4
        self.assertAlmostEqual(math.sqrt(sum((x - mu) ** 2 for x in per_tok) / 3 / 4), 0.5773502692, places=8)

    def test_equal_lengths_reduce_to_the_plain_mean_se(self):
        pairs = [(2.0, 2), (4.0, 2), (6.0, 2), (8.0, 2)]
        r, se = m.ratio_estimate_and_se(pairs)
        self.assertAlmostEqual(r, 2.5, places=12)
        self.assertAlmostEqual(se, math.sqrt(sum((x - 2.5) ** 2 for x in (1, 2, 3, 4)) / 3 / 4), places=12)


class SharedGridReplay(unittest.TestCase):
    """R4-F4: `--time-grid shared-v2` must replay v2's exact shared grid, so that the capped
    estimator + v2 grid reproduces the v2 *experiment* (its realization still depends on
    bf16 kernel behaviour); the default per-example grid is a different experiment."""

    def test_shared_v2_grid_is_v2s(self):
        rng = random.Random("1337-tgrid")
        v2 = m.sample_times([rng.random() for _ in range(100)], "capped")
        grids = m.time_grids("shared-v2", 1337, 5, 100, "capped")
        self.assertEqual(grids, [v2] * 5)
        per_ex = m.time_grids("per-example", 1337, 5, 100, "capped")
        self.assertEqual(len(set(map(tuple, per_ex))), 5)

    def test_unknown_grid_rejected(self):
        with self.assertRaises(ValueError):
            m.time_grids("stratified-global", 1337, 1, 10, "capped")


if __name__ == "__main__":
    unittest.main()
