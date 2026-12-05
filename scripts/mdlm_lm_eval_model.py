#!/usr/bin/env python3
"""lm-evaluation-harness model wrapper for Quantizon MDLM checkpoints.

Scores (context, continuation) pairs by MASKED-SPAN PSEUDO-LIKELIHOOD under a
bidirectional forward pass: the continuation tokens are replaced with the mask
token, the model predicts each in parallel (a single denoising step — exactly
how the MDLM was trained), and we sum the log-probabilities it assigns to the
true continuation tokens.

Why pseudo-likelihood, not autoregressive likelihood:
  These checkpoints are absorbing-state diffusion / masked-language models
  fine-tuned to *denoise masked spans bidirectionally*. The AR product
  P(cont|ctx) = prod_i P(t_i | t_{<i}) is not the model's native factorization.
  Masked-span pseudo-likelihood is the MDLM-native score: "given the context,
  how well does the model predict the correct continuation tokens?" It is
  consistent across all checkpoints (uniform vs gated), does not require
  instruction-following, and feeds directly into lm-eval's standard
  multiple_choice / loglikelihood metrics (acc, acc_norm).

Only ``loglikelihood`` is load-bearing for the five target benchmarks
(MMLU, ARC-Challenge, HellaSwag, WinoGrande, LAMBADA). ``loglikelihood_rolling``
and ``generate_until`` are provided defensively.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from lm_eval.api.model import LM
from transformers import AutoModelForCausalLM, AutoTokenizer

MASK_TOKEN_TEXT = "<|quantizon_mask|>"


class MDLMEvalLM(LM):
    """lm-eval LM backed by an MDLM fine-tuned checkpoint.

    Parameters
    ----------
    checkpoint : path to a saved MDLM checkpoint directory.
    device : "cuda" | "cpu".
    batch_size : number of (context, continuation) requests per forward pass.
    max_length : max tokenized length; over-long contexts are left-truncated
        (the continuation span is always preserved).
    bidirectional : if True (default), score with a non-causal attention mask.
        Matches checkpoints trained with bidirectional attention. Set False for
        checkpoints trained with causal left-context only.
    dtype : torch dtype for the model weights (default bf16 on CUDA, fp32 CPU).
    """

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        batch_size: int = 8,
        max_length: int = 2048,
        bidirectional: bool = True,
        scoring: str = "pl",
        dtype: torch.dtype | None = None,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            attn_implementation=attn_implementation,
            torch_dtype=dtype if dtype is not None else self._default_dtype(),
        )
        self._ensure_mask_token()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or MASK_TOKEN_TEXT

        self.mask_token_id = self.tokenizer.mask_token_id
        self.pad_token_id = self.tokenizer.pad_token_id
        self._device = torch.device(device)
        self.model.to(self._device).eval()
        self._batch_size = int(batch_size)
        self._max_length = int(max_length)
        self.scoring = scoring
        # AR scoring is inherently causal (left-to-right over the REAL
        # continuation); force causal attention in that mode. PL keeps the
        # configured bidirectional setting (default True).
        self.bidirectional = False if scoring == "ar" else bool(bidirectional)
        # per-position token-prediction accuracy accumulators (the "A" metric:
        # masked-token acc under PL, next-token acc under AR)
        self._denoise_correct = 0
        self._denoise_total = 0

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _default_dtype() -> torch.dtype:
        return torch.bfloat16 if torch.cuda.is_available() else torch.float32

    def _ensure_mask_token(self) -> None:
        """Make sure the mask token exists in tokenizer + model embeddings."""
        if self.tokenizer.mask_token_id is not None:
            return
        if MASK_TOKEN_TEXT in self.tokenizer.get_vocab():
            self.tokenizer.mask_token_id = self.tokenizer.convert_tokens_to_ids(MASK_TOKEN_TEXT)
            return
        n_added = self.tokenizer.add_tokens([MASK_TOKEN_TEXT], special_tokens=True)
        self.model.resize_token_embeddings(len(self.tokenizer))
        if n_added:
            embed_weight = self.model.get_input_embeddings().weight
            with torch.no_grad():
                embed_weight[-n_added:] = embed_weight[:-n_added].mean(dim=0)
        self.tokenizer.mask_token_id = self.tokenizer.convert_tokens_to_ids(MASK_TOKEN_TEXT)

    # ----------------------------------------------------- lm-eval interface
    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def batch_size(self) -> int:  # noqa: D401
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._batch_size = int(value)

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def eot_token_id(self) -> int | None:
        return self.tokenizer.eos_token_id

    def tok_encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def tok_decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    # ----------------------------------------------------------- scoring core
    def _forward(self, input_ids: torch.Tensor, attn2d: torch.Tensor) -> torch.Tensor:
        """Return logits [B, T, V].

        If bidirectional, build a 4D additive mask so every real token attends to
        every real token and never to padding (overrides the model's causal mask).
        If causal, use the standard 2D attention mask.
        """
        B, T = input_ids.shape
        dt = next(self.model.parameters()).dtype
        with torch.no_grad():
            if self.bidirectional:
                key_is_pad = attn2d == 0  # [B, T], True where the key is padding
                # additive mask matching the query dtype (bf16) so SDPA stays on
                # its fast path: 0 = attend, -inf = don't.
                mask4d = torch.zeros(
                    (B, 1, T, T), device=input_ids.device, dtype=dt
                )
                mask4d = mask4d.masked_fill(key_is_pad[:, None, None, :], float("-inf"))
                out = self.model(input_ids=input_ids, attention_mask=mask4d, use_cache=False)
            else:
                out = self.model(input_ids=input_ids, attention_mask=attn2d, use_cache=False)
        return out.logits

    def _score_batch(self, rows: list[tuple[list[int], int]]) -> list[tuple[float, bool]]:
        """Score a batch of (whole_ids, n_ctx) -> [(logprob_sum, is_greedy), ...].

        ``n_ctx`` is the number of leading context tokens; positions [n_ctx, L)
        are the continuation span and are masked for the forward pass.
        """
        maxL = min(max((len(w) for w, _ in rows), default=1), self._max_length)
        # left-truncate context so the continuation span is always preserved
        norm: list[tuple[list[int], int]] = []
        for whole, n_ctx in rows:
            if len(whole) > maxL:
                drop = len(whole) - maxL
                whole = whole[drop:]
                n_ctx = max(0, n_ctx - drop)
            norm.append((whole, n_ctx))

        B = len(norm)
        T = max((len(w) for w, _ in norm), default=1)
        input_ids = torch.full((B, T), self.pad_token_id, dtype=torch.long)
        attn2d = torch.zeros((B, T), dtype=torch.long)
        meta: list[tuple[int, list[int], list[int]]] = []  # (row, cont_positions, cont_ids)
        for bi, (whole, n_ctx) in enumerate(norm):
            L = len(whole)
            masked = list(whole)
            for p in range(n_ctx, L):
                masked[p] = self.mask_token_id
            input_ids[bi, :L] = torch.tensor(masked, dtype=torch.long)
            attn2d[bi, :L] = 1
            cont_positions = list(range(n_ctx, L))
            cont_ids = whole[n_ctx:L]
            meta.append((bi, cont_positions, cont_ids))

        input_ids = input_ids.to(self._device)
        attn2d = attn2d.to(self._device)
        logits = self._forward(input_ids, attn2d)
        logp = F.log_softmax(logits.float(), dim=-1)  # [B, T, V]

        results: list[tuple[float, bool]] = []
        for bi, cont_positions, cont_ids in meta:
            total = 0.0
            greedy = True
            for offset, pos in enumerate(cont_positions):
                if offset >= len(cont_ids):
                    break
                tid = cont_ids[offset]
                row = logp[bi, pos]
                total += row[tid].item()
                self._denoise_total += 1
                if int(row.argmax().item()) == tid:
                    self._denoise_correct += 1
                else:
                    greedy = False
            results.append((total, greedy))
        return results

    def _score_batch_ar(self, rows: list[tuple[list[int], int]]) -> list[tuple[float, bool]]:
        """TRUE autoregressive loglikelihood (option D): feed the REAL
        (un-masked) continuation, run a causal forward, and sum
        log p(t_i | ctx, t_{<i}) over continuation positions [n_ctx, L).

        This is standard lm-eval / HF loglikelihood -- the proper scorer for
        multiple-choice -- as opposed to masked-span pseudo-likelihood. The
        model's native causal attention is used (bidirectional is forced off).
        """
        maxL = min(max((len(w) for w, _ in rows), default=1), self._max_length)
        norm: list[tuple[list[int], int]] = []
        for whole, n_ctx in rows:
            if len(whole) > maxL:
                drop = len(whole) - maxL
                whole = whole[drop:]
                n_ctx = max(0, n_ctx - drop)
            norm.append((whole, n_ctx))

        B = len(norm)
        T = max((len(w) for w, _ in norm), default=1)
        input_ids = torch.full((B, T), self.pad_token_id, dtype=torch.long)
        attn2d = torch.zeros((B, T), dtype=torch.long)
        meta: list[tuple[int, list[int], list[int]]] = []
        for bi, (whole, n_ctx) in enumerate(norm):
            L = len(whole)
            input_ids[bi, :L] = torch.tensor(whole, dtype=torch.long)  # REAL tokens, not masked
            attn2d[bi, :L] = 1
            meta.append((bi, list(range(n_ctx, L)), whole[n_ctx:L]))

        input_ids = input_ids.to(self._device)
        attn2d = attn2d.to(self._device)
        logits = self._forward(input_ids, attn2d)  # bidirectional=False here -> causal
        logp = F.log_softmax(logits.float(), dim=-1)  # logits[i] predicts token i+1

        results: list[tuple[float, bool]] = []
        for bi, cont_positions, cont_ids in meta:
            total = 0.0
            greedy = True
            for offset, pos in enumerate(cont_positions):
                if offset >= len(cont_ids):
                    break
                tid = cont_ids[offset]
                src = pos - 1  # causal shift: logits[src] predicts token at `pos`
                if src < 0:
                    continue
                row = logp[bi, src]
                total += row[tid].item()
                self._denoise_total += 1
                if int(row.argmax().item()) == tid:
                    self._denoise_correct += 1
                else:
                    greedy = False
            results.append((total, greedy))
        return results

    # ---------------------------------------------------------- lm-eval hooks
    def loglikelihood(self, requests: list) -> list[tuple[float, bool]]:
        # reset per-position accuracy accumulators at the start of each eval run
        self._denoise_correct = 0
        self._denoise_total = 0
        rows: list[tuple[list[int], int]] = []
        for req in requests:
            context, continuation = req.args
            whole = self.tok_encode(context + continuation)
            n_ctx = len(self.tok_encode(context))
            # guard against pathological tokenization where ctx > whole
            if n_ctx > len(whole):
                n_ctx = len(whole)
            rows.append((whole, n_ctx))

        out: list[tuple[float, bool]] = []
        bs = max(1, self._batch_size)
        score_fn = self._score_batch_ar if self.scoring == "ar" else self._score_batch
        for i in range(0, len(rows), bs):
            out.extend(score_fn(rows[i : i + bs]))
        return out

    def denoise_accuracy(self) -> float | None:
        """Aggregate per-position token-prediction accuracy accumulated during
        the last ``loglikelihood`` run (the "A" metric). Under PL this is
        masked-token denoising accuracy; under AR it is next-token accuracy.
        """
        if self._denoise_total == 0:
            return None
        return self._denoise_correct / self._denoise_total

    def loglikelihood_rolling(self, requests: list) -> list[float]:
        # Pseudo-likelihood of the whole string (mask everything, score all).
        # Not used by the five target benchmarks; provided defensively.
        results: list[float] = []
        for req in requests:
            (string,) = req.args
            ids = self.tok_encode(string)
            (score, _greedy) = self._score_batch([(ids, 0)])[0]
            results.append(score)
        return results

    def generate_until(self, requests: list) -> list[str]:
        # None of the five target benchmarks are generative. If a generative task
        # is ever added, implement iterative diffusion sampling here.
        raise NotImplementedError(
            "MDLMEvalLM.generate_until is not implemented; the five standardized "
            "benchmarks are all loglikelihood-based."
        )
