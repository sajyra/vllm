# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encoder-aware time budget for the scheduler.

Plain Python on purpose: no CUDA, model or scheduler imports, so every rule
here can be unit-tested without a GPU. The scheduler calls into it to decide
how much work fits in one step, measured in predicted milliseconds instead of
tokens, with image encodes priced separately from prompt tokens.
"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass
class StepCostModel:
    """Predicted GPU time of one engine step, in milliseconds.

    step_ms = fixed + per_decode * decodes + per_prefill * prompt tokens
              + per_encoder * encoder tokens, all multiplied by `scale`.

    The default coefficients were fitted for Qwen2.5-VL-3B on an RTX 3090;
    they are hardware- and model-specific and meant to be set from config.
    `scale` is the safety factor adjusted from measured step times.
    """

    fixed_ms: float = 10.0
    per_decode_ms: float = 0.130
    per_prefill_token_ms: float = 0.090
    per_encoder_token_ms: float = 0.125
    scale: float = 1.0

    def step_overhead_ms(self, num_decodes: int) -> float:
        return self.scale * (self.fixed_ms + self.per_decode_ms * num_decodes)

    def prefill_ms(self, num_tokens: int) -> float:
        return self.scale * self.per_prefill_token_ms * num_tokens

    def encode_ms(self, num_encoder_tokens: int) -> float:
        return self.scale * self.per_encoder_token_ms * num_encoder_tokens

    def prefill_tokens_within(self, ms: float) -> int:
        """Most prompt tokens whose predicted prefill time fits in `ms`."""
        if ms <= 0:
            return 0
        # The tolerance keeps float rounding (270 / 0.09 = 2999.999...) from
        # dropping the last token of a chunk planned to fit exactly.
        return int(ms / (self.scale * self.per_prefill_token_ms) + 1e-6)


def fit_request(
    remaining_ms: float,
    num_new_tokens: int,
    image_start: int | None,
    image_encoder_tokens: int,
    cost: StepCostModel,
    min_chunk: int = 16,
) -> tuple[int, bool]:
    """How much of one request fits in the time left in this step.

    Args:
        remaining_ms: predicted time still free in this step.
        num_new_tokens: prompt tokens the request wants this step.
        image_start: offset, within those tokens, where the next image that
            still needs encoding begins; None if no such image is in range.
        image_encoder_tokens: encoder output tokens of that image.
        cost: the step cost model (safety scale already inside).
        min_chunk: smallest chunk worth a step, unless it reaches the image
            or the end of what the request wants.

    Returns:
        (tokens_to_schedule, encode_image_this_step).

    """
    if num_new_tokens <= 0 or remaining_ms <= 0:
        return 0, False

    if image_start is not None:
        # The encode is all-or-nothing: either the whole image is encoded in
        # this step or none of it.
        after_encode_ms = remaining_ms - cost.encode_ms(image_encoder_tokens)
        n = min(num_new_tokens, cost.prefill_tokens_within(after_encode_ms))
        if n > image_start:
            # The chunk reaches into the image, so the encode buys progress.
            return n, True
        # The image can't be encoded this step. Positions at and after
        # image_start need the encoder's output, so stop just before it.
        limit = image_start
    else:
        limit = num_new_tokens

    n = min(limit, cost.prefill_tokens_within(remaining_ms))
    if n < min_chunk and n < limit:
        # Too small to be worth it, and it doesn't finish anything.
        return 0, False
    return n, False


class StepBudget:
    """One step's time budget, and the feedback that keeps predictions honest.

    Per step: begin_step() sets the limit and charges the decodes, the
    scheduler charge()s each item it admits (and may cap() the limit for an
    urgent request or refund() a preempted one), then predicted_ms() is
    attached to the step's iteration details. The worker times the step on
    the GPU and the record comes back, one or two steps later under async
    scheduling, carrying both numbers; observe() then adjusts the scale.
    """

    SCALE_UP = 1.10  # multiply on an overrun: back off fast
    SCALE_DOWN = 0.01  # subtract on an underrun: recover slowly
    SCALE_MAX = 2.0
    # Only steps predicted to be this long feed the scale. Short decode-only
    # steps have the largest relative error but can't break the gap SLO, and
    # there are many of them, so they would push the scale around for nothing.
    MIN_OBSERVED_MS = 50.0

    def __init__(
        self,
        cost: StepCostModel,
        target_ms: float = 350.0,
        gap_slo_ms: float = 400.0,
    ) -> None:
        self.cost = cost
        self.target_ms = target_ms
        self.gap_slo_ms = gap_slo_ms
        self._limit_ms = 0.0
        self._used_ms = 0.0
        self._overhead_ms = 0.0

    def begin_step(
        self, num_decodes: int, ms_since_last_token: list[float] | None = None
    ) -> float:
        """Start a step: set its limit, charge the decodes, return time left.

        `ms_since_last_token` is, per running decode, how long it will have
        waited for a token when this step starts. Every decode in the step
        still running on the GPU gets a token when that step ends, so for
        them this is about 0 and the limit is just `target_ms`. It is larger
        only for decodes that missed the previous step, e.g. a request
        resuming after preemption; the step must end before the most-waited
        of those breaks the gap SLO.
        """
        oldest = max(ms_since_last_token or [], default=0.0)
        self._limit_ms = max(0.0, min(self.target_ms, self.gap_slo_ms - oldest))
        self._overhead_ms = self.cost.step_overhead_ms(num_decodes)
        self._used_ms = self._overhead_ms
        return self.remaining_ms()

    @property
    def overhead_ms(self) -> float:
        """The step's fixed cost plus its decodes."""
        return self._overhead_ms

    def is_empty(self) -> bool:
        """True if nothing but the decodes has been charged this step."""
        return self._used_ms <= self._overhead_ms

    def remaining_ms(self) -> float:
        return max(0.0, self._limit_ms - self._used_ms)

    @property
    def limit_ms(self) -> float:
        return self._limit_ms

    @property
    def used_ms(self) -> float:
        return self._used_ms

    def predicted_ms(self) -> float:
        """Predicted GPU time of the step as scheduled so far."""
        return self._used_ms

    def charge(self, ms: float) -> None:
        self._used_ms += ms

    def refund(self, ms: float) -> None:
        """Undo a charge, e.g. for a request preempted later in the step."""
        self._used_ms = max(0.0, self._used_ms - ms)

    def cap(self, limit_ms: float) -> None:
        """Shrink this step's limit, e.g. to an admitted request's deadline."""
        self._limit_ms = min(self._limit_ms, max(0.0, limit_ms))

    def observe(self, predicted_ms: float | None, measured_ms: float | None) -> None:
        """A step's GPU time arrived with its prediction: adjust the scale."""
        if predicted_ms is None or measured_ms is None:
            return
        if predicted_ms < self.MIN_OBSERVED_MS:
            return
        c = self.cost
        if measured_ms > predicted_ms:
            c.scale = min(c.scale * self.SCALE_UP, self.SCALE_MAX)
        else:
            c.scale = max(c.scale - self.SCALE_DOWN, 1.0)


@dataclass
class PendingPrefill:
    """What the scheduler knows about a request that still needs prefill."""

    req_id: str
    kind: str  # "text" or "image": selects the TTFT target
    arrival_ms: float
    remaining_prompt_tokens: int
    remaining_encoder_tokens: int  # images not yet encoded; 0 for text


def ttft_slack_ms(
    p: PendingPrefill, now_ms: float, cost: StepCostModel, target_ms: float
) -> float:
    """Time this request can still wait and make its TTFT target."""
    waited = now_ms - p.arrival_ms
    work = cost.prefill_ms(p.remaining_prompt_tokens) + cost.encode_ms(
        p.remaining_encoder_tokens
    )
    return target_ms - waited - work


def prefill_order(
    pending: list[PendingPrefill],
    now_ms: float,
    cost: StepCostModel,
    ttft_target_ms: Mapping[str, float],
    aging_factor: float = 2.0,
) -> list[PendingPrefill]:
    """The order in which the scheduler should try pending prefills.

    Three groups, in this order:
      1. aged: waited more than aging_factor x its target. Oldest first. The
         starvation guard: whatever else arrives, these get served.
      2. on time: slack >= 0. Least slack first (most urgent), ties by arrival.
      3. late: slack < 0 but not yet aged. Least slack first. They have
         already missed, so they go after everyone who can still make it;
         if they keep waiting they become aged.
    """
    aged, on_time, late = [], [], []
    for p in pending:
        target = ttft_target_ms[p.kind]
        if now_ms - p.arrival_ms > aging_factor * target:
            aged.append(p)
            continue
        slack = ttft_slack_ms(p, now_ms, cost, target)
        (on_time if slack >= 0 else late).append((slack, p.arrival_ms, p))
    aged.sort(key=lambda p: p.arrival_ms)
    on_time.sort(key=lambda t: (t[0], t[1]))
    late.sort(key=lambda t: (t[0], t[1]))
    return aged + [p for *_, p in on_time] + [p for *_, p in late]


def plan_allowances(
    budget: StepBudget,
    pending: list[PendingPrefill],
    now_ms: float,
    ttft_target_ms: Mapping[str, float],
    aging_factor: float = 2.0,
) -> dict[str, float]:
    """Share this step's remaining time among pending prefills by priority.

    The scheduler runs in-progress prefills before the waiting queue, in an
    order it can't change (it also picks preemption victims). This plans the
    step as if everyone stood in one line, in `prefill_order`, and returns how
    many ms each request may use. Applied to in-progress prefills, it leaves
    the time an urgent waiting request needs for the waiting loop.

    Each request gets as much of its remaining work as fits, except that an
    image still to be encoded gets nothing unless its encode fits. A request
    planned to finish its prompt delivers its first token at the end of the
    step, so the step's limit shrinks to its TTFT deadline if that's sooner
    (as `StepBudget.cap` does when the scheduler admits it).
    """
    cost = budget.cost
    limit, used = budget.limit_ms, budget.used_ms
    # An image's encode "fits no step" if it can't fit even when the step holds
    # nothing but its decodes.
    empty_step_ms = limit - budget.overhead_ms
    allowance: dict[str, float] = {}
    for p in prefill_order(pending, now_ms, cost, ttft_target_ms, aging_factor):
        left = max(0.0, limit - used)
        encode = cost.encode_ms(p.remaining_encoder_tokens)
        full = cost.prefill_ms(p.remaining_prompt_tokens) + encode
        if p.remaining_encoder_tokens and left < encode + cost.prefill_ms(1):
            nothing_else = budget.is_empty() and used == budget.used_ms
            if nothing_else and empty_step_ms < encode + cost.prefill_ms(1):
                # Its encode fits no step at all, and it's first in line: give
                # it the step, so the scheduler runs it alone rather than never
                # (aging guarantees it reaches the front).
                give = left
            else:
                give = 0.0
        else:
            give = min(full, left)
        allowance[p.req_id] = give
        used += give
        if give > 0 and give >= full:
            deadline = ttft_target_ms[p.kind] - (now_ms - p.arrival_ms)
            if deadline >= used:
                limit = min(limit, deadline)
    return allowance
