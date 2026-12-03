# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-level tests for the encoder-aware time budget (`time_budget_ms`).

Each test drives a real Scheduler step by step with a fake model and a
simulated clock, and each has a control showing the failure it guards against
really happens without the protection.
"""

import functools
import math

import pytest

import vllm.v1.core.sched.encoder_time_budget as budget_module
import vllm.v1.core.sched.scheduler as scheduler_module
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.sched.encoder_time_budget import StepCostModel, prefill_order
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

MODEL = "llava-hf/llava-1.5-7b-hf"
MAX_MODEL_LEN = 4096
IMAGE_TOKENS = 2304  # one 1344 px Qwen2.5-VL image
COST = StepCostModel()  # the coefficients the scheduler uses by default


class Clock:
    """Simulated wall clock shared by the scheduler and request arrivals."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, scheduler) -> None:
        self.now = 1_000_000.0
        monkeypatch.setattr(scheduler, "_now", lambda: self.now)

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


def make_scheduler(**kwargs):
    kwargs.setdefault("max_num_seqs", 64)
    return create_scheduler(model=MODEL, max_model_len=MAX_MODEL_LEN, **kwargs)


def add(scheduler, clock, req_id, num_tokens, image_offset=None, max_tokens=1000):
    """Add one request; with `image_offset`, it carries one 2,304-token image."""
    positions = (
        [[PlaceholderRange(offset=image_offset, length=IMAGE_TOKENS)]]
        if image_offset is not None
        else None
    )
    (req,) = create_requests(
        num_requests=1,
        num_tokens=num_tokens,
        # A distinct identifier per image: the helper's default would name every
        # request's first image the same, and identical images share one encode.
        mm_hashes_list=[[f"{req_id}-image"]] if positions else None,
        mm_positions=positions,
        max_tokens=max_tokens,
        ignore_eos=True,
        req_ids=[req_id],
    )
    req.arrival_time = clock.now
    scheduler.add_request(req)
    return req


def run_step(scheduler, records=None):
    """One step: schedule, then pretend the GPU ran it.

    Returns the scheduler output and, per scheduled request, the number of
    computed tokens it had before the step (to tell prefill from decode).
    """
    before = {r.request_id: r.num_computed_tokens for r in scheduler.requests.values()}
    out = scheduler.schedule()
    req_ids = list(out.num_scheduled_tokens)
    sampled = []
    for rid in req_ids:
        req = scheduler.requests[rid]
        # A request samples a token only once its whole prompt is computed.
        sampled.append([0] if req.num_computed_tokens >= req.num_tokens else [])
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            iteration_records=records or [],
        ),
    )
    return out, before


def composition_cost_ms(scheduler, out, before) -> float:
    """Predicted cost of what a step actually scheduled, from the cost model."""
    decodes = prefill = 0
    for rid, n in out.num_scheduled_tokens.items():
        req = scheduler.requests.get(rid)
        prompt = req.num_prompt_tokens if req is not None else math.inf
        if before.get(rid, 0) >= prompt:
            decodes += 1
        else:
            prefill += n
    encoder = sum(
        scheduler.requests[rid].get_num_encoder_embeds(i)
        for rid, items in out.scheduled_encoder_inputs.items()
        for i in items
    )
    return (
        COST.step_overhead_ms(decodes)
        + COST.prefill_ms(prefill)
        + COST.encode_ms(encoder)
    )


# --- 1. starvation -------------------------------------------------------------


@pytest.mark.parametrize("aging", [True, False])
def test_image_not_starved_by_steady_text(monkeypatch, aging):
    """Text keeps arriving and always has less slack than a waiting image.
    Aging must still get the image encoded once it has waited 2x its target;
    without aging (the control), it is never encoded."""
    if not aging:
        monkeypatch.setattr(
            scheduler_module,
            "prefill_order",
            functools.partial(prefill_order, aging_factor=math.inf),
        )
    s = make_scheduler(time_budget_ms=350)
    clock = Clock(monkeypatch, s)
    # Image at offset 0: nothing can be scheduled before it, so it stays in the
    # waiting queue until its encode fits.
    add(s, clock, "img", 2331, image_offset=0)

    encoded_after_ms = None
    for step in range(20):
        add(s, clock, f"t{step}", 3000)  # 270 ms of prefill: fills the step
        out, _ = run_step(s)
        if "img" in out.scheduled_encoder_inputs:
            encoded_after_ms = 350.0 * step
            break
        clock.advance_ms(350)

    if aging:
        # Aged once it has waited > 3,000 ms (2 x 1,500); served in that step.
        assert encoded_after_ms is not None
        assert encoded_after_ms <= 3000 + 350
    else:
        assert encoded_after_ms is None


# --- 2. stacking ---------------------------------------------------------------


def _start_decoders(s, clock, n=16):
    for i in range(n):
        add(s, clock, f"d{i}", 20, max_tokens=500)
    run_step(s)  # their prompts prefill; from now on they decode


def test_no_step_exceeds_budget_and_images_never_stack(monkeypatch):
    s = make_scheduler(time_budget_ms=350)
    clock = Clock(monkeypatch, s)
    _start_decoders(s, clock)
    imgs = [add(s, clock, f"img{i}", 2331, image_offset=15) for i in range(2)]
    for i in range(2):
        add(s, clock, f"txt{i}", 500)

    encoded = set()
    for _ in range(30):
        out, before = run_step(s)
        clock.advance_ms(100)
        # Never more predicted work than the budget.
        assert composition_cost_ms(s, out, before) <= 350 + 1e-6
        # Never two images encoded in one step.
        stepped = [rid for rid in out.scheduled_encoder_inputs if rid.startswith("img")]
        assert len(stepped) <= 1
        # An image is encoded only in a step that consumes some of its tokens.
        for rid in stepped:
            assert before[rid] + out.num_scheduled_tokens[rid] > 15
        encoded.update(stepped)
        if all(r.num_computed_tokens >= r.num_prompt_tokens for r in imgs):
            break
    assert encoded == {"img0", "img1"}


def test_control_without_budget_images_stack(monkeypatch):
    """Control: with only a token budget, both images encode in one step."""
    s = make_scheduler(time_budget_ms=None, max_num_batched_tokens=8192)
    clock = Clock(monkeypatch, s)
    _start_decoders(s, clock)
    for i in range(2):
        add(s, clock, f"img{i}", 2331, image_offset=15)
    out, before = run_step(s)
    assert {"img0", "img1"} <= set(out.scheduled_encoder_inputs)
    assert composition_cost_ms(s, out, before) > 350


# --- 2b. in-progress images vs urgent waiting text (v2) ------------------------


@pytest.mark.parametrize("v2", [True, False])
def test_waiting_text_not_crowded_out_by_in_progress_image(monkeypatch, v2):
    """An image mid-prefill runs before the waiting queue. With the step plan
    (v2), it is capped so a waiting text prompt with less slack still fits in
    the step; without it (v1, the control), the image takes its share first
    and the text prompt is cut short, delaying its first token by a step."""
    s = make_scheduler(time_budget_ms=350)
    clock = Clock(monkeypatch, s)
    _start_decoders(s, clock)
    img = add(s, clock, "img", 2331, image_offset=15)
    run_step(s)  # encode + first chunk: the image is now in progress
    assert 0 < img.num_computed_tokens < img.num_prompt_tokens
    if not v2:
        monkeypatch.setattr(s, "_plan_running_allowances", lambda: {})
    clock.advance_ms(300)
    add(s, clock, "txt", 3000)  # 270 ms of prefill, 230 ms of slack
    out, _ = run_step(s)
    if v2:
        assert out.num_scheduled_tokens.get("txt") == 3000
        assert out.num_scheduled_tokens.get("img", 0) < img.num_prompt_tokens
    else:
        assert out.num_scheduled_tokens.get("txt", 0) < 3000


def test_in_progress_image_still_finishes_with_steady_text(monkeypatch):
    """The plan must not starve an in-progress image either."""
    s = make_scheduler(time_budget_ms=350)
    clock = Clock(monkeypatch, s)
    img = add(s, clock, "img", 2331, image_offset=15)
    run_step(s)
    for step in range(20):
        add(s, clock, f"t{step}", 3000)
        run_step(s)
        clock.advance_ms(350)
        if img.num_computed_tokens >= img.num_prompt_tokens:
            break
    assert img.num_computed_tokens >= img.num_prompt_tokens
    assert 350.0 * step <= 3000 + 2 * 350  # within its aging bound plus a step


# --- 2c. two step lengths (v3) ---------------------------------------------------


def test_text_only_steps_stay_short_image_steps_may_run_long(monkeypatch):
    s = make_scheduler(time_budget_ms=350, time_budget_short_ms=180)
    clock = Clock(monkeypatch, s)
    add(s, clock, "txt", 3000)
    out, before = run_step(s)
    assert composition_cost_ms(s, out, before) <= 180 + 1e-6
    assert 0 < out.num_scheduled_tokens["txt"] < 3000

    s = make_scheduler(time_budget_ms=350, time_budget_short_ms=180)
    clock = Clock(monkeypatch, s)
    add(s, clock, "img", 2331, image_offset=15)
    out, before = run_step(s)
    assert "img" in out.scheduled_encoder_inputs
    assert 180 < composition_cost_ms(s, out, before) <= 350 + 1e-6


# --- 2d. short prompts aren't queued behind long image steps (v3.1) -------------


@pytest.mark.parametrize("quick", [True, False])
def test_short_text_not_queued_behind_waiting_images(monkeypatch, quick):
    """Several images waiting with less slack than a new short text prompt.
    With the quick rule, the text prompt gets its first token in the next step;
    without it (control), the images' long steps come first and it waits."""
    if not quick:
        no_quick = functools.partial(prefill_order, quick_ms=0.0)
        monkeypatch.setattr(budget_module, "prefill_order", no_quick)
        monkeypatch.setattr(scheduler_module, "prefill_order", no_quick)
    s = make_scheduler(time_budget_ms=350, time_budget_short_ms=150)
    clock = Clock(monkeypatch, s)
    _start_decoders(s, clock)
    for k in range(3):
        img = add(s, clock, f"img{k}", 2331, image_offset=0)
        img.arrival_time = clock.now - 0.8  # waited 0.8 s: ~400 ms of slack
    txt = add(s, clock, "txt", 40)
    out, _ = run_step(s)
    if quick:
        assert out.num_scheduled_tokens.get("txt") == 40
    else:
        assert "txt" not in out.num_scheduled_tokens
    assert any(rid.startswith("img") for rid in out.scheduled_encoder_inputs)
    assert txt.num_prompt_tokens == 40


# --- 2e. image steps sized to their encode and spaced apart (v3.2) --------------


@pytest.mark.parametrize("spaced", [True, False])
def test_image_steps_are_not_back_to_back(monkeypatch, spaced):
    """Two images waiting. With spacing, the step after an image step encodes
    nothing; without it (control), the second image encodes right away."""
    s = make_scheduler(
        time_budget_ms=350,
        time_budget_short_ms=100,
        time_budget_space_encodes=spaced,
    )
    clock = Clock(monkeypatch, s)
    for k in range(2):
        add(s, clock, f"img{k}", 2331, image_offset=0)
    encoded = []
    for _ in range(2):
        out, _ = run_step(s)
        clock.advance_ms(100)
        encoded.append(bool(out.scheduled_encoder_inputs))
    assert encoded[0]
    assert encoded[1] is (not spaced)


def test_image_step_capped_at_encode_plus_extra(monkeypatch):
    s = make_scheduler(
        time_budget_ms=350, time_budget_short_ms=100, time_budget_encode_extra_ms=30
    )
    clock = Clock(monkeypatch, s)
    _start_decoders(s, clock)
    add(s, clock, "img", 2331, image_offset=15)
    out, before = run_step(s)
    assert "img" in out.scheduled_encoder_inputs
    assert composition_cost_ms(s, out, before) <= (
        COST.step_overhead_ms(16) + COST.encode_ms(IMAGE_TOKENS) + 30 + 1e-6
    )


# --- 2f. full encoder cache must not deadlock the plan ------------------------------


@pytest.mark.parametrize("spaced", [False, True])
def test_full_encoder_cache_does_not_deadlock(monkeypatch, spaced):
    """Regression (session 9): with image steps capped at encode + 30 ms, many
    images are encoded early and finish their prompts slowly, holding encoder
    cache. A waiting image that can't get cache space must not be planned
    ahead of the in-progress images whose finishing frees that space."""
    s = make_scheduler(
        time_budget_ms=350,
        time_budget_short_ms=100,
        time_budget_encode_extra_ms=30,
        time_budget_space_encodes=spaced,
        encoder_cache_size=2 * IMAGE_TOKENS,  # room for two 1344 px images
    )
    clock = Clock(monkeypatch, s)
    imgs = [add(s, clock, f"img{k}", 2331, image_offset=0) for k in range(4)]
    for _ in range(80):
        run_step(s)
        clock.advance_ms(100)
        if all(r.num_computed_tokens >= r.num_prompt_tokens for r in imgs):
            break
    assert all(r.num_computed_tokens >= r.num_prompt_tokens for r in imgs)


# --- 3. oversized image ----------------------------------------------------------


@pytest.mark.parametrize("with_text", [False, True])
def test_image_larger_than_any_step_still_runs(monkeypatch, with_text):
    """Budget 200 ms < one 288 ms encode: the image must run alone, not hang."""
    s = make_scheduler(time_budget_ms=200)
    clock = Clock(monkeypatch, s)
    img = add(s, clock, "img", 2331, image_offset=0)
    for step in range(20):
        if with_text:
            add(s, clock, f"t{step}", 100)
        out, before = run_step(s)
        clock.advance_ms(350)
        if "img" in out.scheduled_encoder_inputs:
            # Alone: no other prefill shares the oversized step.
            others = [
                rid
                for rid in out.num_scheduled_tokens
                if rid != "img"
                and before.get(rid, 0) < s.requests[rid].num_prompt_tokens
            ]
            assert others == []
            break
    else:
        pytest.fail("oversized image was never scheduled")
    if not with_text:
        assert step == 0
    # Its prompt then finishes from the encoder cache (num_tokens keeps growing
    # once it decodes, so compare with the prompt length).
    for _ in range(10):
        if img.num_computed_tokens >= img.num_prompt_tokens:
            break
        run_step(s)
    assert img.num_computed_tokens >= img.num_prompt_tokens


@pytest.mark.parametrize("scale", [1.0, 1.25])
def test_large_image_finishes_alone_at_any_safety_scale(monkeypatch, scale):
    """Regression: with the scale raised (as feedback does under load), a 1344 px
    encode no longer fits a 350 ms step. Once its first text tokens are done it
    is an in-progress prefill, and it must still run alone rather than wait."""
    s = make_scheduler(time_budget_ms=350)
    s.time_budget.cost.scale = scale
    clock = Clock(monkeypatch, s)
    img = add(s, clock, "img", 2331, image_offset=15)
    for _ in range(10):
        run_step(s)
        clock.advance_ms(350)
        if img.num_computed_tokens >= img.num_prompt_tokens:
            break
    assert img.num_computed_tokens >= img.num_prompt_tokens


# --- 4. feedback -----------------------------------------------------------------


def _record(predicted, elapsed, is_dummy=False):
    return SchedulerIterationDetails(
        iteration_index=0,
        num_ctx_requests=1,
        num_ctx_tokens=1000,
        num_generation_requests=0,
        num_generation_tokens=0,
        elapsed_ms=elapsed,
        is_dummy=is_dummy,
        predicted_ms=predicted,
    )


def test_feedback_uses_only_real_timed_records(monkeypatch):
    s = make_scheduler(time_budget_ms=350)
    Clock(monkeypatch, s)
    scale = lambda: s.time_budget.cost.scale  # noqa: E731
    run_step(s, records=[_record(300.0, 330.0)])
    assert scale() == pytest.approx(1.10)
    run_step(s, records=[_record(300.0, 200.0)])
    assert scale() == pytest.approx(1.09)
    run_step(s, records=[_record(300.0, 900.0, is_dummy=True)])
    run_step(s, records=[_record(None, 900.0)])
    run_step(s, records=[_record(300.0, None)])
    assert scale() == pytest.approx(1.09)


def test_prediction_travels_with_the_step(monkeypatch):
    s = make_scheduler(time_budget_ms=350)
    clock = Clock(monkeypatch, s)
    add(s, clock, "img", 2331, image_offset=15)
    out = s.schedule()
    assert out.iteration_details is not None
    assert out.iteration_details.predicted_ms == pytest.approx(
        COST.step_overhead_ms(0)
        + COST.prefill_ms(out.num_scheduled_tokens["img"])
        + COST.encode_ms(IMAGE_TOKENS)
    )


# --- 5. accounting under KV pressure ---------------------------------------------


def test_accounting_never_undercounts_under_preemption(monkeypatch):
    """With a tiny KV cache, decodes force preemptions. The step's predicted
    time must cover what was scheduled, and over-count by at most the decode
    charge of requests preempted or skipped after the step began."""
    s = make_scheduler(time_budget_ms=350, num_blocks=24, block_size=16)
    clock = Clock(monkeypatch, s)
    for i in range(4):
        add(s, clock, f"r{i}", 80, max_tokens=200)
    preempted_any = False
    for _ in range(60):
        running_decodes = sum(1 for r in s.running if not r.is_prefill_chunk)
        out, before = run_step(s)
        clock.advance_ms(50)
        if not out.num_scheduled_tokens:
            continue
        actual = composition_cost_ms(s, out, before)
        predicted = out.iteration_details.predicted_ms
        assert predicted >= actual - 1e-6
        scheduled_decodes = sum(
            1
            for rid in out.num_scheduled_tokens
            if before.get(rid, 0) >= s.requests[rid].num_prompt_tokens
        )
        assert (
            predicted - actual
            <= COST.per_decode_ms * max(0, running_decodes - scheduled_decodes) + 1e-6
        )
        preempted_any |= bool(out.preempted_req_ids)
    assert preempted_any, "test setup did not trigger a preemption"


# --- sustained overload: aged requests get a share, not first place ----------------


@pytest.mark.parametrize("aged_share", [0.25, None])
def test_overload_keeps_serving_requests_that_can_still_make_it(
    monkeypatch, aged_share
):
    """A backlog of requests that have all waited past the aging bound, and a
    new text request every step. With aged requests always first (the control,
    aged_share=None) the backlog takes every step, so no new request gets its
    first token in time: under overload, "oldest first" serves only requests
    that have already missed. With an aged share, new requests are served on
    time and the backlog still drains."""
    s = make_scheduler(time_budget_ms=350, time_budget_aged_share=aged_share)
    clock = Clock(monkeypatch, s)
    # 30 x 270 ms of prefill: more than the 20 steps in which new requests arrive.
    backlog = [add(s, clock, f"old{i}", 3000, max_tokens=2) for i in range(30)]
    clock.advance_ms(2000)  # waited 2 s > 2 x 500 ms: aged

    fresh, seen, on_time = [], set(), 0
    for step in range(60):
        if step < 20:
            fresh.append(add(s, clock, f"new{step}", 1500, max_tokens=2))
        out, before = run_step(s)
        clock.advance_ms(composition_cost_ms(s, out, before))
        for req in fresh:
            if req.num_output_tokens > 0 and req.request_id not in seen:
                seen.add(req.request_id)
                on_time += 1000 * (clock.now - req.arrival_time) <= 500
    assert len(seen) == 20
    if aged_share is None:
        assert on_time <= 2
    else:
        assert on_time >= 16  # of 20
    # Either way, the backlog isn't starved.
    assert all(r.num_computed_tokens >= r.num_prompt_tokens for r in backlog)


# --- refusing unsupported setups ---------------------------------------------------


def test_refuses_priority_policy():
    with pytest.raises(ValueError, match="priority"):
        make_scheduler(time_budget_ms=350, scheduling_policy="priority")
