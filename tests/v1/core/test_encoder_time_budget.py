# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the encoder-aware time budget (no GPU, no scheduler)."""

import pytest

from vllm.v1.core.sched.encoder_time_budget import (
    PendingPrefill,
    StepBudget,
    StepCostModel,
    fit_request,
    plan_allowances,
    prefill_order,
    ttft_slack_ms,
)

TARGETS = {"text": 500.0, "image": 1500.0}


@pytest.fixture
def cost() -> StepCostModel:
    # 10 ms + 0.13/decode + 0.09/prefill token + 0.125/encoder token
    return StepCostModel()


# --- fit_request -------------------------------------------------------------


def test_text_fills_remaining_time(cost):
    assert fit_request(150.0, 2000, None, 0, cost) == (1666, False)


def test_text_capped_at_what_request_wants(cost):
    assert fit_request(150.0, 100, None, 0, cost) == (100, False)


def test_tiny_chunk_skipped(cost):
    assert fit_request(1.0, 2000, None, 0, cost) == (0, False)


def test_no_time_or_no_tokens(cost):
    assert fit_request(0.0, 100, None, 0, cost) == (0, False)
    assert fit_request(100.0, 0, None, 0, cost) == (0, False)


def test_image_that_does_not_fit_stops_before_image(cost):
    # 1344 px encode is 288 ms > 150 ms: only the 15 text tokens before it,
    # even though 15 < min_chunk, because they reach the image.
    assert fit_request(150.0, 2331, 15, 2304, cost) == (15, False)


def test_image_at_offset_zero_that_does_not_fit_is_skipped(cost):
    assert fit_request(150.0, 2331, 0, 2304, cost) == (0, False)


def test_image_that_fits_is_encoded_with_chunk(cost):
    n, encode = fit_request(340.0, 2331, 15, 2304, cost)
    assert encode and n == 577  # (340 - 288) / 0.09


def test_never_encode_without_reaching_the_image(cost):
    # Room for the encode plus exactly the text before the image: the chunk
    # would end at the image, so encoding would buy nothing this step.
    remaining = cost.encode_ms(2304) + cost.prefill_ms(15) + 0.01
    n, encode = fit_request(remaining, 2331, 15, 2304, cost)
    assert not encode and n == 15


def test_small_image_whole_request_fits(cost):
    assert fit_request(100.0, 283, 15, 256, cost) == (283, True)


def test_scale_makes_everything_cost_more():
    c = StepCostModel(scale=2.0)
    assert fit_request(150.0, 2000, None, 0, c) == (833, False)


# --- StepBudget --------------------------------------------------------------


def test_budget_is_target_minus_overhead(cost):
    b = StepBudget(cost)
    assert b.begin_step(16, [0.0] * 16) == pytest.approx(350 - 10 - 16 * 0.13)


def test_straggler_decode_caps_the_step(cost):
    b = StepBudget(cost)
    # A decode resuming after preemption has waited 300 ms: step <= 100 ms.
    assert b.begin_step(16, [0.0] * 15 + [300.0]) == pytest.approx(100 - 12.08)


def test_budget_never_negative(cost):
    b = StepBudget(cost)
    assert b.begin_step(16, [500.0]) == 0.0


def test_charge_refund_cap(cost):
    b = StepBudget(cost)
    left = b.begin_step(0, [])
    b.charge(100.0)
    assert b.remaining_ms() == pytest.approx(left - 100)
    b.refund(100.0)
    assert b.remaining_ms() == pytest.approx(left)
    b.cap(50.0)
    assert b.remaining_ms() == pytest.approx(40.0)  # 50 limit - 10 fixed


def test_overrun_raises_scale_underrun_lowers_it(cost):
    b = StepBudget(cost)
    b.observe(312.0, 330.0)
    assert cost.scale == pytest.approx(1.10)
    b.observe(343.0, 320.0)
    assert cost.scale == pytest.approx(1.09)


def test_scale_bounds(cost):
    b = StepBudget(cost)
    for _ in range(50):
        b.observe(300.0, 10_000.0)
    assert cost.scale == StepBudget.SCALE_MAX
    for _ in range(500):
        b.observe(300.0, 1.0)
    assert cost.scale == 1.0


def test_small_steps_do_not_move_scale(cost):
    b = StepBudget(cost)
    b.observe(12.0, 100.0)  # decode-only step
    assert cost.scale == 1.0


def test_missing_prediction_or_measurement_ignored(cost):
    b = StepBudget(cost)
    b.observe(None, 500.0)  # step scheduled with the budget off
    b.observe(300.0, None)  # worker didn't time it
    assert cost.scale == 1.0


def test_is_empty_until_something_beyond_decodes_is_charged(cost):
    b = StepBudget(cost)
    b.begin_step(16)
    assert b.is_empty()
    b.charge(1.0)
    assert not b.is_empty()


def test_predicted_ms_tracks_charges(cost):
    b = StepBudget(cost)
    b.begin_step(16)
    b.charge(cost.encode_ms(2304))
    assert b.predicted_ms() == pytest.approx(12.08 + 288.0)


# --- prefill_order -----------------------------------------------------------


def _ids(order):
    return [p.req_id for p in order]


def test_example_order(cost):
    reqs = [
        PendingPrefill("R1", "text", 700, 500, 0),
        PendingPrefill("R2", "image", 0, 2331, 2304),
        PendingPrefill("R3", "image", -2500, 1051, 1024),
        PendingPrefill("R4", "text", 950, 3000, 0),
        PendingPrefill("R5", "text", 300, 200, 0),
    ]
    assert _ids(prefill_order(reqs, 1000, cost, TARGETS)) == [
        "R3",
        "R2",
        "R1",
        "R4",
        "R5",
    ]


def test_late_request_ages_to_front(cost):
    late = PendingPrefill("late", "text", 300, 200, 0)
    fresh = PendingPrefill("fresh", "text", 990, 10, 0)
    assert _ids(prefill_order([late, fresh], 1000, cost, TARGETS)) == ["fresh", "late"]
    # 1,000 ms after arriving (2 x 500 ms) it jumps ahead of everything.
    assert _ids(prefill_order([late, fresh], 1301, cost, TARGETS)) == ["late", "fresh"]


def test_aged_oldest_first(cost):
    a = PendingPrefill("a", "image", -5000, 100, 0)
    b = PendingPrefill("b", "text", -1000, 100, 0)
    assert _ids(prefill_order([b, a], 1000, cost, TARGETS)) == ["a", "b"]


def test_ties_by_arrival(cost):
    a = PendingPrefill("a", "text", 100, 100, 0)
    b = PendingPrefill("b", "text", 100, 100, 0)
    c = PendingPrefill("c", "text", 50, 100, 0)  # waited longer: less slack
    assert _ids(prefill_order([a, b, c], 200, cost, TARGETS)) == ["c", "a", "b"]


def test_images_yield_to_text_early_then_move_up(cost):
    img = PendingPrefill("img", "image", 0, 1051, 1024)
    txt = PendingPrefill("txt", "text", 0, 1000, 0)
    assert _ids(prefill_order([img, txt], 100, cost, TARGETS)) == ["txt", "img"]
    # Each new text request arrives with more slack than the waiting image has left.
    newer = PendingPrefill("new", "text", 1200, 1000, 0)
    assert _ids(prefill_order([img, newer], 1200, cost, TARGETS)) == ["img", "new"]


def test_slack_value(cost):
    p = PendingPrefill("R2", "image", 0, 2331, 2304)
    assert ttft_slack_ms(p, 1000, cost, 1500) == pytest.approx(1500 - 1000 - 497.79)


# --- plan_allowances ---------------------------------------------------------


def _scenario(cost):
    # 16 decoders; two in-progress images and two waiting texts (now = 1000 ms).
    b = StepBudget(cost)
    b.begin_step(16)
    pending = [
        PendingPrefill("I", "image", 100, 1800, 0),  # encoded already, 162 ms left
        PendingPrefill("J", "image", 800, 2316, 2304),  # still needs its encode
        PendingPrefill("T1", "text", 600, 500, 0),  # 55 ms of slack
        PendingPrefill("T2", "text", 950, 3000, 0),  # 180 ms of slack
    ]
    return b, pending


def test_urgent_waiting_text_gets_time_before_in_progress_images(cost):
    b, pending = _scenario(cost)
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["T1"] == pytest.approx(45.0)
    # T1 finishes its prompt, so the step must end by its deadline (100 ms):
    # T2 gets what's left of that, and the images wait a step.
    assert a["T2"] == pytest.approx(100 - 12.08 - 45.0)
    assert a["I"] == 0.0 and a["J"] == 0.0


def test_in_progress_image_runs_when_nothing_is_urgent(cost):
    b = StepBudget(cost)
    b.begin_step(16)
    pending = [
        PendingPrefill("I", "image", 100, 1800, 0),
        PendingPrefill("T", "text", 990, 500, 0),  # plenty of slack
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["I"] == pytest.approx(162.0)
    assert a["T"] == pytest.approx(45.0)


def test_aged_in_progress_image_goes_first(cost):
    b = StepBudget(cost)
    b.begin_step(16)
    pending = [
        PendingPrefill("old", "image", -2500, 1800, 0),  # waited 3.5 s: aged
        PendingPrefill("T", "text", 700, 3000, 0),
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["old"] == pytest.approx(162.0)


def test_image_encode_that_does_not_fit_gets_nothing(cost):
    b = StepBudget(cost)
    b.begin_step(16)
    b.charge(100.0)  # only ~238 ms left: a 288 ms encode can't fit
    a = plan_allowances(
        b, [PendingPrefill("J", "image", 900, 2316, 2304)], 1000, TARGETS
    )
    assert a["J"] == 0.0


def test_exact_fit_is_not_lost_to_float_rounding(cost):
    assert cost.prefill_tokens_within(cost.prefill_ms(3000)) == 3000


def test_oversized_image_first_in_line_gets_the_step(cost):
    # With the safety scale raised, a 1344 px encode no longer fits any step.
    cost.scale = 1.25
    b = StepBudget(cost)
    b.begin_step(16)
    pending = [PendingPrefill("big", "image", 0, 2316, 2304)]
    assert plan_allowances(b, pending, 1000, TARGETS)["big"] == pytest.approx(
        b.remaining_ms()
    )


def test_oversized_image_behind_urgent_text_waits_its_turn(cost):
    cost.scale = 1.25
    b = StepBudget(cost)
    b.begin_step(16)
    pending = [
        PendingPrefill("big", "image", 900, 2316, 2304),
        PendingPrefill("T", "text", 600, 500, 0),  # less slack: goes first
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["T"] > 0 and a["big"] == 0.0


# --- short steps unless an image encode needs a long one (v3) -----------------


def test_short_limit_for_text_long_limit_for_encodes(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=180)
    assert b.begin_step(16) == pytest.approx(180 - 12.08)
    assert b.remaining_encode_ms() == pytest.approx(350 - 12.08)
    b.allow_long_step()
    assert b.remaining_ms() == pytest.approx(350 - 12.08)


def test_fit_uses_long_headroom_only_for_an_encode(cost):
    # Text in a short step: ~168 ms of prefill.
    assert fit_request(167.92, 3000, None, 0, cost, remaining_encode_ms=337.92) == (
        1865,
        False,
    )
    # An image: its encode may use the long step's headroom.
    n, encode = fit_request(167.92, 2331, 15, 2304, cost, remaining_encode_ms=337.92)
    assert encode and n == 554


def test_cap_applies_to_both_limits(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=180)
    b.begin_step(0)
    b.cap(100.0)
    assert b.remaining_ms() == pytest.approx(90.0)
    assert b.remaining_encode_ms() == pytest.approx(90.0)


def test_plan_short_for_text_long_once_an_image_is_in(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=180)
    b.begin_step(16)
    text_only = plan_allowances(
        b, [PendingPrefill("T", "text", 990, 3000, 0)], 1000, TARGETS
    )
    assert text_only["T"] == pytest.approx(180 - 12.08)
    with_image = plan_allowances(
        b,
        [
            PendingPrefill("img", "image", 0, 2331, 2304),  # waited 1 s: goes first
            PendingPrefill("T", "text", 990, 3000, 0),
        ],
        1000,
        TARGETS,
    )
    assert with_image["img"] == pytest.approx(350 - 12.08)  # encode + chunk
    assert with_image["T"] == 0.0


# --- cheap requests first (v3.1) ----------------------------------------------


def test_short_prompt_goes_ahead_of_images_with_less_slack(cost):
    imgs = [PendingPrefill(f"i{k}", "image", 200 + k, 1051, 1024) for k in range(3)]
    txt = PendingPrefill("t", "text", 1000, 40, 0)  # 3.6 ms of work
    order = prefill_order([*imgs, txt], 1000, cost, TARGETS)
    assert order[0].req_id == "t"


def test_quick_rule_off_restores_slack_order(cost):
    imgs = [PendingPrefill("i", "image", 200, 1051, 1024)]
    txt = PendingPrefill("t", "text", 1000, 40, 0)
    order = prefill_order([*imgs, txt], 1000, cost, TARGETS, quick_ms=0.0)
    assert [p.req_id for p in order] == ["i", "t"]


def test_aged_still_beats_quick(cost):
    old = PendingPrefill("old", "image", -2500, 1051, 1024)
    txt = PendingPrefill("t", "text", 1000, 40, 0)
    assert prefill_order([txt, old], 1000, cost, TARGETS)[0].req_id == "old"


def test_plan_fits_short_prompt_before_a_long_image_step(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=150)
    b.begin_step(16)
    pending = [
        PendingPrefill("img", "image", 200, 2331, 2304),
        PendingPrefill("t", "text", 1000, 40, 0),
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["t"] == pytest.approx(cost.prefill_ms(40))
    assert a["img"] > 0  # the image still gets its long step


# --- image steps sized to their encode, and spaced apart (v3.2) -----------------


def test_encode_step_runs_only_as_long_as_its_encode_needs(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=100, encode_extra_ms=30)
    b.begin_step(16)
    enc = cost.encode_ms(1024)  # 896 px: 128 ms
    assert b.remaining_encode_ms(enc) == pytest.approx(enc + 30)
    b.allow_long_step(enc)
    b.charge(enc + cost.prefill_ms(300))
    assert b.limit_ms == pytest.approx(12.08 + enc + 30)
    assert b.remaining_ms() < 5


def test_no_encode_right_after_an_encode_unless_aged(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=100, space_encodes=True)
    b.begin_step(16)
    b.allow_long_step(288.0)
    b.end_step()
    b.begin_step(16)
    assert not b.encode_ok
    assert b.remaining_encode_ms(288.0) == 0.0
    assert b.remaining_encode_ms(288.0, force=True) > 288.0
    b.end_step()  # this step didn't encode
    b.begin_step(16)
    assert b.encode_ok


def test_plan_respects_spacing_but_not_for_aged_images(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=100, space_encodes=True)
    b.begin_step(16)
    b.allow_long_step(288.0)
    b.end_step()
    b.begin_step(16)
    fresh = PendingPrefill("fresh", "image", 900, 1051, 1024)
    aged = PendingPrefill("aged", "image", -2500, 1051, 1024)
    assert plan_allowances(b, [fresh], 1000, TARGETS)["fresh"] == 0.0
    assert plan_allowances(b, [aged], 1000, TARGETS)["aged"] > 0.0


# --- an encode the cache can't admit doesn't block everyone else -----------------


def test_inadmissible_image_gets_nothing_and_does_not_block(cost):
    b = StepBudget(cost, target_ms=350, short_target_ms=100, encode_extra_ms=30)
    b.begin_step(16)
    waiting = PendingPrefill(
        "new", "image", 0, 2331, 2304, encode_admissible=False
    )  # least slack, but the encoder cache is full
    in_progress = PendingPrefill("old", "image", 500, 1500, 0)  # already encoded
    a = plan_allowances(b, [waiting, in_progress], 1000, TARGETS)
    assert a["new"] == 0.0
    assert a["old"] > 0.0


def test_plan_tracks_cache_space_across_images(cost):
    b = StepBudget(cost, target_ms=350)  # room in time for all three
    b.begin_step(0)
    imgs = [PendingPrefill(f"i{k}", "image", 0, 283, 256) for k in range(3)]
    a = plan_allowances(b, imgs, 1000, TARGETS, encoder_cache_free=512)
    assert sum(1 for v in a.values() if v > 0) == 2  # room for two, not three


# --- aged share: aged requests get a share of time, not always first place -------


def test_aged_last_when_not_aged_first(cost):
    aged = PendingPrefill("aged", "text", -1000, 200, 0)
    fresh = PendingPrefill("fresh", "text", 990, 1000, 0)
    assert _ids(prefill_order([aged, fresh], 1000, cost, TARGETS)) == ["aged", "fresh"]
    order = prefill_order([aged, fresh], 1000, cost, TARGETS, aged_first=False)
    assert _ids(order) == ["fresh", "aged"]


def test_without_a_share_aged_always_first(cost):
    b = StepBudget(cost)
    b.begin_step(0)
    b.charge(340.0, aged=True)
    b.end_step()
    assert b.aged_first


def test_aged_credit_goes_negative_then_recovers(cost):
    b = StepBudget(cost, target_ms=350, aged_share=0.25)
    b.begin_step(0)  # 10 ms overhead
    assert b.aged_first  # credit starts at 0
    b.charge(300.0, aged=True)
    b.end_step()  # owed 0.25 x 310 = 77.5, got 300
    assert b.aged_credit_ms == pytest.approx(77.5 - 300.0)
    assert not b.aged_first
    for _ in range(8):  # steps with no aged work: +0.25 x 110 each
        b.begin_step(0)
        b.charge(100.0)
        b.end_step()
    assert b.aged_credit_ms == pytest.approx(-222.5 + 8 * 27.5)  # -2.5
    assert not b.aged_first
    b.begin_step(0)
    b.charge(100.0)
    b.end_step()
    assert b.aged_first


def test_aged_credit_is_bounded(cost):
    b = StepBudget(cost, target_ms=350, aged_share=0.25)
    for _ in range(100):  # nothing aged for a long time
        b.begin_step(0)
        b.charge(300.0)
        b.end_step()
    assert b.aged_credit_ms == pytest.approx(350.0)  # not banked beyond one step
    for _ in range(5):  # then aged work fills every step
        b.begin_step(0)
        b.charge(340.0, aged=True)
        b.end_step()
    assert b.aged_credit_ms == pytest.approx(-350.0)  # debt bounded too


def test_aged_refund_returns_credit(cost):
    b = StepBudget(cost, target_ms=350, aged_share=0.25)
    b.begin_step(0)
    b.charge(300.0, aged=True)
    b.refund(300.0, aged=True)  # e.g. the request was preempted
    b.end_step()
    assert b.aged_credit_ms == pytest.approx(0.25 * 10.0)
    assert b.aged_first


def _owe_aged_nothing(b, cost):
    b.begin_step(0)
    b.charge(340.0, aged=True)
    b.end_step()
    b.begin_step(16)


def test_plan_serves_on_time_text_before_aged_image_once_share_used(cost):
    # Same request pair as test_aged_in_progress_image_goes_first, but aged
    # requests have just had more than their share.
    b = StepBudget(cost, aged_share=0.25)
    _owe_aged_nothing(b, cost)
    pending = [
        PendingPrefill("old", "image", -2500, 1800, 0),  # aged
        PendingPrefill("T", "text", 700, 3000, 0),  # on time
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    # T finishes its prompt this step (270 ms), so the step must end by its
    # deadline (200 ms from now): T gets what fits in that, the image the rest.
    assert a["T"] > 0.0
    assert a["T"] + a["old"] <= 350.0
    assert a["T"] >= a["old"]
    # The control: with aged first, the image takes its 162 ms before T.
    b2 = StepBudget(cost)
    b2.begin_step(16)
    assert plan_allowances(b2, pending, 1000, TARGETS)["old"] == pytest.approx(162.0)


def test_aged_work_fills_leftover_time(cost):
    b = StepBudget(cost, aged_share=0.25)
    _owe_aged_nothing(b, cost)
    pending = [
        PendingPrefill("old", "text", -2000, 3000, 0),  # aged, 270 ms
        PendingPrefill("T", "text", 990, 200, 0),  # on time, 18 ms
    ]
    a = plan_allowances(b, pending, 1000, TARGETS)
    assert a["T"] == pytest.approx(18.0)
    assert a["old"] > 200.0  # not idle: aged work uses what on-time work leaves
