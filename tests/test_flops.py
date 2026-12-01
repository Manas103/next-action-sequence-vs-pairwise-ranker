from seqrank.flops import (seq_transducer_flops_per_step, seq_transducer_params,
                            steps_for_budget, two_tower_flops_per_step, two_tower_params)


def test_seq_params_grows_with_width_and_depth():
    assert seq_transducer_params(64, 2) > seq_transducer_params(32, 2)
    assert seq_transducer_params(64, 4) > seq_transducer_params(64, 2)


def test_seq_flops_grows_with_seq_len_faster_than_linear():
    f1 = seq_transducer_flops_per_step(64, 2, 50, 256)
    f2 = seq_transducer_flops_per_step(64, 2, 100, 256)
    # doubling seq_len more than doubles flops because of the quadratic attention term
    assert f2 > 2 * f1


def test_seq_flops_grows_with_d_model_quadratically():
    f1 = seq_transducer_flops_per_step(32, 2, 50, 256)
    f2 = seq_transducer_flops_per_step(64, 2, 50, 256)
    ratio = f2 / f1
    assert ratio > 3.5  # close to 4x for a d^2-dominated cost, allowing for the linear term


def test_two_tower_params_scale_with_d_squared():
    assert two_tower_params(64) == 4 * two_tower_params(32)


def test_two_tower_much_cheaper_than_sequence_at_same_width():
    seq = seq_transducer_flops_per_step(64, 2, 50, 256)
    tt = two_tower_flops_per_step(64, 256)
    assert seq / tt > 50  # the structural reason a two-tower baseline is so much cheaper


def test_steps_for_budget_round_trip():
    fps = two_tower_flops_per_step(64, 256)
    budget = fps * 1000
    steps = steps_for_budget(fps, budget)
    assert steps == 1000


def test_steps_for_budget_minimum_one():
    assert steps_for_budget(1e18, 1.0) == 1
