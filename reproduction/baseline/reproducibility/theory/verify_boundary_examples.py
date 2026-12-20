"""Check the paper's cap-attaining example and its ten-head reversal exactly."""
from fractions import Fraction

from verify_head_bound import cutoff_k, decode_tree_direct, isolate_j_tuple, make_rank_tuple


def main():
    threshold = Fraction(9, 10)
    weights = (80, 9, 1)
    chain = decode_tree_direct(make_rank_tuple(3), weights, threshold)
    control = decode_tree_direct(isolate_j_tuple(3, 1), weights, threshold)
    assert chain == {0: Fraction(8, 9), 1: Fraction(1, 9)}
    assert control == {0: Fraction(1)}
    assert chain[1] == (1 - threshold) / threshold
    print("Recovery cap: rescued leaf 2 has draw probability 1/9.")

    weights = (102, 100) + (99,) * 8 + (6,)
    chain = decode_tree_direct(make_rank_tuple(11), weights, threshold)
    control = decode_tree_direct(isolate_j_tuple(11, 1), weights, threshold)
    assert cutoff_k(weights, threshold) == 10
    assert set(control) < set(chain) and set(chain) - set(control) == {1}
    chain_accuracy = sum(prob * weights[i] for i, prob in chain.items()) / sum(weights)
    control_accuracy = sum(prob * weights[i] for i, prob in control.items()) / sum(weights)
    assert chain_accuracy == Fraction(99406, 1000000)
    assert control_accuracy == Fraction(99340, 1000000)
    print("Ten-head example: rank chain 0.099406, control 0.099340.")


if __name__ == "__main__":
    main()
