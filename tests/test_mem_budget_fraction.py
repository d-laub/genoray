"""Pins the value the Rust budget tests mirror.

`src/budget.rs::pgen_n1m_small_boxes_plan_what_was_measured` re-types
`MEM_BUDGET_FRACTION = 0.8`; if this changes, update that test too.
"""

from genoray._utils import MEM_BUDGET_FRACTION


def test_mem_budget_fraction_matches_rust_budget_tests():
    assert MEM_BUDGET_FRACTION == 0.8
