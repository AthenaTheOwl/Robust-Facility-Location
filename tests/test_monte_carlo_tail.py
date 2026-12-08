import numpy as np
import pytest

from core.simulation import SimulationResults, compute_statistics


@pytest.mark.parametrize(("costs", "expected"), [
    ([100] * 49 + [1000], 460),   # Worst 2.5 draws: 1000, 100, half of 100.
    ([10, 40], 40),              # The tail fits inside one draw.
    (list(range(1, 41)), 39.5),  # Exactly two draws.
])
def test_dashboard_averages_worst_five_percent(costs, expected):
    results = SimulationResults(
        n_simulations=len(costs), approach_names=["Nominal"], costs={"Nominal": np.array(costs)},
        feasible={"Nominal": np.ones(len(costs), dtype=bool)}, unmet_demands={"Nominal": np.zeros(len(costs))},
    )
    assert compute_statistics(results)["Nominal"]["CVaR (95%)"] == pytest.approx(expected)
