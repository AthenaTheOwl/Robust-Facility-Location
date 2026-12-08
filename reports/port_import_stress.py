"""Replay the October 2026 Los Angeles import-volume change on the teaching network."""

from core.data import generate_instance
from core.models import solve_nominal, solve_operational, solve_robust


OCTOBER_2025_LOADED_IMPORT_TEU = 429_279.75
OCTOBER_2026_LOADED_IMPORT_TEU = 538_619.65
PORT_RECORDS = "https://portoflosangeles.org/Business/statistics/Container-Statistics"


def render_report() -> str:
    ratio = OCTOBER_2026_LOADED_IMPORT_TEU / OCTOBER_2025_LOADED_IMPORT_TEU
    data = generate_instance(n=8, m=30, seed=42, layout="Uniform")
    baseline = data.d
    stressed = baseline * ratio
    plans = {
        "Nominal": solve_nominal(data),
        "Polyhedral robust": solve_robust(data, rho=0.3, gamma=5.0),
    }
    rows = []
    for name, plan in plans.items():
        if plan.status != "Optimal":
            raise RuntimeError(f"{name} solve returned {plan.status}")
        original = solve_operational(data, plan.x, baseline)
        shock = solve_operational(data, plan.x, stressed)
        rows.append(
            f"| {name} | {int((plan.x > 0.5).sum())} | {plan.x @ data.s:.2f} | "
            f"{original.total_cost:.2f} | {original.unmet_demand:.2f} | "
            f"{shock.unmet_demand:.2f} |"
        )

    headroom = (plans["Nominal"].x @ data.s) / baseline.sum() - 1
    return "\n".join([
        "### What would the October import surge do to two warehouses?",
        "",
        f"The Port of Los Angeles handled {OCTOBER_2026_LOADED_IMPORT_TEU:,.2f} "
        f"twenty-foot equivalent units (TEUs) of loaded imports in October 2026, up "
        f"{ratio - 1:.2%} from {OCTOBER_2025_LOADED_IMPORT_TEU:,.2f} in October 2025. "
        f"[2025 port records]({PORT_RECORDS}/Historical-TEU-Statistics-2025) and "
        f"[2026 port records]({PORT_RECORDS}/Historical-TEU-Statistics-2026)",
        "",
        f"Suppose demand at all 30 fictional customers rises in that same proportion, "
        f"from {baseline.sum():.2f} to {stressed.sum():.2f} model units across the network. "
        "Each plan chooses its sites before the shock. Deliveries can then move between "
        "open sites. The two runs use the same eight candidates, uniform layout and seed 42. "
        "The robust plan uses a perturbation radius of 0.3 and an uncertainty budget of 5.",
        "",
        "| Plan | Sites open | Capacity (units) | Cost at original demand (model dollars) "
        "| Unserved at original demand (units) | Unserved after surge (units) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *rows,
        "",
        f"The two-site plan runs out of room when demand grows by {headroom:.2%}. "
        "The cost at original demand includes opening the sites and routing the deliveries. "
        "The port measured cargo crossing its terminals. How much of that increase reaches "
        "a particular warehouse is the assumption to check before adding a site.",
    ])


if __name__ == "__main__":
    print(render_report())
