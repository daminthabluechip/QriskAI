"""All model parameters in one place. Values are SYNTHETIC test fixtures, not forecasts."""
from dataclasses import dataclass, replace, asdict

# Money is handled in "units" of USD 0.5M so every payout is an integer (exact enumeration).
UNIT_M = 0.5
EQ_STEP_UNITS = (0, 14, 35, 70, 140)   # level 0..4 -> 0%,10%,25%,50%,100% of USD 70M
EQ_CAP = 140                           # USD 70M cap over the 3-year term
RAIN_UNITS = 20                        # USD 10M, paid once per term
MAX_L = EQ_CAP + RAIN_UNITS            # 160 units = USD 80M per country
YEARS = 3
THRESHOLD_M = 100.0                    # default portfolio threshold T (USD M)


@dataclass(frozen=True)
class Params:
    # P(level >= k) for k = 1..4, per country-year (synthetic)
    exceed: tuple = (0.06, 0.03, 0.012, 0.004)
    p_common: float = 0.02      # per-year prob. of a regional quake hitting BOTH countries
    rain_p: float = 0.08        # per-country rain trigger prob. over the term
    rain_common: float = 0.01   # prob. of a shared rain trigger (both countries)
    threshold_m: float = THRESHOLD_M

    def as_dict(self):
        return asdict(self)


BASE = Params()
SCENARIOS = {
    "base": BASE,
    "independent": replace(BASE, p_common=0.0, rain_common=0.0),
    "common_shock": replace(BASE, p_common=0.06),
    "rain_stress": replace(BASE, rain_p=0.16),
    # "rain cover": strongly shared rain driver, so rain pays in both countries together
    "rain_cover": replace(BASE, rain_common=0.05),
}
METRICS = ["expected_loss", "joint_attachment", "exceedance", "stop_loss", "both_exhausted"]
METRIC_LABEL = {
    "expected_loss": "Expected principal loss E[L] (USD M)",
    "joint_attachment": "Joint attachment P(L1>0 and L2>0)",
    "exceedance": "Portfolio exceedance P(L>T)",
    "stop_loss": "Expected stop-loss E[max(L-T,0)] (USD M)",
    "both_exhausted": "Both bonds exhausted P(L1=P1 and L2=P2)",
}
METRIC_CAPTION = {
    "expected_loss": "Expected contract loss over the 3-year term.",
    "joint_attachment": "Likelihood that both countries have payouts.",
    "exceedance": "Likelihood that total loss exceeds the chosen threshold T.",
    "stop_loss": "Expected amount of loss above the threshold T.",
    "both_exhausted": "Very rare maximum-loss joint event (both bonds fully lost).",
}
