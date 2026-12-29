"""The selection rule of improvement round 2, fixed before any candidate was run (docs/16 §5.3, docs/17 §4)."""
from __future__ import annotations

MIN_GAIN_DB = 0.10           # accuracy candidates: raw LSD must improve by this much on BOTH validation splits
MAX_LSD_COST_DB = 0.05       # time-varying candidates: raw LSD may not get worse by more than this on either split


def accept_accuracy(base: list[dict], cand: list[dict]) -> bool:
    return all(b["lsd_raw"] - c["lsd_raw"] >= MIN_GAIN_DB for b, c in zip(base, cand))


def accept_time_varying(base: list[dict], cand: list[dict]) -> bool:
    """LSD cannot see time, so these are judged on the envelope: closer fluctuation AND better timing, on both splits."""
    return all(c["lsd_raw"] - b["lsd_raw"] <= MAX_LSD_COST_DB and c["env_sd_err"] < b["env_sd_err"] and c["env_r"] > b["env_r"]
               for b, c in zip(base, cand))


def select(scores: dict[str, list[dict]], candidates: dict[str, dict]) -> dict:
    """scores[method] = [scores on validation split 1, on split 2]; candidates[name] = dict(base=..., kind=...).
    At most one time-varying variant per base is adopted: the accepted one with the smallest envelope SD error."""
    report = []
    for name, c in candidates.items():
        rule = accept_accuracy if c["kind"] == "accuracy" else accept_time_varying
        report.append(dict(name=name, **c, passes_rule=bool(rule(scores[c["base"]], scores[name])),
                           base_scores=scores[c["base"]], scores=scores[name]))
    for r in report:
        rivals = [x for x in report if x["passes_rule"] and x["kind"] == r["kind"] == "time_varying" and x["base"] == r["base"]]
        best = min(rivals, key=lambda x: sum(v["env_sd_err"] for v in x["scores"])) if rivals else r
        r["adopted"] = r["passes_rule"] and best is r
    return dict(rule=dict(min_gain_db=MIN_GAIN_DB, max_lsd_cost_db=MAX_LSD_COST_DB),
                adopted=[r["name"] for r in report if r["adopted"]], candidates=report)
