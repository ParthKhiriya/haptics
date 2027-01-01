"""The selection rules of round 3, fixed in docs/19 §4 before the first selection run.

A candidate's scores are a list of two dicts (validation set 1 and 2), each the mean over materials.
"""
from __future__ import annotations

MIN_GAIN_DB = 0.05          # mean raw-LSD gain over both sets; the gain must be positive on each set
MIN_RMSE_GAIN = 0.005       # frame training: spectrogram RMSE better by this much on each set ...
MAX_LSD_COST = 0.03         # ... at a raw-LSD cost of at most this on each set
MAX_R_DROP = 0.05           # playback mix: largest accepted loss of envelope correlation on each set
MAX_KID_RISE = 5.0          # playback mix: largest accepted rise of KID x 1000 (both sets together)


def accurate(base: list[dict], cand: list[dict]) -> bool:
    d = [b["lsd_raw"] - c["lsd_raw"] for b, c in zip(base, cand)]
    return min(d) > 0 and sum(d) / len(d) >= MIN_GAIN_DB


def better_frames(base: list[dict], cand: list[dict]) -> bool:
    return all(b["lms_rmse"] - c["lms_rmse"] >= MIN_RMSE_GAIN and c["lsd_raw"] - b["lsd_raw"] <= MAX_LSD_COST
               for b, c in zip(base, cand))


def better_mix(sound: list[dict], mix: list[dict], kid_sound: float, kid_mix: float) -> bool:
    return (all(m["lms_rmse"] < s["lms_rmse"] and s["env_r"] - m["env_r"] <= MAX_R_DROP for s, m in zip(sound, mix))
            and kid_mix - kid_sound <= MAX_KID_RISE)


def choose(scores: dict[str, list[dict]], options: list[str], kid: dict[str, float]) -> dict:
    """Steps (a)-(d) of docs/19 §4. Keys of ``scores``: AI1, AI2, the options, "<network>+K", and "<AI2 version>|mix".
    ``kid``: KID x 1000 per key, both validation sets together (needed for the two-output networks)."""
    log, net = [], "AI1"
    a = accurate(scores["AI1"], scores["AI2"]) or better_frames(scores["AI1"], scores["AI2"])
    log.append(dict(step="a", candidate="AI2", against="AI1", adopted=a))
    if a:
        net = "AI2"
        passed = []
        for o in options:
            ok = accurate(scores["AI2"], scores[o])
            log.append(dict(step="b", candidate=o, against="AI2", adopted=ok))
            if ok:
                passed.append(o)
        if passed:
            net = min(passed, key=lambda o: sum(s["lsd_raw"] for s in scores[o]))
            for e in log:
                if e["step"] == "b":
                    e["adopted"] = e["candidate"] == net
    k = accurate(scores[net], scores[net + "+K"])
    log.append(dict(step="c", candidate=net + "+K", against=net, adopted=k))
    spec = net + "+K" if k else net
    mix = False
    if net != "AI1":
        mix = better_mix(scores[spec], scores[spec + "|mix"], kid[spec], kid[spec + "|mix"])
        log.append(dict(step="d", candidate=spec + "|mix", against=spec, adopted=mix))
    return dict(network=net, kernel=k, mix=mix, final=spec + ("|mix" if mix else ""), log=log)
