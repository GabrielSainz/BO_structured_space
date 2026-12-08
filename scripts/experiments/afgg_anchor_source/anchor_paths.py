"""Sequential branch decisions and durable pre-evaluation commitments."""

from math import isfinite

from pilot_analysis import best_candidate
from pilot_data import digest_json

from anchor_archive import ARMS, require


STEPS = 50
HORIZONS = (1, 5, 10, 25, STEPS)


def diagnostics(value, mean, sd):
    return {"log_ei": value if isfinite(value) else None,
            "log_ei_status": "finite" if isfinite(value) else str(value), "mean": mean, "latent_std": sd}


def choose(rows, nominee, trace, predict, depth, fit_done):
    if depth == 1:
        return rows[nominee["bank_index"]], {k: nominee[k] for k in ("log_ei", "log_ei_status", "mean", "latent_std")}
    seen = {row["bank_index"] for row in trace[1:]}
    observed = tuple((row["feature_index"], row["score"]) for row in trace[1:])
    remaining = [row for row in rows if row["bank_index"] not in seen]
    ranked = predict(observed, remaining, depth, fit_done)
    chosen, _ = best_candidate(remaining, [values[0] for values in ranked])
    require(chosen is not None, f"No rankable native LogEI at depth {depth}")
    selected = ranked[remaining.index(chosen)]
    require(all(isfinite(value) for value in selected[1:]), "Selected posterior diagnostics are nonfinite")
    return chosen, diagnostics(*selected)


def replay(state, rows, nominees, predict, reveal, save, stop_depth):
    paths = state["paths"]
    equal_first = nominees["I"]["canonical"] == nominees["C"]["canonical"]
    for arm in ARMS:
        trace = paths[arm]
        require([row["depth"] for row in trace] == list(range(len(trace))), "Stored path depths are not sequential")
        require(len({row["canonical"] for row in trace[1:]}) == len(trace) - 1, "Stored path repeats a molecule")
        for row in trace[1:]:
            bank_row = rows[row["bank_index"]]
            require(all(row[k] == bank_row[k] for k in ("canonical", "draw_id", "feature_index")),
                    "Stored path no longer aligns with the fixed bank")
    for depth in range(1, stop_depth + 1):
        for arm in ARMS:
            trace = paths[arm]
            if len(trace) > depth:
                continue
            pending = state["pending"]
            if pending is None:
                if depth > 1:
                    fit = {"arm": arm, "depth": depth, "status": "started"}
                    state["fits"].append(fit)
                    save()

                def fit_done():
                    fit["status"] = "completed"
                    save()

                chosen, prediction = choose(rows, nominees[arm], trace, predict, depth, fit_done)
                if equal_first and arm == "C":
                    require(chosen["canonical"] == paths["I"][depth]["canonical"],
                            f"Equal nominees yielded different selections at depth {depth}")
                row = {k: chosen[k] for k in ("canonical", "bank_index", "feature_index", "draw_id", "origin",
                                               "s_I", "s_C", "sources", "contributing_draw_ids")}
                row.update(depth=depth, pre_best=trace[-1]["best"], **prediction)
                receipt = digest_json([state["input_key"], state["bank_key"], arm, row])
                pending = state["pending"] = {"arm": arm, "row": row, "receipt": receipt}
                save()
            row = pending["row"]
            require((pending["arm"], row["depth"]) == (arm, depth)
                    and pending["receipt"] == digest_json([state["input_key"], state["bank_key"], arm, row]),
                    "Committed selection no longer matches branch progress")
            chosen = rows[row["bank_index"]]
            require(chosen["canonical"] == row["canonical"] and row["canonical"] not in {r["canonical"] for r in trace[1:]},
                    "Committed selection repeats a molecule or disagrees with the fixed bank")
            score, status = reveal(chosen, pending["receipt"])
            if equal_first and arm == "C":
                require(score == paths["I"][depth]["score"], "Equal paths received unequal oracle scores")
            best = max(row["pre_best"], score)
            trace.append({**row, "score": score, "best": best, "gain": best - trace[0]["best"], "cache_status": status})
            state["pending"] = None
            save()
