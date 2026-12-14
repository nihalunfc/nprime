"""Numbers file and figure copy for the AI1 paper (docs/paper/ai-onset).

python -m nprime.paper_ai_onset --summary docs/results/AI1_ai_onset.json --figs docs/results/ai_onset --paper docs/paper/ai-onset
"""
from __future__ import annotations

import argparse
import json
import os
import shutil


def fmt(x, d=2):
    return f"{x:.{d}f}"


def numbers(S):
    F = S["families"]
    N = {}
    for f in ("add", "grok", "ind"):
        rs = F[f]["runs"]
        key = {"add": "add", "grok": "grok", "ind": "ind"}[f]
        N[key + "MaxC"] = fmt(max(r["maxC"] for r in rs), 3)
        N[key + "Gap"] = fmt(max(r["gap_max_abs"] for r in rs), 3)
        N[key + "Crossed"] = str(F[f]["n_crossed"])
        N[key + "Runs"] = str(F[f]["n"])
        N[key + "Hone"] = str(F[f]["H1"]["k"])
        N[key + "Crit"] = str(F[f]["H2"]["k"])
    rs = F["add"]["runs"]
    N["addArMaxC"] = fmt(max(r["ar_maxC"] for r in rs), 3)
    N["addStratMax"] = fmt(max((r["maxCs_window"] or 0) for r in rs), 3)
    g = F["grok"]["runs"]
    N["grokTrainMaxC"] = fmt(max(r["train_maxC"] for r in g), 3)
    N["grokMaxEM"] = fmt(min(r["max_em"] for r in g), 3) + "--" + fmt(max(r["max_em"] for r in g), 3)
    sel = S["sel_control"]
    N["selFedMin"] = fmt(min(r["max_C_fed_back"] for r in sel))
    N["selFedMax"] = fmt(max(r["max_C_fed_back"] for r in sel))
    N["selTeacher"] = fmt(max(r["max_C_teacher"] for r in sel), 3)
    N["selEM"] = fmt(sum(r["final_em"] for r in sel) / len(sel))
    H6 = S["H6"]
    N["bbK"] = str(H6["k"])
    N["bbN"] = str(H6["n"])
    bbmax = max(max(r["C"] for r in e["rows"]) for e in S["bigbench_3shot"])
    N["bbMaxC"] = fmt(bbmax)
    cs = S["copy_share"]
    N["bbFirstOneB"] = str(round(100 * cs["1b"]["first_choice"]))
    N["bbAnyTwoB"] = str(round(100 * cs["2b"]["any_choice"]))
    N["bbNotFirstMax"] = str(round(100 * max(v["em_when_target_not_first"] for v in cs.values())))
    N["bbFirstTwoFourFour"] = str(round(100 * cs["244m"]["first_choice"]))
    N["bbFirstOneTwoFive"] = str(round(100 * cs["125m"]["first_choice"]))
    N["lambRtwo"] = fmt(S["H7a"]["R2"], 4)
    N["lambN"] = str(S["H7a"]["n"])
    N["pySmooth"] = str(S["H7b"]["n_smooth"])
    N["pyTasks"] = str(len(S["H7b"]["tasks"]))
    J = S["pythia_jumps"]
    N["pyCurves"] = str(J["n_curves"])
    N["pyJumps"] = str(J["n_jump4"])
    N["pyJumpsEarly"] = str(J["n_jump4_1000_3000"])
    N["verdict"] = S["overall"]
    return N


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--figs", required=True)
    ap.add_argument("--paper", required=True)
    a = ap.parse_args()
    S = json.load(open(a.summary))
    N = numbers(S)
    os.makedirs(os.path.join(a.paper, "figs"), exist_ok=True)
    with open(os.path.join(a.paper, "numbers.tex"), "w") as f:
        for k, v in N.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for fn in ("ai1_own_models", "ai1_bigbench", "ai1_ceiling", "ai1_pythia"):
        shutil.copy(os.path.join(a.figs, fn + ".pdf"), os.path.join(a.paper, "figs", fn + ".pdf"))
    print(json.dumps(N, indent=1))


if __name__ == "__main__":
    main()
