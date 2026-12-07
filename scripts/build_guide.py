"""Build the study guide PDF with every number pulled from reports/results.json.

    python scripts/run_all.py      # refresh results first if the code changed
    python scripts/build_guide.py  # -> docs/guide/guide.pdf

The guide's prose lives in docs/guide/guide.tex. This script writes
docs/guide/generated/*.tex (LaTeX macros and tables), then runs pdflatex twice
(the second pass fills in the table of contents and cross-references).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guide"
GEN = GUIDE / "generated"
RESULTS = ROOT / "reports" / "results.json"
MIKTEX = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"

ASSET_ORDER = ["NIFTY 50", "HAL", "RELIANCE", "TCS", "HDFCBANK"]
MODEL_ORDER = ["GBM", "Merton", "GARCH-t", "Regime-switching"]
HIT_METHODS = {
    "Trail": "GBM, trailing drift",
    "Zero": "GBM, zero drift",
    "Expand": "GBM, expanding-window drift",
    "Garch": "GARCH-t, zero drift",
    "Emp": "Empirical frequency",
}


# ---------------------------------------------------------------- formatting


def esc(s: str) -> str:
    return str(s).replace("\\", "/").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def neg(s: str) -> str:
    """Typeset a leading minus sign properly in text mode."""
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def f(x: float, d: int = 3, sign: bool = False) -> str:
    return neg(f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    return neg((f"{100 * x:+.{d}f}" if sign else f"{100 * x:.{d}f}") + r"\%")


def intc(x: float) -> str:
    return f"{int(round(x)):,}"


def prel(p: float) -> str:
    """A p-value with its relation sign, for use in maths: $p\\Macro$ -> p=0.70 or p<0.001."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def hdr(*lines: str, align: str = "r") -> str:
    """A table header cell broken over several lines, bottom-aligned with one-line headers."""
    return r"\begin{tabular}[b]{@{}" + align + r"@{}}" + r"\\".join(lines) + r"\end{tabular}"


def macro(name: str, value: str) -> str:
    assert name.isalpha(), name
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def table(spec: str, header: list[str], rows: list[list[str]], note: str | None = None) -> str:
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip{\footnotesize " + note + "}"]
    return "\n".join(lines) + "\n"


def mu_se(fit: dict) -> tuple[float, float]:
    """Split run_all's "+0.111 (0.048)" drift entry into (estimate, standard error)."""
    mu, se = fit["GBM mu (se)"].replace("(", "").replace(")", "").split()
    return float(mu), float(se)


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- content


def build_macros(r: dict) -> str:
    m: list[str] = []
    add = lambda name, value: m.append(macro(name, value))  # noqa: E731

    # build information; the guide's own outputs do not count as uncommitted changes
    commit = r"commit \texttt{" + esc(git("rev-parse", "--short", "HEAD")) + "}"
    dirty = git("status", "--porcelain", "--", ".", ":(exclude)docs/guide")
    add("GitCommitNote", f"uncommitted changes on top of {commit}" if dirty and dirty != "unknown" else commit)
    add("BuildDate", dt.date.today().strftime("%d %B %Y").lstrip("0"))

    d = r["data"]
    add("DataStart", d["start"])
    add("DataEnd", d["end"])
    add("DataDays", intc(d["n_days"]))
    add("DataSeries", str(len(d["tickers"])))

    lg = r["legacy"]
    add("LegPriceUsed", f"{lg['price_used_2024']:,.2f}")
    add("LegPriceLatest", f"{lg['actual_latest_price']:,.2f}")
    add("LegDriftBug", pct(lg["mean_log_return_as_coded"], 1, True))
    add("LegDriftFix", pct(lg["mean_log_return_correct"], 1, True))
    add("LegVol", pct(lg["vol_annual"]))
    add("LegPHitReport", f(lg["p_hit_2024_report"]))
    add("LegPHitDrift", f(lg["p_hit_gbm_trailing_drift"]))
    add("LegPHitZero", f(lg["p_hit_gbm_zero_drift"]))
    add("LegRealized", "was" if lg["realized_hit"] else "was not")
    add("LegBarrier", f"{lg['barrier']:,.0f}")
    add("FanDrift", pct(lg["fan_mu"], 0, True))
    add("FanInside", pct(lg["fan_share_of_days_inside_90pct_band"], 0))

    nf = r["fits"]["NIFTY 50"]
    mu, se = mu_se(nf)
    add("NfKurt", f(nf["excess kurtosis"], 1))
    add("NfMu", f(float(mu), 3))
    add("NfMuSE", f(float(se), 3))
    add("NfMuT", f(float(mu) / float(se), 1))
    add("NfMuLo", f(float(mu) - 1.96 * float(se), 2))
    add("NfMuHi", f(float(mu) + 1.96 * float(se), 2))
    add("NfMuSETwo", f(nf["GBM sigma"] / math.sqrt(2), 2))  # drift s.e. from a two-year window
    add("NfSigma", pct(nf["GBM sigma"]))
    add("NfLam", nf["jumps/yr"].split()[0])
    add("NfJumpShare", pct(nf["jump share of var"], 0))
    add("NfPersist", f(nf["GARCH a+b"]))
    add("NfPersistFull", f(nf["GARCH a+b"], 4))
    add("NfHalfLife", f(nf["vol half-life (d)"], 0))
    add("NfTdof", f(nf["t dof"], 1))
    add("NfCalmVol", pct(nf["calm vol"]))
    add("NfTurbVol", pct(nf["turbulent vol"]))
    add("NfCalmSpell", f(nf["calm spell (d)"], 0))
    add("NfTurbSpell", f(nf["turbulent spell (d)"], 0))
    add("NfTimeTurb", pct(nf["time turbulent"], 0))
    P = r["regimes"]["P"]
    add("NfPcc", f(P[0][0], 4))
    add("NfPtt", f(P[1][1], 4))
    add("CovidDate", dt.date.fromisoformat(r["regimes"]["first_turbulent_signal_2020"]).strftime("%d %B %Y").lstrip("0"))
    kurts = [r["fits"][a]["excess kurtosis"] for a in ASSET_ORDER]
    add("KurtMin", f(min(kurts), 1))
    add("KurtMax", f(max(kurts), 1))
    add("NBound", str(sum("bound" in str(r["fits"][a]["jumps/yr"]) for a in ASSET_ORDER)))
    add("NAssets", str(len(ASSET_ORDER)))

    oos = r["oos"]["NIFTY 50"]
    add("OosDaysNifty", intc(oos["GBM"]["n_days"]))
    add("NfVarGBM", pct(oos["GBM"]["var1_rate"], 2))
    add("NfVarGarch", pct(oos["GARCH-t"]["var1_rate"], 2))
    add("NfVarMerton", pct(oos["Merton"]["var1_rate"], 2))
    add("NfMertonKupP", prel(oos["Merton"]["var1_kupiec_p"]))
    add("NfMertonIndP", prel(oos["Merton"]["var1_indep_p"]))
    add("NfGarchKupP", prel(oos["GARCH-t"]["var1_kupiec_p"]))
    add("NfGarchIndP", prel(oos["GARCH-t"]["var1_indep_p"]))
    add("NfScoreGarch", f(1000 * (oos["GARCH-t"]["mean_logscore"] - oos["GBM"]["mean_logscore"]), 0, True))

    h = r["hitting"]
    add("HitN", intc(h["n_forecasts_per_side"]))
    for side_key, side in (("Up", "up"), ("Down", "down")):
        ref = h[f"{side}|GBM, zero drift"]["Brier"]
        add(f"Hit{side_key}Realized", f(h[f"{side}|GBM, zero drift"]["realised rate"]))
        for short, name in HIT_METHODS.items():
            s = h[f"{side}|{name}"]
            add(f"Hit{side_key}{short}Mean", f(s["mean forecast"]))
            add(f"Hit{side_key}{short}Brier", f(s["Brier"], 4))
            add(f"Hit{side_key}{short}DB", f(s["Brier"] - ref, 4, True))
            add(f"Hit{side_key}{short}Lo", f(s["dbrier_ci"][0], 4, True))
            add(f"Hit{side_key}{short}Hi", f(s["dbrier_ci"][1], 4, True))

    st = r["stopping"]
    add("StopPair", esc(st["pair"]))
    add("StopHL", f(st["half_life_days"], 1))
    add("StopCost", f(st["cost_bp"], 0))
    add("StopR", f"{st['r']:g}")
    add("LLEntry", f(st["leung_li"][0], 3))
    add("LLExit", f(st["leung_li"][1], 3))
    chain = list(st["chain"].values())
    add("ChainDailyEntry", f(chain[0][0], 3))
    add("ChainDailyExit", f(chain[0][1], 3))
    add("ChainFineEntry", f(chain[-2][0], 3))
    add("ChainFineExit", f(chain[-2][1], 3))

    am = r["american"]
    nifty_key = next(k for k in am if k.startswith("NIFTY"))
    add("NiftyPutVol", esc(nifty_key.split("vol")[-1].strip()))
    ls = am["Longstaff-Schwartz (2001) case"]
    add("LsLattice", f(ls["American, CRR 2000 steps"], 4))
    add("LsLSM", f(ls["American, LSM"], 4))
    add("LsSE", f(ls["LSM s.e."], 4))
    add("LsEuro", f(ls["European (BS)"], 4))

    pr = r["pairs"]
    add("PreOptSharpe", f(pr["Pre-specified: optimal bands"]["sharpe"], 2))
    add("PreZSharpe", f(pr["Pre-specified: +/-2 sd rule"]["sharpe"], 2))
    add("RevOptSharpe", f(pr["Revised: optimal bands"]["sharpe"], 2))
    add("RevZSharpe", f(pr["Revised: +/-2 sd rule"]["sharpe"], 2))
    add("PreOptTrades", intc(pr["Pre-specified: optimal bands"]["trades"]))
    add("PreZTrades", intc(pr["Pre-specified: +/-2 sd rule"]["trades"]))
    ses = [v["sharpe_se"] for k, v in pr.items() if "NIFTY" not in k]
    add("SharpeSE", f(sum(ses) / len(ses), 2))
    add("NiftySharpe", f(pr["NIFTY 50 buy and hold (same dates)"]["sharpe"], 2))
    add("NiftyMaxDD", pct(pr["NIFTY 50 buy and hold (same dates)"]["max_drawdown"], 0))
    add("PairsBeta", f(pr["Revised: optimal bands"]["beta to NIFTY"], 2))

    sb = r["stability"]
    add("StabN", str(sb["n"]))
    add("StabHL", f(sb["median_half_life_ratio_out_in"], 2))
    add("StabShift", f(sb["median_mean_shift_sd"], 2))
    add("StabShiftShare", pct(sb["share_windows_mean_shift_gt_1sd"], 0))
    add("StabBeyond", pct(sb["mean_frac_beyond_3sd"], 0))

    ab = r["pairs_ablation"]
    add("AblFixedNoStop", f(ab["fixed, stop none"]["optimal Sharpe"], 2))
    ew = [v["optimal Sharpe"] for k, v in ab.items() if k.startswith("EWMA") and k.endswith("none")]
    add("AblEwmaRange", f"{min(ew):.2f}--{max(ew):.2f}")
    zs = [v["+/-2 sd Sharpe"] for v in ab.values()]
    add("AblZRange", f"{min(zs):.2f}--{max(zs):.2f}")
    se_ = r["pairs_sensitivity"]
    add("SensHighR", f(se_["r = 8.0"]["optimal Sharpe"], 2))
    add("SensHighREntry", f(se_["r = 8.0"]["mean entry (sd)"], 1))
    add("SensLowREntry", f(se_["r = 0.05"]["mean entry (sd)"], 1))
    add("CostThirtyOpt", f(se_["cost 30 bp"]["optimal Sharpe"], 2))
    add("CostThirtyZ", f(se_["cost 30 bp"]["+/-2 sd Sharpe"], 2))
    return "\n".join(m) + "\n"


def build_tables(r: dict) -> dict[str, str]:
    t: dict[str, str] = {}
    fits = r["fits"]
    rows_def = [
        ("Years of data", lambda a: f(a["years"], 1)),
        ("Excess kurtosis", lambda a: f(a["excess kurtosis"], 1)),
        (r"GBM drift $\hat\mu$ (per year)", lambda a: f(mu_se(a)[0])),
        (r"\quad its standard error", lambda a: f(mu_se(a)[1])),
        (r"GBM $\hat\sigma$", lambda a: pct(a["GBM sigma"])),
        (r"Merton jumps per year $\hat\lambda$", lambda a: esc(a["jumps/yr"]).replace(" (at bound)", "$^\\dagger$")),
        ("Merton jump share of variance", lambda a: pct(a["jump share of var"], 0)),
        (r"GARCH persistence $\alpha+\beta$", lambda a: f(a["GARCH a+b"])),
        ("GARCH shock half-life (days)", lambda a: f(a["vol half-life (d)"], 0)),
        (r"Student-$t$ degrees of freedom $\nu$", lambda a: f(a["t dof"], 1)),
        ("HMM calm-regime vol", lambda a: pct(a["calm vol"])),
        ("HMM turbulent-regime vol", lambda a: pct(a["turbulent vol"])),
        ("HMM mean calm spell (days)", lambda a: f(a["calm spell (d)"], 0)),
        ("HMM mean turbulent spell (days)", lambda a: f(a["turbulent spell (d)"], 0)),
        ("HMM share of time turbulent", lambda a: pct(a["time turbulent"], 0)),
    ]
    t["tab_fits"] = table(
        "l" + "r" * len(ASSET_ORDER),
        ["Parameter"] + [esc(a) for a in ASSET_ORDER],
        [[name] + [fn(fits[a]) for a in ASSET_ORDER] for name, fn in rows_def],
        r"$^\dagger$ at the optimiser's upper bound $\lambda\Delta=0.25$ (one jump every four days); see the text.",
    )
    bic = r["bic_vs_gbm"]
    t["tab_bic"] = table(
        "l" + "r" * len(ASSET_ORDER),
        [r"$\Delta$BIC vs GBM"] + [esc(a) for a in ASSET_ORDER],
        [[esc(mname)] + [f(bic[a][mname], 0) for a in ASSET_ORDER] for mname in ("Merton", "GARCH-t", "Regime-switching")],
        "Negative means better than GBM. A difference of 10 is already considered very strong evidence.",
    )

    oos = r["oos"]
    score_rows, var_rows = [], []
    for mname in MODEL_ORDER:
        srow, vrow = [esc(mname)], [esc(mname)]
        for a in ASSET_ORDER:
            o = oos[a][mname]
            if mname == "GBM":
                srow.append("ref.")
            else:
                p = 2 * stats.norm.sf(abs(o["dm_vs_gbm"]))
                star = "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")
                srow.append(f(1000 * (o["mean_logscore"] - oos[a]["GBM"]["mean_logscore"]), 0, True) + star)
            mark = "" if o["var1_cc_p"] >= 0.05 else r"$^\times$"
            vrow.append(pct(o["var1_rate"], 2) + mark)
        score_rows.append(srow)
        var_rows.append(vrow)
    t["tab_oos_score"] = table(
        "l" + "r" * len(ASSET_ORDER),
        ["Model"] + [esc(a) for a in ASSET_ORDER],
        score_rows,
        r"Mean out-of-sample log score minus GBM's, in millinats per day. $^{*}$ $p<0.05$, $^{**}$ $p<0.01$ (Diebold--Mariano).",
    )
    t["tab_oos_var"] = table(
        "l" + "r" * len(ASSET_ORDER),
        ["Model"] + [esc(a) for a in ASSET_ORDER],
        var_rows,
        r"Share of days the return fell below the 1\% VaR (target 1.00\%). $^\times$ rejected by the Christoffersen conditional-coverage test at 5\%.",
    )

    h = r["hitting"]
    for side, title in (("up", "+10"), ("down", "-10")):
        rows = []
        for short, name in HIT_METHODS.items():
            s = h[f"{side}|{name}"]
            ref = h[f"{side}|GBM, zero drift"]["Brier"]
            lo, hi = s["dbrier_ci"]
            ci = "ref." if short == "Zero" else f"{f(s['Brier'] - ref, 4, True)} [{f(lo, 4, True)}, {f(hi, 4, True)}]"
            rows.append([esc(name), f(s["mean forecast"]), f(s["Brier"], 4), f(s["log loss"], 4), ci])
        t[f"tab_hit_{side}"] = table(
            "lrrrr",
            ["Forecaster", hdr("Mean", "forecast"), "Brier", hdr("Log", "loss"), hdr(r"$\Delta$Brier vs zero drift", r"(95\% CI)")],
            rows,
            f"Touch {neg(title)}\\% within 63 trading days. Realised frequency: {f(h[f'{side}|GBM, zero drift']['realised rate'])}. Lower Brier and log loss are better.",
        )

    st = r["stopping"]
    rows = [[esc(k).replace("dt =", r"$\Delta$ =").replace(" yr", r"\,yr"), f(v[0]), f(v[1])] for k, v in st["chain"].items()]
    rows[-1] = [r"\textbf{Leung--Li, continuous time}", r"\textbf{" + f(st["leung_li"][0]) + "}", r"\textbf{" + f(st["leung_li"][1]) + "}"]
    t["tab_chain"] = table("lrr", ["Solver", r"Entry $d^*$ (sd)", r"Exit $b^*$ (sd)"], rows)

    am = r["american"]
    t["tab_lsm"] = table(
        "lrrrr",
        ["American put", hdr("European", "(Black--Scholes)"), hdr("CRR lattice", "(2000 steps)"), hdr("LSM", r"$\pm$ s.e."), hdr("Early-exercise", "premium")],
        [
            [esc(k), f(v["European (BS)"], 3), f(v["American, CRR 2000 steps"], 3), f"{f(v['American, LSM'], 3)} $\\pm$ {f(v['LSM s.e.'], 3)}", f(v["early-exercise premium"], 3)]
            for k, v in am.items()
        ],
    )

    pr = r["pairs"]
    t["tab_pairs"] = table(
        "lrrrrr",
        ["Strategy", hdr(r"Ann.\ net", "return"), hdr(r"Ann.", "vol"), hdr("Sharpe", r"$\pm$ s.e."), hdr("Max", "drawdown"), hdr(r"$\beta$ to", "NIFTY")],
        [
            [esc(k).replace("+/-2 sd", r"$\pm2\sigma$"), pct(v["ann_return"]), pct(v["ann_vol"]), f"{f(v['sharpe'], 2)} $\\pm$ {f(v['sharpe_se'], 2)}", pct(v["max_drawdown"]), f(v["beta to NIFTY"], 2)]
            for k, v in pr.items()
        ],
    )
    ab = r["pairs_ablation"]
    t["tab_ablation"] = table(
        "lrr",
        [hdr("Spread mean,", "stop-loss", align="l"), hdr("Optimal bands", "Sharpe"), hdr(r"$\pm2\sigma$ rule", "Sharpe")],
        [[esc(k), f(v["optimal Sharpe"], 2), f(v["+/-2 sd Sharpe"], 2)] for k, v in ab.items()],
    )
    se_ = r["pairs_sensitivity"]
    rows = []
    for k, v in se_.items():
        if k.startswith("r ="):
            rows.append([f"$r = {k.split('=')[1].strip()}$", f(v["optimal Sharpe"], 2), intc(v["trades"]), f(v["mean entry (sd)"], 2), f(v["mean exit (sd)"], 2)])
    t["tab_sens_r"] = table(
        "lrrrr",
        [hdr("Discount", "rate", align="l"), hdr("Optimal", "Sharpe"), "Trades", hdr("Mean entry", "(sd)"), hdr("Mean exit", "(sd)")],
        rows,
    )
    rows = [[esc(k.replace("cost ", "")), f(v["optimal Sharpe"], 2), f(v["+/-2 sd Sharpe"], 2)] for k, v in se_.items() if k.startswith("cost")]
    t["tab_sens_cost"] = table("lrr", [hdr("Cost", "per leg", align="l"), hdr("Optimal", "Sharpe"), hdr(r"$\pm2\sigma$", "Sharpe")], rows)
    t["tab_pairs_top"] = table(
        "lrrr",
        ["Pair", hdr("Windows", "selected"), hdr("Median half-life", "(days)"), hdr("Median", "hedge ratio")],
        [[esc(p["pair"]), intc(p["windows"]), f(p["half_life"], 1), f(p["hedge"], 2)] for p in r["pairs_top"]],
    )
    return t


def find_pdflatex() -> str:
    exe = shutil.which("pdflatex")
    if exe:
        return exe
    if MIKTEX.exists():
        return str(MIKTEX)
    sys.exit("pdflatex not found: install MiKTeX (Windows) or TeX Live, or compile docs/guide/guide.tex on Overleaf.")


def main() -> None:
    if not RESULTS.exists():
        sys.exit("reports/results.json missing: run `python scripts/run_all.py` first")
    r = json.loads(RESULTS.read_text())
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / "numbers.tex").write_text("% generated by scripts/build_guide.py - do not edit\n" + build_macros(r), encoding="utf-8")
    for name, body in build_tables(r).items():
        (GEN / f"{name}.tex").write_text("% generated by scripts/build_guide.py - do not edit\n" + body, encoding="utf-8")

    exe = find_pdflatex()
    for run in (1, 2):
        proc = subprocess.run(
            [exe, "-interaction=nonstopmode", "-halt-on-error", "guide.tex"],
            cwd=GUIDE,
            capture_output=True,
            text=True,
            errors="replace",
        )
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            sys.exit(f"pdflatex failed on pass {run}; see docs/guide/guide.log")
    problems = layout_problems((GUIDE / "guide.log").read_text(encoding="latin-1"))
    for ext in (".aux", ".out", ".toc", ".log"):
        (GUIDE / f"guide{ext}").unlink(missing_ok=True)
    print(f"Built {GUIDE / 'guide.pdf'}")
    for p in problems:
        print(f"  warning: {p}")


def layout_problems(log: str) -> list[str]:
    """Lines that stick into the margin and broken cross-references, from the final LaTeX pass."""
    out = [
        f"text {m.group(1)}pt too wide {m.group(2)} (shorten it or let it wrap)"
        for m in re.finditer(r"Overfull \\hbox \(([\d.]+)pt too wide\) (in .*?lines? [\d-]+)", log)
        if float(m.group(1)) > 2.0
    ]
    out += sorted(set(re.findall(r"LaTeX Warning: (Reference `[^']+' on page \d+ undefined)", log)))
    out += sorted(set(re.findall(r"LaTeX Warning: (Citation `[^']+' on page \d+ undefined)", log)))
    return out


if __name__ == "__main__":
    main()
