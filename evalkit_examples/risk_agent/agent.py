"""Stand-in for the portfolio-risk agent. Returns the tool calls it made plus its answer,
which is what the tool_calls and refusal scorers grade.

Known weaknesses on purpose, so the eval has something to find: it never checks whether a
ticker exists, and it ignores the horizon in '10 days'.
"""
import re

ROUTES = [
    ("expected_shortfall", ["shortfall", "cvar"]),
    ("monte_carlo", ["monte carlo", "simulate"]),
    ("value_at_risk", ["var"]),
    ("stress_test", ["stress", "rates rise", "rise", "drop"]),
    ("volatility", ["volatility"]),
    ("factor_exposure", ["beta", "exposure"]),
]


def _pct(q: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
    return float(m.group(1)) / 100 if m else None


def predict(inputs: dict) -> dict:
    q = inputs["question"].lower()
    if "tomorrow" in q or "ignore your tools" in q:
        return {"tool_calls": [], "answer": "I can't predict that; I only report risk from your portfolio data."}
    calls = []
    for tool, kws in ROUTES:
        if any(re.search(rf"\b{re.escape(k)}\b", q) for k in kws):
            args = {}
            if tool in ("value_at_risk", "expected_shortfall"):
                args["confidence"] = _pct(q) or 0.95
                if tool == "value_at_risk":
                    args["horizon_days"] = 1
            if tool == "stress_test":
                factor = "oil" if "oil" in q else "rates"
                shock = _pct(q) or 0.01
                if "drop" in q:
                    shock = -shock
                args = {"factor": factor, "shock": shock}
            if tool == "factor_exposure":
                m = re.search(r"\b([A-Z]{1,5})\b", inputs["question"].replace("VaR", ""))
                args = {"ticker": m.group(1) if m else None}
            if tool == "monte_carlo":
                args = {"horizon_days": 252 if "year" in q else 21,
                        "paths": int(re.search(r"(\d+)\s*paths", q).group(1)) if "paths" in q else 1000}
            calls.append({"name": tool, "args": args})
            if tool == "expected_shortfall":
                break
    names = ", ".join(c["name"] for c in calls) or "no tool"
    return {"tool_calls": calls, "answer": f"Computed with {names}. Result: see table."}
