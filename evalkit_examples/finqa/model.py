"""Stand-in for the financial-reasoning LLM. It answers in 'Final answer: X' form and
reports token usage, the way a real API wrapper would.

v1 has a realistic bug: it drops the sign on decreases. v2 fixes it. Run both and let the
gate show the difference:

    evalkit run eval.yaml --save-baseline                 # v1 baseline
    evalkit run eval.yaml --set target_kwargs.version=v2  # candidate
"""
import random
import time

from evalkit import Response

PRICE_IN, PRICE_OUT = 1e-6, 5e-6  # $ per token, illustrative


def predict(inputs: dict, version: str = "v1") -> Response:
    f = inputs["facts"]
    a, b, op = f["a"], f["b"], f["op"]
    time.sleep(random.uniform(0.005, 0.02))
    if op == "growth":
        v, pct = (b - a) / a * 100, True
    elif op == "ratio":
        v, pct = a / b * 100, True
    elif op == "ratio_raw":
        v, pct = a / b, False
    else:
        v, pct = b - a, False
    if version == "v1" and not pct:
        v = abs(v)  # the bug
    text = f"Step 1: compute from {a} and {b}.\nFinal answer: {round(v, 2)}{'%' if pct else ''}"
    tin, tout = 180 + len(inputs["question"]) // 4, 40
    return Response(text, cost_usd=tin * PRICE_IN + tout * PRICE_OUT, input_tokens=tin, output_tokens=tout)
