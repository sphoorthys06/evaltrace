"""Stand-in for the service-desk ticket classifier.

Swap `predict` for your real model, for example:

    from transformers import pipeline
    clf = pipeline("text-classification", model="checkpoints/distilbert-tickets")
    def predict(inputs): return clf(inputs["text"])[0]["label"]
"""
KEYWORDS = {
    "access": ["log in", "login", "locked", "access", "mfa", "password", "admin rights"],
    "hardware": ["laptop", "keyboard", "dock", "printer", "battery", "mouse", "screen"],
    "software": ["excel", "outlook", "install", "teams", "zoom", "acrobat", "crash"],
    "network": ["wifi", "internet", "dns", "ethernet", "latency", "reach", "slow"],
    "billing": ["charged", "invoice", "refund", "credit card", "purchase order", "cost center"],
}


def predict(inputs: dict) -> str:
    text = inputs["text"].lower()
    scores = {lab: sum(k in text for k in kws) for lab, kws in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "software"
