"""Using evalkit from Python (notebooks, training loops) instead of YAML.

Run: python examples/python_api.py   (add WANDB_API_KEY to also log to W&B)
"""
import os

from evalkit import Dataset, Evaluator, LocalTracker, WandbTracker, WeaveTracker, build_scorer, gate

data = Dataset.from_list([
    {"id": "q1", "inputs": {"question": "2+2"}, "expected": "4", "tags": ["arith"]},
    {"id": "q2", "inputs": {"question": "10% of 50"}, "expected": "5", "tags": ["percent"]},
    {"id": "q3", "inputs": {"question": "half of 9"}, "expected": "4.5", "tags": ["arith"]},
], name="toy-math")


def my_model(inputs: dict) -> str:  # replace with your LLM / agent / classifier call
    return {"2+2": "4", "10% of 50": "Final answer: 5", "half of 9": "4"}[inputs["question"]]


trackers = [LocalTracker("eval_results")]
if os.getenv("WANDB_API_KEY"):
    trackers += [WeaveTracker("evalkit-demo"), WandbTracker("evalkit-demo")]

result = Evaluator("toy-math", data, my_model, [build_scorer("numeric_match")], trackers=trackers).run()
print(f"pass rate: {result.metrics['pass_rate']:.0%}")
for r in result.failures():
    print("FAILED", r.example_id, "expected", r.expected, "got", r.output)
print(gate(result, thresholds={"numeric_match/correct": 0.9}).markdown())
