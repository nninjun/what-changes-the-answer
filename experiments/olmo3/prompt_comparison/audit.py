"""Independent checks and descriptive diagnostics. Run after study.py rescore.

No model requests or changes to the frozen grades. This post-run audit
reconstructs both reference prices from the English question and reports
the cost of retries separately from the cost of the initial proposal.
"""
import csv
import json
import re
from collections import Counter
from decimal import Decimal

from study import HERE, OUT, read_jsonl, sha


def parse_question(question):
    a, b, total = re.search(
        r"The (\w+) and the (\w+) cost \$([0-9]+\.[0-9]{2}) in total\.", question
    ).groups()
    x, gap, direction, y = re.search(
        r"The (\w+) costs \$([0-9]+\.[0-9]{2}) (more|less) than the (\w+)\.", question
    ).groups()
    target = re.search(r"How much is the (\w+)\?$", question)[1]
    assert x != y and {x, y} == {a, b} and target in (x, y)
    delta = Decimal(gap) * (1 if direction == "more" else -1)
    left = 50 * (Decimal(total) + delta)
    right = 50 * (Decimal(total) - delta)
    assert int(left) == left > 0 and int(right) == right > 0
    return {x: int(left), y: int(right)}, target


def read_scores():
    with (OUT / "scores.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def audit():
    questions = read_jsonl(HERE / "questions.jsonl")
    by_id = {q["item"]: parse_question(q["question"]) for q in questions}
    for q in questions:
        prices, target = by_id[q["item"]]
        assert q["target"] == target and prices[q["high"]] > prices[q["low"]]
        assert set(q["labels"]) == set(prices)
    answers = read_jsonl(OUT / "responses.jsonl")
    log = {(r["item"], r["mode"]): r for r in answers}
    assert len(log) == len(answers)
    scores = read_scores()
    assert len(scores) == 48 * 5
    diagnostics = {}
    for mode in ("direct", "equation", "cents", "pair", "verified"):
        subset = [r for r in scores if r["mode"] == mode]
        assert {int(r["item"]) for r in subset} == set(by_id) and len(subset) == 48
        failures, raw_error_ids, parser_error_ids = Counter(), [], []
        for r in subset:
            i = int(r["item"])
            prices, target = by_id[i]
            assert prices[target] == int(r["expected_cents"])
            selected = [log[i, "pair" if mode == "verified" else mode]]
            if mode == "verified" and (i, "retry") in log:
                selected.append(log[i, "retry"])
            assert len(selected) == int(r["calls"])
            assert sum(c["tokens_predicted"] for c in selected) == int(r["generated_tokens"])
            assert sum(c["tokens_evaluated"] for c in selected) == int(r["prompt_tokens"])
            if r["failures"]:
                failures.update(r["failures"].split(" | "))
            if r["raw_correct"] == "False":
                raw_error_ids.append(i)
            if r["predicted_cents"] == "":
                parser_error_ids.append(i)
            if mode == "verified" and r["outcome"] != "rejected":
                assert r["correct"] == "True" and not r["failures"]
        diagnostics[mode] = dict(outcome=Counter(r["outcome"] for r in subset),
                                 failed_checks=failures, raw_error_items=raw_error_ids,
                                 unparsed_items=parser_error_ids)
    cost = {}
    for stage in ("direct", "equation", "cents", "pair", "retry"):
        subset = [r for r in answers if r["mode"] == stage]
        cost[stage] = dict(requests=len(subset),
                           input_tokens=sum(r["tokens_evaluated"] for r in subset),
                           output_tokens=sum(r["tokens_predicted"] for r in subset))
    result = dict(questions_reparsed=len(by_id), calls=len(answers),
                  responses_sha256=sha(OUT / "responses.jsonl"),
                  cost_by_request_type=cost, diagnoses=diagnostics)
    text = json.dumps(result, indent=2)
    (OUT / "audit.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    audit()
