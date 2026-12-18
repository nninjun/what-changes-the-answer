"""S10 prospective prompt comparison. See protocol.md for the frozen design."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "results/v2/s10"
SEED = 6322026
FIRST = ("direct", "equation", "cents", "pair")
ARMS = (*FIRST, "verified")
MODEL_SHA = "c50c55bd9d0d120987d4d1536daf8ae9b7a3ac682c81c9ef875c374921944bf8"
TEMPLATE_SHA = "f5186d42d99c8a0445d37fd8a6c7ccf07fe3e24a29ce622d8bd245da9507b12b"
PARAMS = dict(n_predict=4096, temperature=0, seed=632, stream=False,
              cache_prompt=False, stop=["<|im_end|>", "<|endoftext|>"])
ITEMS = [
    ("scarf", "hat"), ("vase", "bowl"), ("ring", "watch"), ("print", "poster"),
    ("book", "map"), ("game", "puzzle"), ("shirt", "jacket"), ("lamp", "clock"),
]
SCALES = {"small": (1, 999), "middle": (1000, 9999), "large": (10000, 99999)}
V1 = {(110, 100), (150, 100), (320, 200), (450, 300), (137, 99), (246, 128),
      (365, 227), (503, 497), (1685, 1201), (5091, 2825), (10764, 4388),
      (29827, 29799)}


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def money(n):
    return "$" + f"{n//100}.{n%100:02d}"


def generate():
    rng = random.Random(SEED)
    rows = []
    used = V1.copy()
    for scale, bounds in SCALES.items():
        pairs = ITEMS + [pair[::-1] for pair in ITEMS]
        rng.shuffle(pairs)
        for (sum_first, more, high_first, ask_high), (hi, lo) in zip(
                itertools.product((False, True), repeat=4), pairs, strict=True):
            while True:
                low, gap = rng.randint(*bounds), rng.randint(*bounds)
                total = 2 * low + gap
                if (total, gap) not in used:
                    used.add((total, gap))
                    break
            a, b = (hi, lo) if high_first else (lo, hi)
            target = hi if ask_high else lo
            sum_clause = f"The {a} and the {b} cost {money(total)} in total."
            gap_clause = (f"The {hi} costs {money(gap)} more than the {lo}."
                          if more else f"The {lo} costs {money(gap)} less than the {hi}.")
            clauses = [sum_clause, gap_clause] if sum_first else [gap_clause, sum_clause]
            question = " ".join(clauses + [f"How much is the {target}?"])
            rows.append(dict(scale=scale, total=total, gap=gap, high=hi, low=lo,
                             relation="more" if more else "less",
                             clause_order="sum_first" if sum_first else "gap_first",
                             item_order="high_first" if high_first else "low_first",
                             asked="higher" if ask_high else "lower",
                             target=target, question=question, labels=[a, b]))
    rng.shuffle(rows)
    return [dict(item=i, **q) for i, q in enumerate(rows, 1)]


def prompt(q, mode, errors=()):
    text = q["question"]
    equation = f"Write and solve an equation for the price of the {q['target']} first."
    cents = ("Convert the total and the difference to integer cents before "
             "writing the equation. Use integer cents throughout.")
    if mode in ("pair", "retry"):
        a, b = q["labels"]
        if mode == "retry":
            text += ("\nA previous proposal failed these checks: " + ", ".join(errors)
                     + ". Start over from the question.\n" + cents + "\n" + equation
                     + "\nCheck both prices against the total and the stated difference.")
        else:
            text += "\nGive only the three requested lines, without explanation."
        text += ("\nEnd with both prices and the answer to the question on three "
                 "separate lines in exactly this format, with no digit separators."
                 f"\n{a}: <integer> cents\n{b}: <integer> cents")
    else:
        if mode == "cents":
            text += "\n" + cents
        if mode in ("equation", "cents"):
            text += "\n" + equation
        text += ("\nWrite your final answer on a separate line in exactly "
                 "this format, with no digit separators.")
    return text + "\nAnswer: <integer> cents"


def labelled(line, name):
    clean = line.strip().replace("**", "").strip(chr(96))
    match = re.fullmatch(
        re.escape(name) + r"\s*:\s*([0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\s+cents?)?\.?",
        clean, re.IGNORECASE)
    return int(match[1].replace(",", "")) if match else None


def answer(text):
    # Same numerical rule as the v1 exploratory run.
    text = text.strip()
    value = labelled(text.split("\n")[-1], "Answer")
    if value is not None:
        return value
    final = text.removesuffix(r"\]").strip()
    box = re.search(r"\\boxed\{(?:Answer:\s*)?([0-9]+)(?:\s+cents?)?\}(?:\\\))?(?:\s+cents?)?\.?$",
                    final, re.IGNORECASE)
    if box:
        return int(box[1])
    return int(final) if re.fullmatch(r"[0-9]+", final) else None


def checks(q, text):
    """Evaluate a proposed pair. Only binary check names reach the retry."""
    lines = [x for x in text.splitlines() if x.strip()]
    if len(lines) < 3:
        return ["labels or format"]
    values = {}
    for name in q["labels"]:
        proposed = [labelled(line, name) for line in lines[-3:-1]]
        found = [n for n in proposed if n is not None]
        if len(found) != 1:
            return ["labels or format"]
        values[name] = found[0]
    target = labelled(lines[-1], "Answer")
    if target is None:
        return ["labels or format"]
    errors = []
    if values[q["high"]] + values[q["low"]] != q["total"]:
        errors.append("total")
    if values[q["high"]] - values[q["low"]] != q["gap"]:
        errors.append("signed difference")
    if target != values[q["target"]]:
        errors.append("answer label")
    return errors


def freeze():
    path = HERE / "questions.jsonl"
    with path.open("x", encoding="utf-8") as f:
        for row in generate():
            print(dump(row), file=f)
    manifest = dict(frozen_utc=now(), files={
        name: sha(HERE / name) for name in
        ("questions.jsonl", "protocol.md", "study.py", "run.sh")})
    with (HERE / "frozen.json").open("x") as f:
        print(json.dumps(manifest, indent=2), file=f)
    print(manifest)


def validate():
    manifest = json.loads((HERE / "frozen.json").read_text())
    for name, expected in manifest["files"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    rows = read_jsonl(HERE / "questions.jsonl")
    assert len(rows) == 48 and rows == generate()
    assert len({(q["total"], q["gap"]) for q in rows} | V1) == len(V1) + 48
    return rows


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def api(path, body=None):
    conn = HTTPConnection("127.0.0.1", 18630, timeout=1800)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, dump(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(f"{path} HTTP {r.status}")
        return json.load(r)
    finally:
        conn.close()


def schedule(rows):
    tasks = [(q, mode, []) for q in rows for mode in FIRST]
    random.Random(SEED + 1).shuffle(tasks)
    return tasks


def retries(rows, log):
    tasks = []
    for q in rows:
        errors = checks(q, log[q["item"], "pair"]["output"])
        if errors:
            tasks.append((q, "retry", errors))
    return tasks


def infer(rows):
    from jinja2 import Environment, StrictUndefined
    props = api("/props")
    if Path(props["model_path"]).name != "instruct.gguf" or props["total_slots"] != 4:
        raise ValueError("Expected a four-slot local Olmo 3 Instruct server")
    models = ROOT / "models"
    if sha(models / "instruct.gguf") != MODEL_SHA or sha(models / "instruct.jinja") != TEMPLATE_SHA:
        raise ValueError("Incorrect GGUF or template")
    template = Environment(undefined=StrictUndefined).from_string(
        (models / "instruct.jinja").read_text())
    config = json.loads((models / "instruct_config.json").read_text())

    def ask(job):
        q, mode, failures = job
        message = prompt(q, mode, failures)
        request = template.render(messages=[dict(role="user", content=message)],
                                  tools=None, eos_token=config["eos_token"],
                                  add_generation_prompt=True)
        assert message in request and request.endswith("<|im_start|>assistant\n")
        started = now()
        stamp = time.monotonic()
        data = api("/completion", dict(prompt=request, **PARAMS))
        elapsed = time.monotonic() - stamp
        if data["model"] != "instruct" or not data["stop"]:
            raise RuntimeError(f"Unexpected server response at {q['item']}, {mode}")
        visible = data["content"].rpartition("</think>")[2].partition("<think>")[0].strip()
        return dict(item=q["item"], mode=mode, prompt=request, output=visible,
                    started_utc=started, elapsed_s=round(elapsed, 5),
                    **{k: data[k] for k in ("tokens_predicted", "tokens_evaluated",
                                             "stop_type", "stopping_word", "truncated")})

    metadata = dict(started_utc=now(), model_sha256=MODEL_SHA, template_sha256=TEMPLATE_SHA,
                    protocol_manifest_sha256=sha(HERE / "frozen.json"), params=PARAMS,
                    server_build=props.get("build_info"), workers=4,
                    endpoint="http://127.0.0.1:18630/completion")
    log = {}
    with (OUT / "responses.jsonl").open("x", encoding="utf-8") as f:
        (OUT / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for phase in ("initial", "retry"):
                jobs = schedule(rows) if phase == "initial" else retries(rows, log)
                print(phase, len(jobs), flush=True)
                for i, entry in enumerate(pool.map(ask, jobs), 1):
                    log[entry["item"], entry["mode"]] = entry
                    print(dump(entry), file=f, flush=True)
                    if i % 24 == 0 or i == len(jobs):
                        print(phase, i, now(), flush=True)


def expected(q):
    lower, remainder = divmod(q["total"] - q["gap"], 2)
    assert lower > 0 and remainder == 0
    return lower + (q["gap"] if q["target"] == q["high"] else 0)


def grade(q, mode, log):
    item = q["item"]
    calls = [log[item, mode if mode != "verified" else "pair"]]
    if mode == "verified" and (item, "retry") in log:
        calls.append(log[item, "retry"])
    text = calls[-1]["output"]
    value = answer(text)
    failures = checks(q, text) if mode in ("pair", "verified") else []
    accepted = mode != "verified" or not failures
    gold = expected(q)
    if mode == "verified" and accepted:
        assert value == gold
    if not accepted:
        outcome = "rejected"
    elif value is None:
        outcome = "unparsed"
    elif value == gold:
        outcome = "correct"
    elif value == q["total"] - gold:
        outcome = "other_item"
    else:
        outcome = "wrong_value"
    return dict(item=item, mode=mode, scale=q["scale"], asked=q["asked"],
                relation=q["relation"], clause_order=q["clause_order"],
                item_order=q["item_order"], expected_cents=gold, predicted_cents=value,
                plain_text=bool(re.fullmatch(r"Answer: [0-9]+ cents", text.split("\n")[-1].strip())),
                outcome=outcome, correct=outcome == "correct", raw_correct=value == gold,
                failures=" | ".join(failures), calls=len(calls),
                prompt_tokens=sum(c["tokens_evaluated"] for c in calls),
                generated_tokens=sum(c["tokens_predicted"] for c in calls),
                limit=sum(c["stop_type"] == "limit" for c in calls),
                truncated=sum(c["truncated"] for c in calls))


def summary(data):
    n = len(data)
    count = lambda key: sum(r[key] for r in data)
    generated = count("generated_tokens")
    return dict(n=n, correct=count("correct"), accuracy=count("correct") / n,
                raw_correct=count("raw_correct"), calls=count("calls"),
                failures=sum(bool(r["failures"]) for r in data),
                unparsed=sum(r["predicted_cents"] is None for r in data),
                plain_text=count("plain_text"), prompt_tokens=count("prompt_tokens"),
                generated_tokens=generated, mean_generated=generated / n,
                median_generated=statistics.median(r["generated_tokens"] for r in data),
                total_tokens=generated + count("prompt_tokens"),
                limit=count("limit"), truncated=count("truncated"))


def compare(base, proposed):
    pairs = list(zip(base, proposed, strict=True))
    assert all(x["item"] == y["item"] for x, y in pairs)
    wins = [x["item"] for x, y in pairs if y["correct"] and not x["correct"]]
    losses = [x["item"] for x, y in pairs if x["correct"] and not y["correct"]]
    k = len(wins) + len(losses)
    p = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(len(wins), len(losses))+1)) / 2**k)
    return dict(base=base[0]["mode"], proposed=proposed[0]["mode"],
                gained=len(wins), lost=len(losses), unchanged=len(pairs)-k,
                delta_pp=100 * (len(wins)-len(losses))/len(pairs),
                exact_p=p, gained_items=wins, lost_items=losses)


def csv_out(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rescore(rows):
    metadata = json.loads((OUT / "run.json").read_text())
    assert metadata["params"] == PARAMS and metadata["model_sha256"] == MODEL_SHA
    assert metadata["template_sha256"] == TEMPLATE_SHA
    assert metadata["protocol_manifest_sha256"] == sha(HERE / "frozen.json")
    assert json.loads((HERE / "frozen.json").read_text())["frozen_utc"] < metadata["started_utc"]
    entries = read_jsonl(OUT / "responses.jsonl")
    log = {(r["item"], r["mode"]): r for r in entries}
    assert len(log) == len(entries)
    jobs = schedule(rows) + retries(rows, log)
    for (q, mode, errors), entry in zip(jobs, entries, strict=True):
        assert entry["item"] == q["item"] and entry["mode"] == mode
        message = prompt(q, mode, errors)
        assert entry["prompt"].endswith("<|im_start|>user\n" + message +
                                        "<|im_end|>\n<|im_start|>assistant\n")
        assert entry["stop_type"] in ("limit", "word", "eos")
        assert entry["tokens_predicted"] > 0 and entry["tokens_evaluated"] > 0
        assert not re.search("</?think>", entry["output"])
    data = {key: [grade(q, key, log) for q in rows] for key in ARMS}
    scores = [dict(mode=k, **summary(v)) for k, v in data.items()]
    pairs = [compare(data[a], data[b]) for a, b in
             (("direct", "equation"), ("equation", "cents"),
              ("equation", "verified"), ("pair", "verified"), ("cents", "verified"))]
    subgroups = []
    for k, block in data.items():
        for field in ("scale", "asked", "relation", "clause_order", "item_order"):
            for level in sorted(set(r[field] for r in block)):
                subset = [r for r in block if r[field] == level]
                subgroups.append(dict(mode=k, field=field, level=level, **summary(subset)))
    csv_out("scores.csv", [r for group in data.values() for r in group])
    csv_out("summary.csv", scores)
    csv_out("subgroups.csv", subgroups)
    (OUT / "paired.json").write_text(json.dumps(pairs, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "infer", "rescore"])
    action = parser.parse_args().action
    if action == "freeze":
        freeze()
    else:
        frozen = validate()
        if action == "infer":
            infer(frozen)
        rescore(frozen)
