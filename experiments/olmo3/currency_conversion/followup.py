"""S10 separate exploratory replication. Reuse frozen numerical scoring."""

import argparse
import csv
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import study as s
from audit import parse_question

OUT = s.OUT / "units"
SEED = 1214632
MODES = ("equation_dollars", "equation_cents")


def generate():
    # Retain the sentence templates and label assignments, redraw all prices.
    rng = random.Random(SEED)
    source = s.validate()
    old = s.V1 | {(r["total"], r["gap"]) for r in source}
    rows = []
    for q in source * 4:
        bounds = s.SCALES[q["scale"]]
        while True:
            small, gap = rng.randint(*bounds), rng.randint(*bounds)
            total = 2 * small + gap
            if (total, gap) not in old:
                old.add((total, gap))
                break
        amounts = {s.money(q["total"]): s.money(total), s.money(q["gap"]): s.money(gap)}
        question = re.sub(r"\$[0-9]+\.[0-9]{2}", lambda m: amounts[m[0]], q["question"])
        rows.append(dict(q, frame=q["item"], total=total, gap=gap, question=question))
    rng.shuffle(rows)
    return [dict(q, item=i) for i, q in enumerate(rows, 1)]


def message(q, mode):
    text = s.prompt(q, "equation")
    if mode == "equation_cents":
        # Each monetary literal is transformed without access to other amounts.
        def to_cents(m):
            return str(int(m[1] + m[2])) + " cents"
        text, replacements = re.subn(r"\$([0-9]+)\.([0-9]{2})", to_cents, text)
        assert replacements == 2
    return text


def freeze():
    with (HERE / "questions.jsonl").open("x", encoding="utf-8") as f:
        for q in generate():
            print(s.dump(q), file=f)
    manifest = dict(frozen_utc=s.now(), files={
        x: s.sha(HERE / x) for x in ("questions.jsonl", "protocol.md", "followup.py",
                                     "run.sh", "../frozen.json", "../audit.py")})
    with (HERE / "frozen.json").open("x") as f:
        print(json.dumps(manifest, indent=2), file=f)
    print(manifest)


def validate():
    frozen = json.loads((HERE / "frozen.json").read_text())
    for path, digest in frozen["files"].items():
        if s.sha(HERE / path) != digest:
            raise ValueError(f"Frozen input changed: {path}")
    qs = s.read_jsonl(HERE / "questions.jsonl")
    assert len(qs) == 192 and qs == generate()
    for q in qs:
        assert q["total"] > q["gap"] > 0
        normalized = message(q, MODES[1])
        assert re.sub(r"(\d+) cents", lambda m: s.money(int(m[1])), normalized) == message(q, MODES[0])
    tasks = [(q, mode) for q in qs for mode in MODES]
    random.Random(SEED + 1).shuffle(tasks)
    return qs, tasks


def infer(jobs):
    from jinja2 import Environment, StrictUndefined
    props = s.api("/props")
    assert Path(props["model_path"]).name == "instruct.gguf" and props["total_slots"] == 4
    models = s.ROOT / "models"
    assert s.sha(models / "instruct.gguf") == s.MODEL_SHA
    assert s.sha(models / "instruct.jinja") == s.TEMPLATE_SHA
    template = Environment(undefined=StrictUndefined).from_string(
        (models / "instruct.jinja").read_text())
    config = json.loads((models / "instruct_config.json").read_text())

    def ask(job):
        q, mode = job
        request = template.render(messages=[dict(role="user", content=message(q, mode))],
                                  tools=None, eos_token=config["eos_token"],
                                  add_generation_prompt=True)
        started = s.now()
        stamp = time.monotonic()
        raw = s.api("/completion", dict(prompt=request, **s.PARAMS))
        elapsed = time.monotonic() - stamp
        assert raw["model"] == "instruct" and raw["stop"]
        visible = raw["content"].rpartition("</think>")[2].partition("<think>")[0].strip()
        return dict(item=q["item"], mode=mode, prompt=request, output=visible,
                    started_utc=started, elapsed_s=round(elapsed, 5),
                    **{k: raw[k] for k in ("tokens_predicted", "tokens_evaluated",
                                            "stop_type", "stopping_word", "truncated")})

    metadata = dict(started_utc=s.now(), model_sha256=s.MODEL_SHA,
                    template_sha256=s.TEMPLATE_SHA, protocol_manifest_sha256=s.sha(HERE / "frozen.json"),
                    params=s.PARAMS, server_build=props.get("build_info"), workers=4,
                    endpoint="http://127.0.0.1:18630/completion")
    with (OUT / "responses.jsonl").open("x", encoding="utf-8") as f:
        (OUT / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, response in enumerate(pool.map(ask, jobs), 1):
                print(s.dump(response), file=f, flush=True)
                if i % 24 == 0:
                    print(i, s.now(), flush=True)


def table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rescore(qs, jobs):
    metadata = json.loads((OUT / "run.json").read_text())
    assert metadata["params"] == s.PARAMS and metadata["model_sha256"] == s.MODEL_SHA
    assert metadata["template_sha256"] == s.TEMPLATE_SHA
    assert metadata["protocol_manifest_sha256"] == s.sha(HERE / "frozen.json")
    assert json.loads((HERE / "frozen.json").read_text())["frozen_utc"] < metadata["started_utc"]
    entries = s.read_jsonl(OUT / "responses.jsonl")
    log = {(r["item"], r["mode"]): r for r in entries}
    assert len(log) == len(entries) == 384
    for (q, mode), r in zip(jobs, entries, strict=True):
        assert (r["item"], r["mode"]) == (q["item"], mode)
        assert r["prompt"].endswith("<|im_start|>user\n" + message(q, mode)
                                     + "<|im_end|>\n<|im_start|>assistant\n")
        assert r["stop_type"] in ("limit", "word", "eos")
        assert r["tokens_predicted"] > 0 and r["tokens_evaluated"] > 0
        assert not re.search("</?think>", r["output"])
        prices, target = parse_question(q["question"])
        assert prices[target] == s.expected(q)
    data = {k: [s.grade(q, k, log) for q in qs] for k in MODES}
    results = [dict(mode=k, **s.summary(v)) for k, v in data.items()]
    pair = s.compare(*data.values())
    # Resample blocks of four, retaining both prompt variants in each draw.
    changes = {k: [] for k in range(1, 49)}
    for q, left, right in zip(qs, *data.values(), strict=True):
        changes[q["frame"]].append(int(right["correct"]) - int(left["correct"]))
    assert all(len(v) == 4 for v in changes.values())
    counts = [sum(v) for v in changes.values()]
    rng = random.Random(SEED + 2)
    deltas = sorted(100*sum(rng.choices(counts, k=48))/192 for _ in range(10000))
    pair.update(frame_bootstrap_95_pp=[deltas[249], deltas[9749]], frame_count=48)
    table("summary.csv", results)
    table("scores.csv", [r for group in data.values() for r in group])
    (OUT / "paired.json").write_text(json.dumps(pair, indent=2) + "\n")
    print(json.dumps(results + [pair], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "infer", "rescore"])
    action = parser.parse_args().action
    if action == "freeze":
        freeze()
    else:
        items, tasks = validate()
        if action == "infer":
            infer(tasks)
        rescore(items, tasks)
