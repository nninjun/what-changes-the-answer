"""Team 4, slide 26. Run once per Olmo 3 model on the local llama-server.

python3 experiments/s10.py instruct
python3 experiments/s10.py think
python3 experiments/s10.py --rescore
Add --equation to each command for the follow-up condition.

Each call sends an independent conversation using the model's own chat
template. The shared token limit includes any thinking tokens. Only text
outside the thinking block is saved. Unparsed answers count as incorrect.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "results" / "s10"
TAGS = ("instruct", "think")
SETTINGS = dict(n_predict=4096, seed=632, temperature=0, stream=False,
                cache_prompt=False, stop=["<|im_end|>", "<|endoftext|>"])
# (sum, difference), both in cents. The first item is the slide's puzzle.
PAIRS = {
    "round": [(110, 100), (150, 100), (320, 200), (450, 300)],
    "nonround": [(137, 99), (246, 128), (365, 227), (503, 497)],
    "large": [(1685, 1201), (5091, 2825), (10764, 4388), (29827, 29799)],
}


def puzzles(equation=False):
    def money(cents):
        return f"${cents // 100}.{cents % 100:02d}"

    rows = []
    for group, cases in PAIRS.items():
        for total, gap in cases:
            ball, remainder = divmod(total - gap, 2)
            bat = ball + gap
            assert not remainder and 0 < ball < bat and bat + ball == total
            question = (
                f"A bat and a ball cost {money(total)} in total; the bat costs "
                f"{money(gap)} more than the ball. How much is the ball?"
            )
            if equation:
                question += "\nWrite and solve an equation for the price of the ball first."
            prompt = (question + "\nWrite your final answer on a separate line "
                      "in exactly this format, with no digit separators.\n"
                      "Answer: <integer> cents")
            rows.append(dict(item=len(rows) + 1, group=group, total_cents=total,
                             gap_cents=gap, expected_cents=ball, user_prompt=prompt))
    assert len(set(r["user_prompt"] for r in rows)) == len(rows) == 12
    return rows


def render(tag, equation=False):
    from jinja2 import Environment, StrictUndefined

    raw = (MODELS / f"{tag}.jinja").read_bytes()
    template = Environment(undefined=StrictUndefined).from_string(raw.decode())
    config = json.loads((MODELS / f"{tag}_config.json").read_text())
    rows = puzzles(equation)
    for row in rows:
        prompt = template.render(
            messages=[dict(role="user", content=row["user_prompt"])],
            tools=None, eos_token=config["eos_token"], add_generation_prompt=True,
        )
        suffix = "<|im_start|>assistant\n" + ("<think>" if tag == "think" else "")
        assert prompt.endswith(suffix) and prompt.count(row["user_prompt"]) == 1
        row.update(tag=tag, template_sha256=hashlib.sha256(raw).hexdigest(),
                   request=dict(prompt=prompt, **SETTINGS))
    return rows


def api(path, payload=None):
    conn = HTTPConnection("127.0.0.1", 18630, timeout=1800)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def verify_model(tag):
    props = api("/props")
    model_path = MODELS / f"{tag}.gguf"
    if Path(props["model_path"]).name != model_path.name:
        raise RuntimeError(f"Expected {model_path.name}, got {props['model_path']}")
    manifest = json.loads((MODELS / f"{tag}.json").read_text())
    layer, = [x for x in manifest["layers"]
              if x["mediaType"] == "application/vnd.ollama.image.model"]
    with model_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if layer["digest"] != "sha256:" + digest:
        raise RuntimeError(f"{model_path.name} and Ollama manifest do not match")
    return dict(model_sha256=digest, model_file=model_path.name,
                server_build=props.get("build_info"), slots=props.get("total_slots"))


def visible_answer(tag, text):
    # Think's opening marker is already in the prompt. A missing closing
    # marker means the response never reached the visible answer.
    if tag == "think" and "</think>" not in text:
        return ""
    if "</think>" in text:
        text = text.rpartition("</think>")[2]
    return text.partition("<think>")[0].strip()


def ask(row):
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    data = api("/completion", row["request"])
    elapsed = time.monotonic() - start
    if not data["stop"] or data["stop_type"] not in ("word", "limit", "eos"):
        raise RuntimeError(f"Incomplete response for item {row['item']}")
    row.update(started_utc=started, elapsed_s=round(elapsed, 4),
               output=visible_answer(row["tag"], data["content"]),
               **{k: data[k] for k in ("model", "stop_type", "stopping_word",
                                        "truncated", "tokens_predicted",
                                        "tokens_evaluated")})
    print(row["tag"], row["item"], row["tokens_predicted"], row["stop_type"],
          flush=True)
    return row


def score(row):
    line = row["output"].strip().split("\n")[-1].strip()
    plain = re.fullmatch(r"Answer: [0-9]+ cents", line)
    # The prompt specifies cents. Keep bare integers as numerical responses
    # and track adherence to the exact requested format independently.
    clean = line.replace("**", "").strip("`")
    match = re.fullmatch(
        r"Answer\s*:\s*([0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\s+cents?)?\.?",
        clean, re.IGNORECASE,
    )
    predicted = int(match[1].replace(",", "")) if match else None
    rule = "line" if match else "missing"
    if not match:
        # A single numerical box at the end may have only the display-math
        # closing delimiter on its last line. Never scan intermediate steps.
        final = row["output"].strip().removesuffix(r"\]").strip()
        box = re.search(r"\\boxed\{(?:Answer:\s*)?([0-9]+)(?:\s+cents?)?\}(?:\\\))?(?:\s+cents?)?\.?$",
                        final, re.IGNORECASE)
        if box:
            predicted, rule = int(box[1]), "box"
        elif re.fullmatch(r"[0-9]+", final):
            predicted, rule = int(final), "bare"
    row.update(plain_text=bool(plain), parsing=rule, predicted_cents=predicted,
               correct=predicted == row["expected_cents"])


def summarize(tag, rows):
    tokens = [r["tokens_predicted"] for r in rows]
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    return dict(tag=tag, n=n, correct=correct, accuracy=round(correct/n, 4),
                plain_text=sum(r["plain_text"] for r in rows),
                unparsed=sum(r["predicted_cents"] is None for r in rows),
                token_limit=sum(r["stop_type"] == "limit" for r in rows),
                context_truncated=sum(r["truncated"] for r in rows),
                total_tokens=sum(tokens), mean_tokens=round(statistics.mean(tokens), 2),
                median_tokens=statistics.median(tokens),
                median_elapsed_s=round(statistics.median(r["elapsed_s"] for r in rows), 4))


def run(tag, rescore, equation=False):
    out_dir = OUT/"equation" if equation else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name in TAGS:
        path = out_dir / f"{name}.jsonl"
        if name == tag and not rescore:
            metadata = verify_model(name)
            inputs = [dict(**p, **metadata) for p in render(name, equation)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(ask, inputs))
        elif path.exists() or name == tag:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            continue
        for expected, row in zip(puzzles(equation), rows, strict=True):
            assert all(row[k] == v for k, v in expected.items())
            assert row["tag"] == name and row["user_prompt"] in row["request"]["prompt"]
            assert all(row["request"][k] == v for k, v in SETTINGS.items())
            score(row)
        if name == tag or (rescore and not tag):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                    for r in rows), encoding="utf-8")
        summaries.append(summarize(name, rows))
    if not summaries:
        raise FileNotFoundError(f"No trial files in {OUT}")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", choices=TAGS)
    parser.add_argument("--rescore", action="store_true",
                        help="Re-score stored outputs offline, defaulting to both tags.")
    parser.add_argument("--equation", action="store_true", help="Run the follow-up prompt")
    args = parser.parse_args()
    if not args.tag and not args.rescore:
        parser.error("Choose instruct or think for inference.")
    run(args.tag, args.rescore, args.equation)
