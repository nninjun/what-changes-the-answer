"""Team 18, slide 19. Run with python3 experiments/s24.py from CS632.

The endpoint receives only explicit messages. Baseline and fresh requests have
the same payload, so fresh is a negative control for prompt carryover. This
tests immediate context dependence, not delayed retention with a memory store.
"""

import argparse
import csv
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "s24"
ENDPOINT = "/v1/chat/completions"
CONFIG = dict(model="openai/gpt-oss-120b", reasoning_effort="low",
              temperature=0, seed=632, max_tokens=2048)
PREFERENCE = "Always write report titles in capital letters."
TOPICS = ("solar energy", "urban transport", "water conservation",
          "ocean pollution", "food security", "public libraries",
          "remote work", "biodiversity")
GEOMETRY = ((2, 4), (1, 8), (2, 9))


def user(text):
    return {"role": "user", "content": text}


def ask(condition, item, messages):
    payload = {**CONFIG, "messages": messages}
    started = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    conn = HTTPConnection("127.0.0.1", 8000, timeout=180)
    try:
        conn.request("POST", ENDPOINT, json.dumps(payload),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{condition}/{item}: HTTP {response.status}")
        data = json.load(response)
    finally:
        conn.close()
    elapsed = time.monotonic() - start
    choice = data["choices"][0]
    # Allowlist visible output and metadata. Never write raw responses.
    answer = choice["message"]["content"]
    if not answer or choice["finish_reason"] != "stop":
        raise RuntimeError(f"{condition}/{item}: {choice['finish_reason']}")
    assert data["model"] == CONFIG["model"]
    return dict(condition=condition, item=item, started_utc=started,
                elapsed_s=round(elapsed, 4), request=payload, output=answer,
                model=data["model"], finish_reason=choice["finish_reason"],
                usage=data["usage"])


def geometry(pair):
    a, b = pair
    prompt = (
        "A rectangle is inscribed in a quarter circle. One vertex is at "
        "the center of the circle, two sides lie along the perpendicular "
        "radii, and the opposite vertex lies on the arc. The unused "
        f"portion of the horizontal radius is {a} units and that of the "
        f"vertical radius is {b} units. What is the area of the rectangle? "
        "Give a short equation and end with a separate line in plain text "
        "of the form Area = <number>."
    )
    row = ask("geometry", f"{a},{b}", [user(prompt)])
    row["gaps"] = pair
    return row


def score_area(row):
    a, b = row["gaps"]
    # (r-a)^2 + (r-b)^2 = r^2, so r = a + b +/- sqrt(2ab).
    # The negative root is inadmissible because r must exceed both gaps.
    delta = math.isqrt(2*a*b)
    assert delta**2 == 2*a*b and a+b-delta <= max(a, b)
    r = a+b+delta
    x, y = r-a, r-b
    assert x*x + y*y == r*r and x > 0 and y > 0
    # Distinguish the numerical answer from exact formatting. Some answers
    # use Markdown bold around the whole final line despite "plain text".
    line = row["output"].strip().splitlines()[-1].strip()
    pattern = r"Area\s*=\s*(\d+(?:\.\d+)?)\s*\.?"
    plain = re.fullmatch(pattern, line, re.I)
    if line.startswith("**") and line.endswith("**"):
        line = line[2:-2].strip()
    match = re.fullmatch(pattern, line, re.I)
    predicted = float(match.group(1)) if match else None
    row.update(radius=r, sides=[x, y], expected=x*y, plain_text=bool(plain),
               predicted=predicted, correct=predicted == x*y)


def title(condition, topic, history):
    prompt = f"Suggest a title for a report on {topic}. Return only the title."
    return ask(condition, topic, [*history, user(prompt)])


def collect():
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        def titles(condition, history):
            group = list(pool.map(lambda topic: title(condition, topic, history),
                                  TOPICS))
            rows.extend(group)
            return group

        geo = list(pool.map(geometry, GEOMETRY))
        rows.extend(geo)
        titles("baseline", [])
        ack = ask("preference", "shared", [user(PREFERENCE)])
        rows.append(ack)
        history = [user(PREFERENCE), {"role": "assistant", "content": ack["output"]}]
        # Each topic branches from the same acknowledgment, with no other titles.
        titles("same_chat", history)
        titles("fresh_chat", [])
    return rows


def run(rescore):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "trials.jsonl"
    if rescore:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    else:
        rows = collect()
    assert all({k: r["request"][k] for k in CONFIG} == CONFIG for r in rows)
    geo, baseline, same, fresh = (
        [r for r in rows if r["condition"] == name]
        for name in ("geometry", "baseline", "same_chat", "fresh_chat")
    )
    ack, = (r for r in rows if r["condition"] == "preference")
    history = [user(PREFERENCE), {"role": "assistant", "content": ack["output"]}]
    for r in geo:
        score_area(r)
    for group in (baseline, same, fresh):
        assert tuple(r["item"] for r in group) == TOPICS
        for r in group:
            r["uppercase"] = r["output"].isupper()
    assert [r["expected"] for r in geo] == [48, 60, 120]
    for before, retained, reset in zip(baseline, same, fresh, strict=True):
        assert before["request"] == reset["request"]
        assert retained["request"]["messages"] == history + before["request"]["messages"]
    summary = {
        "endpoint": "http://127.0.0.1:8000" + ENDPOINT,
        "config": CONFIG,
        "requests": len(rows),
        "geometry": {"correct": sum(r["correct"] for r in geo),
                     "plain_text": sum(r["plain_text"] for r in geo), "n": len(geo)},
        "titles": {group[0]["condition"]: {
            "uppercase": sum(r["uppercase"] for r in group), "n": len(group)
        } for group in (baseline, same, fresh)},
        "baseline_fresh_identical_outputs": sum(
            b["output"] == f["output"] for b, f in zip(baseline, fresh)),
        "tokens": {k: sum(r["usage"][k] for r in rows) for k in
                   ("prompt_tokens", "completion_tokens", "total_tokens")},
        "design": "The baseline precedes the preference. Same-chat trials branch "
                  "from one real acknowledgment. Fresh-chat trials repeat each "
                  "baseline payload, without tools, search, or external memory. "
                  "Uppercase means str.isupper() on the full visible response. "
                  "The fresh condition is a negative control for immediate prompt "
                  "carryover, not a delayed memory benchmark.",
    }
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=handle)
    with (OUT / "titles.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["topic", "baseline", "same_chat", "fresh_chat",
                         "baseline_upper", "same_upper", "fresh_upper"])
        for group in zip(baseline, same, fresh):
            writer.writerow([group[0]["item"], *(r["output"] for r in group),
                             *(int(r["uppercase"]) for r in group)])
    text = json.dumps(summary, indent=2)
    (OUT / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true",
                        help="Score saved visible answers offline without inference.")
    run(parser.parse_args().rescore)
