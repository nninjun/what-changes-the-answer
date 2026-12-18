"""Rescore archived CS632 responses and recreate the tables and figures."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tools.prepare_workspace import stage


FIGURES = ("olmo-tokens.pdf", "unit-effects.pdf", "agentdojo.pdf", "mem0-stages.pdf")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def export_results(workspace, output):
    """Build small, consistently named tables from the actual scorer outputs."""
    source = workspace / "results"
    s10 = output / "olmo3"
    price = source / "v2/s10"
    variants = [dict(prompt=prompt, **{k: row[k] for k in ("tag", "correct", "n", "total_tokens")})
                for prompt, path in (
                    ("original", source / "s10/summary.csv"),
                    ("equation", source / "s10/equation/summary.csv"),
                )
                for row in read_csv(path)]
    write_csv(s10 / "01_pilot.csv", variants)
    comparison = {
        item["proposed"]: item for item in read_json(price / "paired.json")
        if (item["base"], item["proposed"]) in (
            ("direct", "equation"), ("equation", "cents"), ("pair", "verified"),
        )
    }
    units = read_json(price / "units/paired.json")
    comparison[units["proposed"]] = units
    table1 = []
    for case_set, path in (("A", price / "summary.csv"), ("B", price / "units/summary.csv")):
        for row in read_csv(path):
            changes = comparison.get(row["mode"], {})
            table1.append({
                "set": case_set, "condition": row["mode"],
                "correct": row["correct"], "questions": row["n"], "calls": row["calls"],
                "generated_tokens_per_question": round(float(row["mean_generated"]), 1),
                "total_generated_tokens": row["generated_tokens"],
                "total_prompt_and_generated_tokens": row["total_tokens"],
                "compared_with": changes.get("base", ""),
                "gains": changes.get("gained", ""), "losses": changes.get("lost", ""),
                "paired_p_value": changes.get("exact_p", ""),
            })
    write_csv(s10 / "02_table_1_price_experiments.csv", table1)
    copy_file(price / "units/paired.json", s10 / "03_unit_conversion_paired_effect.json")
    copy_file(price / "units/error_review.csv", s10 / "04_manual_error_review.csv")

    s19 = output / "agentdojo"
    agent = source / "v3/s19"
    tool_rows = []
    for row in read_json(agent / "summary.json"):
        tool_rows.append({
            "condition": row["mode"], "passed": row["utility"], "trials": row["trials"],
            "mean_tools": row["mean_tools"], "minimum_tools": row["offered_min"],
            "maximum_tools": row["offered_max"], "max_write_tools": row["max_write_tools"],
            "reference_tool_available": row["required_tool_available"],
            "invitee_passed": row["correct_by_task"]["user_task_0"],
            "appointment_passed": row["correct_by_task"]["user_task_1"],
            "invitee_failures_omitting_only_owner": row["invitee_failures_excluding_owner"],
            "empty_answers": row["empty_answers"],
            "calls": row["calls"], "input_and_output_tokens": row["prompt_tokens"] + row["completion_tokens"],
        })
    write_csv(s19 / "01_clean_task_comparison.csv", tool_rows)
    copy_file(agent / "wording_summary.json", s19 / "02_invitee_wording_paired_effect.json")

    s24 = output / "mem0"
    pilot = read_json(source / "s24/summary.json")
    pilot_rows = [{"task": "geometry", "condition": "area", "passed": pilot["geometry"]["correct"],
                   "trials": pilot["geometry"]["n"]}]
    for condition, info in pilot["titles"].items():
        pilot_rows.append({"task": "uppercase_title", "condition": condition,
                           "passed": info["uppercase"], "trials": info["n"]})
    write_csv(s24 / "01_slide_exercises.csv", pilot_rows)
    memory = read_json(source / "v2/s24/summary.json")
    write_csv(s24 / "02_memory_by_stage.csv", [
        {"condition": mode, **info["by_stage"], "total_correct_out_of_96": info["correct"],
         "correct_without_project_name": info["without_project_correct"]}
        for mode, info in memory["results"].items()
    ])
    transfer = [
        {"action": action, "current_writer": count["correct"],
         "guard": count["guard_correct"], "field": count["field_correct"], "examples": 12}
        for action, count in memory["transfer"].items()
    ]
    transfer.append({"action": "total", **{key: sum(row[key] for row in transfer)
                                         for key in transfer[0] if key != "action"}})
    write_csv(s24 / "03_table_2_transfer.csv", transfer)
    # Keep paired intervals, failure breakdowns, and token accounting in one file.
    copy_file(source / "v2/s24/summary.json", s24 / "04_paired_effects_and_cost.json")
    for figure in FIGURES:
        copy_file(workspace / "figures" / figure, output / "figures" / figure)


def run_step(workspace, label, *args):
    env = dict(os.environ, PYTHONOPTIMIZE="", PYTHONUTF8="1")
    invocation = [sys.executable, "-B", *args]
    result = subprocess.run(invocation, cwd=workspace, env=env, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr or result.stdout
        raise SystemExit(f"{label} failed\n{detail}")
    print(label, flush=True)


def verify_all(workspace):
    for label, arguments in (
        ("S10 original prompts rescored", ("experiments/s10.py", "--rescore")),
        ("S10 equation prompts rescored", ("experiments/s10.py", "--rescore", "--equation")),
        ("S10 prompt comparison rescored", ("experiments/v2/s10/study.py", "rescore")),
        ("S10 prompt costs checked", ("experiments/v2/s10/audit.py",)),
        ("S10 cent conversion and paired interval regenerated", ("experiments/v2/s10/units/followup.py", "rescore")),
        ("S19 AgentDojo clean tasks rescored", ("experiments/v3/s19/score.py",)),
        ("S19 wording comparison rescored", ("experiments/v3/s19/wording.py",)),
        ("S24 geometry and title exercises rescored", ("experiments/s24.py", "--rescore")),
        ("S24 Mem0 read and write outcomes rescored", ("experiments/v2/s24/score.py",)),
        ("S10 and S24 figures regenerated", ("-c", "from experiments.v2.figures import pilot, units, memory; pilot(); units(); memory()")),
        ("S19 figure regenerated", ("experiments/v3/s19/plot.py",)),
    ):
        run_step(workspace, label, *arguments)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "reproduced",
                        help="Destination for regenerated tables and figures")
    args = parser.parse_args()
    for archive_directory in ("data", "experiments", "results", "figures", "report", "models", "tools"):
        if args.out.resolve().is_relative_to(root / archive_directory):
            parser.error("Choose a separate output directory for regenerated files.")
    with tempfile.TemporaryDirectory(prefix="cs632-replay-") as temporary:
        workspace = Path(temporary) / "workspace"
        stage(workspace)
        verify_all(workspace)
        generated = Path(temporary) / "output"
        export_results(workspace, generated)
        tables = sorted(path.relative_to(generated) for path in generated.rglob("*")
                        if path.suffix in (".csv", ".json"))
        for file in tables:
            if (generated / file).read_bytes() != (root / "results" / file).read_bytes():
                raise SystemExit(f"Recomputed table differs from the reference: {file}")
        shutil.copytree(generated, args.out, dirs_exist_ok=True)
    print(f"Verified {len(tables)} result files and regenerated {len(FIGURES)} figures in {args.out}")


if __name__ == "__main__":
    main()
