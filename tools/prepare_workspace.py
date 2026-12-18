"""Stage the original execution layout without changing recorded manifests."""
import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {
    "experiments/olmo3/prompt_comparison": "experiments/v2/s10",
    "experiments/olmo3/currency_conversion": "experiments/v2/s10/units",
    "experiments/agentdojo": "experiments/v3/s19",
    "experiments/mem0": "experiments/v2/s24",
    "data/olmo3/slide_exercise": "results/s10",
    "data/olmo3/prompt_comparison": "results/v2/s10",
    "data/olmo3/currency_conversion": "results/v2/s10/units",
    "data/agentdojo": "results/v3/s19",
    "data/mem0/slide_exercises": "results/s24",
    "data/mem0/memory_policies": "results/v2/s24",
    "models": "models",
}
FILES = {
    "experiments/olmo3/slide_exercise.py": "experiments/s10.py",
    "experiments/olmo3/run_slide_exercise.sh": "experiments/run_olmo.sh",
    "experiments/olmo3/ollama-olmo3.patch": "experiments/ollama-olmo3.patch",
    "experiments/mem0/slide_exercises.py": "experiments/s24.py",
    "experiments/figures.py": "experiments/v2/figures.py",
    "tools/get_olmo.py": "tools/get_olmo.py",
}


def stage(destination: Path) -> None:
    """Copy recorded data and code to the paths the experiment runners expect."""
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Choose a work directory outside the repository, such as ../cs632-inference.")
    destination.mkdir(parents=True, exist_ok=False)
    ignore = shutil.ignore_patterns("__pycache__", "slide_exercises.py", "*.gguf", "*.part", "mem0-minilm")
    for source, original in DIRECTORIES.items():
        shutil.copytree(ROOT / source, destination / original, ignore=ignore)
    for source, original in FILES.items():
        target = destination / original
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target)
    (destination / "figures").mkdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory to use for inference")
    args = parser.parse_args()
    stage(args.destination)
    print(f"Prepared {args.destination.resolve()}")
