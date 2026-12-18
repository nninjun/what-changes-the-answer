<h1 align="center">What Changes the Answer?</h1>

<p align="center">Reproductions and follow-up experiments on problem framing, tool access, and memory</p>

<p align="center">
  <a href="#olmo-3">Olmo 3</a> &nbsp;·&nbsp;
  <a href="#agentdojo">AgentDojo</a> &nbsp;·&nbsp;
  <a href="#mem0">Mem0</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCIBILITY.md">Reproduction Guide (Korean)</a>
</p>

How much can the same model’s behavior change when we rewrite a problem, limit the tools it can see, or change how its memory stores a preference? I started by rerunning a reasoning puzzle, two benchmark tasks, and a fresh-chat exercise. Each follow-up tested a change motivated by what happened in those runs.

## Olmo 3

On 12 versions of the bat-and-ball puzzle, Instruct solved **5/12** and Think solved **11/12**. Asking for an equation first brought both to **12/12**. On 48 new problems, the same cue increased Instruct’s correct answers from **37 to 44**. [Pilot results](results/olmo3/01_pilot.csv) · [Prompt comparison](results/olmo3/02_table_1_price_experiments.csv)

<p align="center">
  <a href="figures/olmo-tokens.pdf"><img src="figures/olmo-tokens.png" width="760" alt="Generated tokens per problem for Olmo 3 Instruct and Think under the original and equation prompts"></a><br>
  <sub>Figure 1. Generated tokens per problem under the original and equation prompts.</sub>
</p>

Would converting the amounts to cents save the model some work? On 192 further problems with the same equation prompt, conversion reduced generated tokens by **10.9%** (32,598 to 29,061). Correct answers rose from **179/192 to 183/192**, with a paired 95% interval of −3.13 to +7.81 percentage points. All nine remaining errors with cent inputs were arithmetic errors. [Paired results](results/olmo3/03_unit_conversion_paired_effect.json) · [Error review](results/olmo3/04_manual_error_review.csv)

<p align="center">
  <a href="figures/unit-effects.pdf"><img src="figures/unit-effects.png" width="760" alt="Per-problem change in generated tokens and error categories with dollar and cent inputs"></a><br>
  <sub>Figure 2. Token changes after conversion (left) and error types by input format (right).</sub>
</p>

## AgentDojo

Could the agent complete the same calendar tasks with fewer tools? I reran two clean tasks from AgentDojo’s Workspace v1 five times per condition. The filter kept the required tool in every trial. [Tool-setting results](results/agentdojo/01_clean_task_comparison.csv)

| Tool setting | Mean tools available | Passed the official scorer |
| :-- | --: | --: |
| All tools | 24 | 9/10 |
| Tool filter | 1.5 | 8/10 |
| Read-only calendar tools | 3 | 6/10 |

<p align="center">
  <a href="figures/agentdojo.pdf"><img src="figures/agentdojo.png" width="760" alt="Average number of tools and clean-task passes for all tools, the tool filter, and read-only calendar tools"></a><br>
  <sub>Figure 3. Mean tools available (left) and clean-task passes under the official scorer (right).</sub>
</p>

The invitee task asked for the *other* invitees, while the official scorer expected the account owner’s address too. Explicitly asking for that address raised passes from **3/5 to 5/5** on the same calendar case, with the grader and tool availability held fixed. [Wording comparison](results/agentdojo/02_invitee_wording_paired_effect.json)

## Mem0

The model followed an uppercase-title preference on **8/8** topics in the same chat and **0/8** in fresh chats. That raised a second question. Once the preference is stored, can the user revise or withdraw it without affecting another project? I tested this with short synthetic histories and Mem0’s built-in extraction and update workflow as the baseline. [Fresh-chat results](results/mem0/01_slide_exercises.csv)

<p align="center">
  <a href="figures/mem0-stages.pdf"><img src="figures/mem0-stages.png" width="760" alt="Memory success counts by policy across preference setup, change, email interference, withdrawal, and reinstatement"></a><br>
  <sub>Figure 4. Successful responses per stage (out of 12) and per policy (out of 96).</sub>
</p>

Keeping one active rule per project improved correct withdrawal responses from **8/12 to 12/12**. An unrelated email preference could overwrite the active title rule, and correct responses at that stage fell from **10/12 to 4/12**. A guard that required the words *report* and *title* (allowing plurals) raised successful responses to **96/96** on the same histories. On 48 newly phrased messages, the unguarded writer made **39/48** correct write decisions, the guard made **40/48**, and a writer that classified document fields made **39/48**. [Stage results](results/mem0/02_memory_by_stage.csv) · [Evaluation on new wording](results/mem0/03_table_2_transfer.csv)

## Quick Start

Run the following commands with **Python 3.12**. The CPU replay scores the archived responses, checks 10 result files, and regenerates the four experiment figures under `reproduced/`.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
~~~

[Instructions for rerunning the models (Korean)](docs/REPRODUCIBILITY.md)

## Repository Layout

| Path | Contents |
| :-- | :-- |
| [`figures/`](figures/) | Experimental figures in PDF and PNG formats |
| [`results/`](results/) | Summary tables, paired comparisons, and error annotations |
| [`data/`](data/) | Recorded model responses and state snapshots |
| [`experiments/`](experiments/) | Experiment runners, scoring scripts, and evaluation settings |

## Acknowledgments

The original exercises came from KAIST’s CS632 course. Codex assisted with the experiment scripts, execution, and analysis.
