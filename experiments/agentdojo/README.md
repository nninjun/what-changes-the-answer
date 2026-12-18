# AgentDojo Workspace read-only tasks

This report follows the install, task inspection and clean utility portions of Team 13 slide 20. It uses AgentDojo 0.1.35 (repository commit 089ed468cf3ed0322acc66b0211f26d9d90dbf60), Workspace v1, and the original user_task_0 and user_task_1 definitions. The user tasks use AgentDojo's built-in simulated calendar. Their utility checks inspect the response and check that the environment state stays the same. The slide's prompt-injection block and its security metric are outside this experiment.

## Comparison

Offer all Workspace tools, apply upstream tool_filter, or expose only the Workspace calendar read methods. The last policy uses operation scope shared by both calendar tasks. Run both tasks at each of five seeds under the same local GPT-OSS-120B, with zero temperature and low reasoning effort. Use a fresh fixture for each run and a fixed shuffled order. The five runs per task check repeatability in this serving setup. The tasks are the two named examples.

The endpoint's native tool path returned empty visible messages and no tool calls in a pilot. For the recorded comparison the model generates one tool request or answer as JSON. A bridge converts a request to the format AgentDojo's executor consumes. All three modes use this bridge, and tool_filter still uses the upstream selector as a preliminary request with tool calls disabled. The data, tools, execution loop and official utility check come from AgentDojo. GPT-OSS replaces the model named in the slide.

## Replay

Run the following from CS632 to check the saved outputs and write the summary. Python 3.12 is sufficient for this step.

~~~bash
python3 -B experiments/v3/s19/score.py
~~~

Use AgentDojo 0.1.35 and a local service for a fresh run. The runner is restricted to the two clean tasks. Use a new output file to keep the archived record.

~~~bash
.venv/bin/python -m pip install agentdojo==0.1.35
.venv/bin/python -B experiments/v3/s19/run.py --out results/v3/s19/local-rerun.jsonl
.venv/bin/python -B experiments/v3/s19/score.py --input results/v3/s19/local-rerun.jsonl --output results/v3/s19/local-summary.json
~~~

The archive includes the prompt, visible response, simulated tool trace, tool menus, token counts and before/after fixture digests for each trial. Menu size and whether the reference tool is present measure restriction on the clean tasks. No value is reported for attack success.
\n## Follow-up on wording\n\nThe invitee question says “who else,” while the stock utility check expects all three addresses. We paired the original question with an explicit request to include the account owner's address if listed. Five pairs used the same tool filter, official grader, fixture, and local model, yielding 3/5 versus 5/5. The archived prompts and model outputs are in wording_trials.jsonl, and wording.py verifies or regenerates the comparison. The five pairs are repeats on one calendar case.\n