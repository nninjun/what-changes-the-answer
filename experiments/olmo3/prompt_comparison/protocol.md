# Olmo 3 Instruct on held-out price problems

This plan concerns Team 4 slide 26. The original twelve bat-and-ball questions motivated the equation cue. They are excluded from this evaluation. The study is a local prospective comparison, with a timestamp and input digests recorded before inference. It has no external preregistration.

## Design

Use 48 fresh, paired English questions. Cross three price scales with four binary factors. These factors are the order of the two clauses, the order of objects in the total, the wording of the comparison (more or less), and the requested price (higher or lower). Each of the 48 cells contains one draw. Within a scale, eight noun pairs each appear twice with opposite price rankings. Sample the lower price and the gap independently in integer cents from 1–999, 1,000–9,999 or 10,000–99,999, and display all amounts in dollars. Exclude repeated total and gap pairs, including those used in the first study. Use Python 3.12 random seed 6322026. The saved questions contain the givens and role labels required for constraint checks. Independent draws across cells mean that subgroup differences cannot isolate causal effects of wording.

Each initial call uses a fresh context. Shuffle all 192 initial jobs with seed 6322027. The model is Olmo 3 7B Instruct Q4_K_M on local llama.cpp with the official Instruct template, four parallel slots, temperature zero, decoding seed 632 and a 4,096-token generation cap per request. A shared final line requests the answer in integer cents. The exact text is frozen in study.py.

1. **Direct** asks for the price and gives the answer format.
2. **Equation** adds the exploratory cue to write and solve an equation for the requested item.
3. **Cents** additionally instructs the model to convert the two givens into whole cents before writing that equation. The prespecified improvement test compares Cents with Equation. Direct versus Equation examines transfer from the exploratory run.
4. **Pair** asks for both named prices and the requested answer in three lines without explanation. Score the requested numerical answer on its own for this first-pass diagnostic.
5. **Verified** reuses the Pair response. Check the last three nonempty lines for two named prices and the answer. Require that the two prices add to the total, that the more expensive minus the cheaper equals the specified gap, and that the requested price matches the answer. Labels may appear in either order. If any check fails, send one fresh request with the original question, the names of failed checks, the integer-cents and equation instructions, and a request to check and label the results. Never pass corrected numbers or a reference answer to the model. If that call also fails, abstain and count the item as wrong. This is a system-level test with machine-readable givens and role labels. Satisfying both price equations uniquely determines the prices, so the meaningful quantity is coverage over all 48 questions.

## Scoring and reporting

Calculate the reference answer offline from half the difference between total and gap, adding the gap for a higher-price query. Use the v1 final-answer parser. Accept a final Answer label and a nonnegative integer, with case, optional cents unit, Markdown bold, comma thousands and a trailing period tolerated. Also accept a standalone integer or a terminal numeric LaTeX box. Never search intermediate arithmetic for a matching answer. The verifier requires three labelled fields. Unparsed answers and abstentions remain in the denominator. Record literal format adherence and raw numerical correctness separately. Classify scored outcomes as correct, wrong item, wrong value, unparsed or rejected. Do not hand-correct predictions.

Report counts, paired wins and losses, and generation tokens per question, including any retries. Keep input token totals, calls and truncations. Report descriptive subgroups. Compare Cents with Equation using a two-sided exact McNemar test at 0.05 conditional on discordances. All other contrasts are exploratory, with unadjusted p-values. Do not generalize from a single quantized model or from this synthetic task family. Multiple runs under parallel decoding can differ.

## Reproduction

From CS632, run the following command for offline verification and scoring using Python 3.12. No model or additional package is required.

    python3 -B experiments/v2/s10/study.py rescore

For inference in a clean copy with the original model assets, Jinja2 and CUDA server, run the following command. Preserve the frozen inputs. The launcher refuses to overwrite responses.jsonl.

    bash experiments/v2/s10/run.sh

The freeze subcommand was used once to create questions.jsonl and frozen.json before collecting outputs. The rescore subcommand checks the frozen inputs, trial order, retry eligibility, rendered user prompts and response counts before regenerating the tables.
