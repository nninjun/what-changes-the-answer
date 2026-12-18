# Machine formatting of money amounts

Three of four errors under the Equation prompt on set A involved using the wrong integer amount in the displayed equation. Items 23 and 46 introduced an extra zero in the total. Item 44 used 91 after stating the 911-cent gap. This motivated an exploratory follow-up, designed after examining set A. It has no bearing on the original prespecified comparison.

For set B, retain all 48 sentence frames from set A and draw four new price pairs per frame (192 problems) in the same ranges with Python seed 1214632. Exclude all 60 previously used total and difference pairs and any within-set duplicates. Compare Equation in the original dollar notation with the same prompt using integer-cent literals. A text substitution converts each currency literal independently by concatenating its dollars and two fractional digits, removing leading zeros, and appending the unit. It receives no information about which price is requested and never solves for either price. The two prompt variants must round-trip exactly.

Shuffle the 384 calls with seed 1214633. Use the same Instruct model, settings, endpoint, decoding limit and final-answer scorer as in the set A protocol. Report paired gains and losses, exploratory two-sided exact McNemar p, generated tokens and total tokens. Count parsing failures as misses. Because each frame recurs, also report a descriptive paired 95% bootstrap interval for the accuracy change, drawing 48 complete frames with replacement 10,000 times using seed 1214634. Repeated wording can induce dependence across items, so the item-level p-value is exploratory. The two sets have disjoint amounts as pairs but share all wording patterns. Report results separately without selecting which questions to present based on their answers.

For offline rescoring from CS632 use the following command.

    python3 -B experiments/v2/s10/units/followup.py rescore

For fresh inference on a clean copy without saved responses use the following command.

    bash experiments/v2/s10/units/run.sh
