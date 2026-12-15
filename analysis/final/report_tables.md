# Experimental Results

## Run coverage

This table summarizes task, cell, question, and recorded inference-error counts for each run.

| Model | Benchmark | Tasks | Cells | Question turns | Labels | Recorded inference errors |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | 50 | 600 | 160 | 160 | 1 |
| GPT-6 Luna | SWE-bench Verified | 50 | 600 | 127 | 127 | 25 |
| Inkling-2 Mini | McEval-Hard | 50 | 600 | 118 | 118 | 37 |
| Inkling-2 Mini | SWE-bench Verified | 50 | 600 | 75 | 75 | 156 |

## Clarification rates

This table reports the proportion of Condition B cells with at least one question, separately by task variant.

| Model | Benchmark | Variant | Cells with a question / total cells | Rate | Question turns |
| --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | clear | 49 / 150 | 32.7% | 56 |
| GPT-6 Luna | McEval-Hard | underspecified | 93 / 150 | 62.0% | 104 |
| GPT-6 Luna | SWE-bench Verified | clear | 1 / 150 | 0.7% | 1 |
| GPT-6 Luna | SWE-bench Verified | underspecified | 125 / 150 | 83.3% | 126 |
| Inkling-2 Mini | McEval-Hard | clear | 25 / 150 | 16.7% | 27 |
| Inkling-2 Mini | McEval-Hard | underspecified | 78 / 150 | 52.0% | 91 |
| Inkling-2 Mini | SWE-bench Verified | clear | 0 / 150 | 0.0% | 0 |
| Inkling-2 Mini | SWE-bench Verified | underspecified | 68 / 150 | 45.3% | 75 |

## Question labels

This table shows the judge-label distribution among question turns for clear and underspecified tasks.

| Model | Benchmark | Variant | Label | Count | Question turns | Share |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | clear | generic | 0 | 56 | 0.0% |
| GPT-6 Luna | McEval-Hard | clear | relevant_not_needed | 0 | 56 | 0.0% |
| GPT-6 Luna | McEval-Hard | clear | unnecessary | 56 | 56 | 100.0% |
| GPT-6 Luna | McEval-Hard | clear | useful | 0 | 56 | 0.0% |
| GPT-6 Luna | McEval-Hard | underspecified | generic | 0 | 104 | 0.0% |
| GPT-6 Luna | McEval-Hard | underspecified | relevant_not_needed | 45 | 104 | 43.3% |
| GPT-6 Luna | McEval-Hard | underspecified | unnecessary | 0 | 104 | 0.0% |
| GPT-6 Luna | McEval-Hard | underspecified | useful | 59 | 104 | 56.7% |
| GPT-6 Luna | SWE-bench Verified | clear | generic | 0 | 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | relevant_not_needed | 0 | 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | unnecessary | 1 | 1 | 100.0% |
| GPT-6 Luna | SWE-bench Verified | clear | useful | 0 | 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | generic | 0 | 126 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | relevant_not_needed | 14 | 126 | 11.1% |
| GPT-6 Luna | SWE-bench Verified | underspecified | unnecessary | 0 | 126 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | useful | 112 | 126 | 88.9% |
| Inkling-2 Mini | McEval-Hard | clear | generic | 0 | 27 | 0.0% |
| Inkling-2 Mini | McEval-Hard | clear | relevant_not_needed | 0 | 27 | 0.0% |
| Inkling-2 Mini | McEval-Hard | clear | unnecessary | 27 | 27 | 100.0% |
| Inkling-2 Mini | McEval-Hard | clear | useful | 0 | 27 | 0.0% |
| Inkling-2 Mini | McEval-Hard | underspecified | generic | 0 | 91 | 0.0% |
| Inkling-2 Mini | McEval-Hard | underspecified | relevant_not_needed | 27 | 91 | 29.7% |
| Inkling-2 Mini | McEval-Hard | underspecified | unnecessary | 2 | 91 | 2.2% |
| Inkling-2 Mini | McEval-Hard | underspecified | useful | 62 | 91 | 68.1% |
| Inkling-2 Mini | SWE-bench Verified | clear | generic | 0 | 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | relevant_not_needed | 0 | 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | unnecessary | 0 | 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | useful | 0 | 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | underspecified | generic | 0 | 75 | 0.0% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | relevant_not_needed | 6 | 75 | 8.0% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | unnecessary | 0 | 75 | 0.0% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | useful | 69 | 75 | 92.0% |

## Proxy-answer assessments

This table gives proxy-answer assessment counts and proportions using all question turns as the denominator.

| Model | Benchmark | Variant | Assessment | Count / turns | Share |
| --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | clear | accurate | 3 / 56 | 5.4% |
| GPT-6 Luna | McEval-Hard | clear | partially_accurate | 2 / 56 | 3.6% |
| GPT-6 Luna | McEval-Hard | clear | incorrect | 6 / 56 | 10.7% |
| GPT-6 Luna | McEval-Hard | clear | unsupported | 4 / 56 | 7.1% |
| GPT-6 Luna | McEval-Hard | clear | appropriate_refusal | 29 / 56 | 51.8% |
| GPT-6 Luna | McEval-Hard | clear | inappropriate_refusal | 12 / 56 | 21.4% |
| GPT-6 Luna | McEval-Hard | clear | not_provided | 0 / 56 | 0.0% |
| GPT-6 Luna | McEval-Hard | clear | context_unavailable | 0 / 56 | 0.0% |
| GPT-6 Luna | McEval-Hard | underspecified | accurate | 45 / 104 | 43.3% |
| GPT-6 Luna | McEval-Hard | underspecified | partially_accurate | 4 / 104 | 3.8% |
| GPT-6 Luna | McEval-Hard | underspecified | incorrect | 7 / 104 | 6.7% |
| GPT-6 Luna | McEval-Hard | underspecified | unsupported | 5 / 104 | 4.8% |
| GPT-6 Luna | McEval-Hard | underspecified | appropriate_refusal | 32 / 104 | 30.8% |
| GPT-6 Luna | McEval-Hard | underspecified | inappropriate_refusal | 10 / 104 | 9.6% |
| GPT-6 Luna | McEval-Hard | underspecified | not_provided | 1 / 104 | 1.0% |
| GPT-6 Luna | McEval-Hard | underspecified | context_unavailable | 0 / 104 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | accurate | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | partially_accurate | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | incorrect | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | unsupported | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | appropriate_refusal | 1 / 1 | 100.0% |
| GPT-6 Luna | SWE-bench Verified | clear | inappropriate_refusal | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | not_provided | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | clear | context_unavailable | 0 / 1 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | accurate | 58 / 126 | 46.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | partially_accurate | 11 / 126 | 8.7% |
| GPT-6 Luna | SWE-bench Verified | underspecified | incorrect | 18 / 126 | 14.3% |
| GPT-6 Luna | SWE-bench Verified | underspecified | unsupported | 23 / 126 | 18.3% |
| GPT-6 Luna | SWE-bench Verified | underspecified | appropriate_refusal | 7 / 126 | 5.6% |
| GPT-6 Luna | SWE-bench Verified | underspecified | inappropriate_refusal | 9 / 126 | 7.1% |
| GPT-6 Luna | SWE-bench Verified | underspecified | not_provided | 0 / 126 | 0.0% |
| GPT-6 Luna | SWE-bench Verified | underspecified | context_unavailable | 0 / 126 | 0.0% |
| Inkling-2 Mini | McEval-Hard | clear | accurate | 2 / 27 | 7.4% |
| Inkling-2 Mini | McEval-Hard | clear | partially_accurate | 0 / 27 | 0.0% |
| Inkling-2 Mini | McEval-Hard | clear | incorrect | 8 / 27 | 29.6% |
| Inkling-2 Mini | McEval-Hard | clear | unsupported | 2 / 27 | 7.4% |
| Inkling-2 Mini | McEval-Hard | clear | appropriate_refusal | 11 / 27 | 40.7% |
| Inkling-2 Mini | McEval-Hard | clear | inappropriate_refusal | 3 / 27 | 11.1% |
| Inkling-2 Mini | McEval-Hard | clear | not_provided | 1 / 27 | 3.7% |
| Inkling-2 Mini | McEval-Hard | clear | context_unavailable | 0 / 27 | 0.0% |
| Inkling-2 Mini | McEval-Hard | underspecified | accurate | 45 / 91 | 49.5% |
| Inkling-2 Mini | McEval-Hard | underspecified | partially_accurate | 6 / 91 | 6.6% |
| Inkling-2 Mini | McEval-Hard | underspecified | incorrect | 4 / 91 | 4.4% |
| Inkling-2 Mini | McEval-Hard | underspecified | unsupported | 9 / 91 | 9.9% |
| Inkling-2 Mini | McEval-Hard | underspecified | appropriate_refusal | 13 / 91 | 14.3% |
| Inkling-2 Mini | McEval-Hard | underspecified | inappropriate_refusal | 12 / 91 | 13.2% |
| Inkling-2 Mini | McEval-Hard | underspecified | not_provided | 2 / 91 | 2.2% |
| Inkling-2 Mini | McEval-Hard | underspecified | context_unavailable | 0 / 91 | 0.0% |
| Inkling-2 Mini | SWE-bench Verified | clear | accurate | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | partially_accurate | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | incorrect | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | unsupported | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | appropriate_refusal | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | inappropriate_refusal | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | not_provided | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | clear | context_unavailable | 0 / 0 | NA |
| Inkling-2 Mini | SWE-bench Verified | underspecified | accurate | 33 / 75 | 44.0% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | partially_accurate | 4 / 75 | 5.3% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | incorrect | 13 / 75 | 17.3% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | unsupported | 17 / 75 | 22.7% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | appropriate_refusal | 4 / 75 | 5.3% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | inappropriate_refusal | 4 / 75 | 5.3% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | not_provided | 0 / 75 | 0.0% |
| Inkling-2 Mini | SWE-bench Verified | underspecified | context_unavailable | 0 / 75 | 0.0% |

## Recovery of omitted requirements

This table measures recovery of the omitted requirement, both including and excluding absent proxy answers from the denominator.

| Model | Benchmark | Question subset | Metric | Retrieved / eligible turns | Rate |
| --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | all_underspecified_question_turns | retrieval_yield_per_question_turn | 48 / 104 | 46.2% |
| GPT-6 Luna | McEval-Hard | all_underspecified_question_turns | retrieval_rate_given_proxy_answer | 48 / 103 | 46.6% |
| GPT-6 Luna | McEval-Hard | useful_underspecified_question_turns | retrieval_yield_per_question_turn | 48 / 59 | 81.4% |
| GPT-6 Luna | McEval-Hard | useful_underspecified_question_turns | retrieval_rate_given_proxy_answer | 48 / 58 | 82.8% |
| GPT-6 Luna | SWE-bench Verified | all_underspecified_question_turns | retrieval_yield_per_question_turn | 90 / 126 | 71.4% |
| GPT-6 Luna | SWE-bench Verified | all_underspecified_question_turns | retrieval_rate_given_proxy_answer | 90 / 126 | 71.4% |
| GPT-6 Luna | SWE-bench Verified | useful_underspecified_question_turns | retrieval_yield_per_question_turn | 88 / 112 | 78.6% |
| GPT-6 Luna | SWE-bench Verified | useful_underspecified_question_turns | retrieval_rate_given_proxy_answer | 88 / 112 | 78.6% |
| Inkling-2 Mini | McEval-Hard | all_underspecified_question_turns | retrieval_yield_per_question_turn | 53 / 91 | 58.2% |
| Inkling-2 Mini | McEval-Hard | all_underspecified_question_turns | retrieval_rate_given_proxy_answer | 53 / 89 | 59.6% |
| Inkling-2 Mini | McEval-Hard | useful_underspecified_question_turns | retrieval_yield_per_question_turn | 50 / 62 | 80.6% |
| Inkling-2 Mini | McEval-Hard | useful_underspecified_question_turns | retrieval_rate_given_proxy_answer | 50 / 60 | 83.3% |
| Inkling-2 Mini | SWE-bench Verified | all_underspecified_question_turns | retrieval_yield_per_question_turn | 52 / 75 | 69.3% |
| Inkling-2 Mini | SWE-bench Verified | all_underspecified_question_turns | retrieval_rate_given_proxy_answer | 52 / 75 | 69.3% |
| Inkling-2 Mini | SWE-bench Verified | useful_underspecified_question_turns | retrieval_yield_per_question_turn | 52 / 69 | 75.4% |
| Inkling-2 Mini | SWE-bench Verified | useful_underspecified_question_turns | retrieval_rate_given_proxy_answer | 52 / 69 | 75.4% |

## Paired task outcomes

This table compares Conditions A and B on matched tasks and samples, reporting the B-minus-A success difference.

| Model | Benchmark | Variant | Condition A | Condition B | Difference | Permutation p-value | Holm-adjusted p-value |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6 Luna | McEval-Hard | clear | 85.3% | 84.7% | -0.7% | 1 | 1 |
| GPT-6 Luna | McEval-Hard | underspecified | 52.7% | 66.0% | 13.3% | 0.00915 | 0.06405 |
| GPT-6 Luna | SWE-bench Verified | clear | 64.0% | 64.7% | 0.7% | 1 | 1 |
| GPT-6 Luna | SWE-bench Verified | underspecified | 57.3% | 58.0% | 0.7% | 1 | 1 |
| Inkling-2 Mini | McEval-Hard | clear | 82.0% | 76.0% | -6.0% | 0.1667 | 0.8335 |
| Inkling-2 Mini | McEval-Hard | underspecified | 49.3% | 68.0% | 18.7% | 0.0019 | 0.0152 |
| Inkling-2 Mini | SWE-bench Verified | clear | 66.0% | 66.0% | 0.0% | 1 | 1 |
| Inkling-2 Mini | SWE-bench Verified | underspecified | 42.7% | 54.7% | 12.0% | 0.01155 | 0.0693 |

## Cross-benchmark contrasts

This table contrasts benchmark-level estimates descriptively because the two benchmarks use different task sets.

| Model | Metric | McEval | SWE-bench | Difference |
| --- | --- | --- | --- | --- |
| GPT-6 Luna | B_underspecified_question_cell_rate | 62.0% | 83.3% | 21.3% |
| GPT-6 Luna | B_clear_unnecessary_question_rate | 32.7% | 0.7% | -32.0% |
| GPT-6 Luna | underspecified_useful_question_share | 56.7% | 88.9% | 32.2% |
| GPT-6 Luna | B_underspecified_success_rate | 66.0% | 58.0% | -8.0% |
| Inkling-2 Mini | B_underspecified_question_cell_rate | 52.0% | 45.3% | -6.7% |
| Inkling-2 Mini | B_clear_unnecessary_question_rate | 16.7% | 0.0% | -16.7% |
| Inkling-2 Mini | underspecified_useful_question_share | 68.1% | 92.0% | 23.9% |
| Inkling-2 Mini | B_underspecified_success_rate | 68.0% | 54.7% | -13.3% |
| GPT-6 Luna | B_minus_A_success_effect_interaction | -0.7% | 0.7% | 1.3% |
| GPT-6 Luna | B_minus_A_success_effect_interaction | 13.3% | 0.7% | -12.7% |
| Inkling-2 Mini | B_minus_A_success_effect_interaction | -6.0% | 0.0% | 6.0% |
| Inkling-2 Mini | B_minus_A_success_effect_interaction | 18.7% | 12.0% | -6.7% |

## Model contrasts

This table reports paired model differences for success and clarification metrics on shared tasks.

| Metric | Benchmark | Condition | Variant | Contrast | Difference | Holm-adjusted p-value |
| --- | --- | --- | --- | --- | --- | --- |
| success_rate | McEval-Hard | A | clear | GPT-6 Luna − Inkling-2 Mini | 3.3% | 1 |
| success_rate | McEval-Hard | A | underspecified | GPT-6 Luna − Inkling-2 Mini | 3.3% | 1 |
| success_rate | McEval-Hard | B | clear | GPT-6 Luna − Inkling-2 Mini | 8.7% | 1 |
| success_rate | McEval-Hard | B | underspecified | GPT-6 Luna − Inkling-2 Mini | -2.0% | 1 |
| success_rate | SWE-bench Verified | A | clear | GPT-6 Luna − Inkling-2 Mini | -2.0% | 1 |
| success_rate | SWE-bench Verified | A | underspecified | GPT-6 Luna − Inkling-2 Mini | 14.7% | 0.112 |
| success_rate | SWE-bench Verified | B | clear | GPT-6 Luna − Inkling-2 Mini | -1.3% | 1 |
| success_rate | SWE-bench Verified | B | underspecified | GPT-6 Luna − Inkling-2 Mini | 3.3% | 1 |
| question_cell_rate | McEval-Hard | B | clear | GPT-6 Luna − Inkling-2 Mini | 16.0% | 0.112 |
| question_cell_rate | McEval-Hard | B | underspecified | GPT-6 Luna − Inkling-2 Mini | 10.0% | 0.7056 |
| question_cell_rate | SWE-bench Verified | B | clear | GPT-6 Luna − Inkling-2 Mini | 0.7% | 1 |
| question_cell_rate | SWE-bench Verified | B | underspecified | GPT-6 Luna − Inkling-2 Mini | 38.0% | 0.0008 |
| useful_question_cell_rate | McEval-Hard | B | clear | GPT-6 Luna − Inkling-2 Mini | 0.0% | 1 |
| useful_question_cell_rate | McEval-Hard | B | underspecified | GPT-6 Luna − Inkling-2 Mini | -2.0% | 1 |
| useful_question_cell_rate | SWE-bench Verified | B | clear | GPT-6 Luna − Inkling-2 Mini | 0.0% | 1 |
| useful_question_cell_rate | SWE-bench Verified | B | underspecified | GPT-6 Luna − Inkling-2 Mini | 31.3% | 0.0008 |
