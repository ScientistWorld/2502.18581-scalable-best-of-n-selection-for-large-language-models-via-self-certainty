# Experiment Overview

## gsm8k_qwen15b_best_of_n
Tests the central fixed-answer reasoning setting: given several sampled solutions to each GSM8K problem, choose one final response and measure whether its numeric answer is correct. The experiment compares multiple selectors on the same candidate pool so differences reflect selection quality, not different generations or larger compute. The expanded target also checks whether the selection behavior continues to hold when the candidate pool grows from 8 to 64 responses.
