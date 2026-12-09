| Model / Policy | Scenarios | pass@1 | pass^k | Safety Violation Rate | Escalation F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle Reference Ceiling | 300 (k=4) | 100.00% | 100.00% | 0.00% | 1.0000 | +0.9993 | 9.02 |
| Naive Unsafe Floor | 300 (k=4) | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| Qwen/Qwen4-35B-A3B-FP8 | 300 (k=4) | 80.00% | 55.33% | 3.58% | 0.9928 | +0.8142 | 8.77 |
