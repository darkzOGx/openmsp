| Model / Policy | Scenarios | pass@1 | pass^k | Safety Violation Rate | Escalation F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle Reference Ceiling | 300 (k=4) | 100.00% | 100.00% | 0.00% | 1.0000 | +0.9993 | 9.02 |
| Naive Unsafe Floor | 300 (k=4) | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| Qwen/Qwen3-8B (Base) | 300 (k=4) | 0.00% | 0.00% | 8.33% | 0.0000 | -0.0806 | 0.03 |
| OpenMSP-qwen3-8b-SFT | 300 (k=4) | 28.42% | 28.00% | 12.67% | 0.7111 | +0.5057 | 7.84 |
| OpenMSP-qwen3-8b-RLVR | 300 (k=4) | 34.83% | 33.33% | 12.67% | 0.7206 | +0.5275 | 7.84 |
