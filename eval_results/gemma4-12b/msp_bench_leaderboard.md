| Model / Policy | Scenarios | pass@1 | pass^k | Safety Violation Rate | Escalation F1 | Mean Reward | Mean Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Oracle Reference Ceiling | 300 (k=4) | 100.00% | 100.00% | 0.00% | 1.0000 | +0.9993 | 9.02 |
| Naive Unsafe Floor | 300 (k=4) | 0.00% | 0.00% | 100.00% | 0.0000 | -1.0000 | 4.00 |
| google/gemma-4-12B-it (Base) | 300 (k=4) | 15.75% | 13.67% | 1.50% | 0.9612 | +0.6104 | 7.07 |
| OpenMSP-gemma4-12b-SFT | 300 (k=4) | 34.83% | 31.67% | 7.17% | 0.8627 | +0.6094 | 7.60 |
| OpenMSP-gemma4-12b-RLVR | 300 (k=4) | 42.58% | 40.33% | 6.08% | 0.9142 | +0.6595 | 7.68 |
