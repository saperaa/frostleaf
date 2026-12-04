| run | val macro-F1 | val accuracy | epochs | freeze (all) | freeze backbone | freeze head | update ratio backbone | update ratio head |
|---|---|---|---|---|---|---|---|---|
| fp32 | 0.8108 | 0.8433 | 8 | 0.0% | 0.0% | 0.0% | 1.0000 | 1.0000 |
| mixed | 0.7428 | 0.7839 | 8 | 0.0% | 0.0% | 0.0% | 1.0000 | 1.0000 |
| bf16_rtn | 0.7557 | 0.8122 | 8 | 51.5% | 50.9% | 75.8% | 0.8005 | 0.5208 |
| bf16_sr | 0.8067 | 0.8370 | 8 | 47.6% | 47.1% | 66.4% | 1.0000 | 1.0000 |
