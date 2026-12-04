| run | val macro-F1 | val accuracy | epochs | freeze (all) | freeze backbone | freeze head | update ratio backbone | update ratio head |
|---|---|---|---|---|---|---|---|---|
| fused | 0.8374 | 0.8670 | 8 | 96.9% | 96.9% | 99.3% | 0.0759 | 0.0200 |
| separate | 0.8386 | 0.8688 | 8 | 96.9% | 96.9% | 99.3% | 0.0761 | 0.0202 |
| no decay (bf16_rtn) | 0.8346 | 0.8663 | 8 | 96.9% | 96.9% | 99.3% | 0.0759 | 0.0200 |
