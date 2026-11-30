# Judged retrieval relevance vs. keyword proxy

60 labelled query–passage pairs over 12 queries.

| source       | labels   |   P@1 |   P@k |   MRR |
|:-------------|:---------|------:|------:|------:|
| hand-written | judged   | 0.667 | 0.578 | 0.759 |
| hand-written | proxy    | 0.889 | 0.6   | 0.926 |
| sofi-test    | judged   | 0     | 0.067 | 0.067 |
| sofi-test    | proxy    | 1     | 0.6   | 1     |

Agreement with keyword proxy: accuracy 0.62, Cohen's kappa 0.25, proxy precision 0.56, proxy recall 0.74 (relative to the judged labels).
