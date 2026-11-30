# Retrieval evaluation

36 queries (21 hand-written, 15 sofi-test), k = 10, 2133 chunks. Relevance = category keyword patterns (see `qrels.json`).

Arms: `raw` = free text only; `structured` = category + evidence query (gold category for hand-written queries); `structured+reformulation` = plus the agentic re-query when best cosine < 0.45.

## Overall

| query set | arm | n | reformulated | P@1 (hits/n) | P@5 | Hit@5 (hits/n) | MRR |
|---|---|---|---|---|---|---|---|
| hand-written | raw | 21 | 0/21 | 0.57 (12/21) | 0.49 | 0.81 (17/21) | 0.69 |
| hand-written | structured | 21 | 0/21 | 0.95 (20/21) | 0.68 | 1.00 (21/21) | 0.97 |
| hand-written | structured+reformulation | 21 | 2/21 | 0.95 (20/21) | 0.67 | 1.00 (21/21) | 0.97 |
| sofi-test | raw | 15 | 0/15 | 0.00 (0/15) | 0.00 | 0.00 (0/15) | 0.00 |
| sofi-test | structured | 15 | 0/15 | 1.00 (15/15) | 0.60 | 1.00 (15/15) | 1.00 |
| sofi-test | structured+reformulation | 15 | 0/15 | 1.00 (15/15) | 0.60 | 1.00 (15/15) | 1.00 |

## Full metrics

| source       | arm                      |   n |   reformulation_rate |   P@1 |   P@3 |   P@5 |   P@10 |   R@10 |   Hit@1 |   Hit@5 |   MRR |
|:-------------|:-------------------------|----:|---------------------:|------:|------:|------:|-------:|-------:|--------:|--------:|------:|
| hand-written | raw                      |  21 |                0     | 0.571 | 0.524 | 0.486 |  0.438 |  0.091 |   0.571 |    0.81 | 0.686 |
| hand-written | structured               |  21 |                0     | 0.952 | 0.778 | 0.676 |  0.557 |  0.116 |   0.952 |    1    | 0.968 |
| hand-written | structured+reformulation |  21 |                0.095 | 0.952 | 0.762 | 0.667 |  0.557 |  0.116 |   0.952 |    1    | 0.968 |
| sofi-test    | raw                      |  15 |                0     | 0     | 0     | 0     |  0     |  0     |   0     |    0    | 0     |
| sofi-test    | structured               |  15 |                0     | 1     | 0.733 | 0.6   |  0.6   |  0.067 |   1     |    1    | 1     |
| sofi-test    | structured+reformulation |  15 |                0     | 1     | 0.733 | 0.6   |  0.6   |  0.067 |   1     |    1    | 1     |

## By category (structured+reformulation arm)

| source       | category           |   n |   P@1 |   P@3 |   P@5 |   P@10 |   R@10 |   Hit@1 |   Hit@5 |   MRR |
|:-------------|:-------------------|----:|------:|------:|------:|-------:|-------:|--------:|--------:|------:|
| hand-written | device_restart     |   3 | 1     | 0.333 | 0.2   |  0.2   |  0.105 |   1     |       1 | 1     |
| hand-written | device_unreachable |   3 | 0.667 | 0.333 | 0.2   |  0.2   |  0.029 |   0.667 |       1 | 0.778 |
| hand-written | high_latency       |   3 | 1     | 0.889 | 0.8   |  0.533 |  0.065 |   1     |       1 | 1     |
| hand-written | interface_errors   |   3 | 1     | 0.889 | 0.8   |  0.6   |  0.071 |   1     |       1 | 1     |
| hand-written | link_down          |   3 | 1     | 0.889 | 0.933 |  0.9   |  0.346 |   1     |       1 | 1     |
| hand-written | packet_discards    |   3 | 1     | 1     | 0.933 |  0.9   |  0.132 |   1     |       1 | 1     |
| hand-written | traffic_loss       |   3 | 1     | 1     | 0.8   |  0.567 |  0.063 |   1     |       1 | 1     |
| sofi-test    | traffic_loss       |  15 | 1     | 0.733 | 0.6   |  0.6   |  0.067 |   1     |       1 | 1     |

Chunk embedding length (word pieces incl. special tokens): median 251, p90 256, max 256; 0 of 2133 exceed the 256-token encoder limit.

Relevant chunks per category: link_down=26, device_unreachable=70, device_restart=19, traffic_loss=90, interface_errors=84, packet_discards=68, high_latency=82, unclassified=5
