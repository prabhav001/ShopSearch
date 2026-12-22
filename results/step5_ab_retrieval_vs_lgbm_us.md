| metric | control mean | treatment mean | relative lift % | users per arm (80% power) | total users | simulated power at that n | MDE at 50,000/arm (abs) | MDE (relative %) |
|---|---|---|---|---|---|---|---|---|
| clicks@3 | 0.5254 | 0.5503 | 4.74 | 11,681 | 23,362 | 0.80 | 0.0120 | 2.29 |
| any click | 0.5188 | 0.5352 | 3.15 | 14,618 | 29,236 | 0.80 | 0.0088 | 1.70 |

| design | users needed | simulated power |
|---|---|---|
| A/B, clicks@3 (users in both arms) | 23,362 | 0.80 |
| A/B, any click (users in both arms) | 29,236 | 0.80 |
| team-draft interleaving, credited clicks | 7,665 | 0.79 |
| team-draft interleaving, preference | 8,787 | 0.79 |

Interleaving needs 3.0x fewer users than the better A/B metric. Treatment wins minus losses per interleaved user: 0.0198; ties: 55.9%. Queries: 8,956.
