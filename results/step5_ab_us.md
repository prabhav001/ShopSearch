| metric | control mean | treatment mean | relative lift % | users per arm (80% power) | total users | simulated power at that n | MDE at 50,000/arm (abs) | MDE (relative %) |
|---|---|---|---|---|---|---|---|---|
| clicks@3 | 0.5503 | 0.5615 | 2.04 | 58,781 | 117,562 | 0.81 | 0.0122 | 2.22 |
| any click | 0.5352 | 0.5411 | 1.10 | 111,615 | 223,230 | 0.79 | 0.0088 | 1.65 |

| design | users needed | simulated power |
|---|---|---|
| A/B, clicks@3 (users in both arms) | 117,562 | 0.81 |
| A/B, any click (users in both arms) | 223,230 | 0.79 |
| team-draft interleaving, credited clicks | 45,228 | 0.77 |
| team-draft interleaving, preference | 55,695 | 0.86 |

Interleaving needs 2.6x fewer users than the better A/B metric. Treatment wins minus losses per interleaved user: 0.0079; ties: 55.3%. Queries: 8,956.
