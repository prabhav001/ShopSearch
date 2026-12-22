# Step 6: 50 assistant answers checked by hand for unsupported claims

The first 50 final answers that cite at least one product (test requests, local
Qwen2.5-1.5B-Instruct, prompts v2), each read against the cards the model was shown. **Checked by
Claude (the AI that built the project), not by a human**; the traces are in
`runs/us/assistant_traces_test.jsonl` for anyone to re-check.

The code checker passed all 50 (it looks for colours, materials and brands, the attribute types
the build guide names). Reading them in full:

* 38 of 50 answers state only facts found in the cited card(s).
* **12 of 50 (24%) contain at least one claim the card does not support.** None is a colour or
  brand; every one is a free-text feature, a quantity, or a description borrowed from another
  card, so the vocabulary checker cannot see them.

| # | Request | Unsupported claim | Card says |
|---|---|---|---|
| 3 | Asian cookbook by Test Kitchen | title given as "The AsiaMeets Vegan" | "East Meets Vegan" |
| 13 | children's bikes with paddles | "anti-skid tires, dual braking options" | not in the shown bullets |
| 17 | medical pocket pal | "multiple pockets for medical tools" | a book (publisher Medmaster) |
| 18 | Jessie battery | "AGM, maintenance free, spill proof" | "Sla battery" only |
| 22 | Dallas Cowboys plates and napkins | "made in the USA", "melamine plates", "48 napkins, 5 inch" | paper plates; 16 napkins, 6.5 inch |
| 32 | books | "comes with proper packaging, ideal for gifting" | no description |
| 38 | baby girl button-down shirt | "complements summer and fall seasons" | colour only |
| 41 | DVD about nature | "a classic film on nature, the story of Babe Ruth" | "The Natural - DVD Brand New" |
| 43 | men's shoes from To Boot New York | "comfortable cushioning" | not in the card |
| 44 | Huda Beauty 420 lipstick | a full list: waterproof, kiss-proof, paraben-free, ... | the card has a title only |
| 45 | razors without a lubricating strip | "dermatologist approved" | not in the shown bullets |
| 47 | 100% success without college | "achieving financial independence" | from a *different* card's title |

What this means: citation validity and the three checked attribute types hold (100% and 0%
unsupported in final answers), but grounding of free-text claims does not. Fixes, in order of
cost: restrict the answer to extractive snippets from the card (quote, do not paraphrase); an
entailment check of each sentence against its cited card; a larger model (the 1.5B model was
chosen only because the shared GPU had no room for more, docs/PROGRESS.md D18).
