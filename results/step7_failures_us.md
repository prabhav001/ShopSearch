# Step 7: failure analysis (test, served cascade)

1,215 of 8,956 test queries (13.6%) have an exact (E) product but score funnel nDCG@10 = 0
for the served system: 606 because no E product reached the 100 candidates (retrieval miss),
609 because E products were candidates but none reached the top 10 (ranking miss). The five
cases below come from a random sample (seed 0) of those queries, inspected with
`python -m shopsearch.failures --system "Hybrid + LambdaMART, student on its top 20 (served)" --worst 14`.
Ranks: 201 = outside that retriever's top 200.

| # | Query | What happened | Cause | What would fix it |
|---|---|---|---|---|
| 1 | `falling skies` | The E products are single TV episodes titled "Sanctuary, Part 1", "Worlds Apart", "The Eye": their text never names the show, so neither BM25 nor the bi-encoder can find them (all ranks 201). Meanwhile result 1 is "Falling Skies - Season 1-5 [Blu-ray]", which nobody judged and which counts as irrelevant | Product text lacks the series name; plus the funnel metric's lower bound | Index structured metadata (series, cast) with the text; judge top results before trusting a 0 |
| 2 | `aerial backpack for girls` | All 6 E products are Little Mermaid "Ariel" backpacks; "aerial" never matches "Ariel" in BM25, and the bi-encoder reads "aerial" as the word, not the character | Misspelled named entity | Query spelling correction against a catalogue entity list; character-name synonyms |
| 3 | `irobot mospedia` | The shopper wants *Genesis Climber Mospeada* (an anime) and a Riobot figure of it; the retrievers lock onto the brand "iRobot" and return robot mops in all top 5 | A misspelling that collides with a strong brand | Spelling correction; a brand feature that checks the rest of the query is consistent with the brand's catalogue |
| 4 | `sun dress` | All five top results are sundresses (MSBASIC, Riviera Sun, Red Dot), none judged; the judged E dresses sit at dense ranks 34 and beyond | Not an error: the funnel metric counts unjudged products as 0 | Report Task 1 nDCG next to the funnel number (done everywhere); collect judgements for top results |
| 5 | `1 ear headset without microphone` | The top 5 are earphones and headsets, mostly with microphones; one E label is a gaming headset *with* a microphone | Negation is hard for every stage, and the label itself contradicts the query | Negation-aware features or query rewriting; treat ESCI labels as noisy (label noise caps any ranker) |

Patterns behind the numbers:

* Retrieval misses are dominated by vocabulary gaps (misspellings, product text that lacks the
  attribute the query names) rather than by ranking depth: raising the candidate count would
  not help cases 1-3, because the E products are outside both retrievers' top 200.
* On negation queries LambdaMART is *worse* than retrieval order (0.301 vs 0.313 nDCG@10):
  its overlap features reward products that contain the negated word. The cross-encoders read
  the query as a whole and recover (student cascade 0.327, teacher 0.359).
