# Solution 4.9

All runs use the eight laws and the 64 questions from `test_set_laws.jsonl`. "cut" counts the questions whose
evidence sentence is in no chunk as a whole. B2100 is a hit within a budget of 2,100 tokens, Tok@3 the tokens of the
first three chunks. The verdict is the same bootstrap as in 4.5 (10,000 draws). Depending on your computer, single
ranks and with them the numbers can differ slightly.

## Task 1: Fixed size 384

```
uv run python solution.py fixed_384
```

```
Variant                    Chunks avg tok  cut Hit@3   MRR  B2100  Tok@3
fixed 256                     204     251   11  0.59  0.50   0.77    763
fixed 384                     137     374    6  0.62  0.54   0.78  1,147
fixed 384 +10%                152     374    0  0.66  0.56   0.77  1,147
fixed 384 +20%                169     377    0  0.64  0.57   0.77  1,145
fixed 512                     103     498    4  0.69  0.60   0.75  1,532
```

- Here 384 lies between 256 and 512: it cuts 6 evidence sentences (11 and 4 for the other two), and its MRR of 0.54
  lies between 0.50 and 0.60. Only at the budget is it a hair above both (0.78), a difference of one or two
  questions. We did not compute a verdict for it; the numbers are hints.
- Do not count on such a smooth row. Every size moves every cut, and where a cut falls is chance: with other texts,
  one size can cut more sentences than a smaller one.
- What helps more than the right size: 10% overlap brings "cut" down to 0. The price: 152 chunks instead of 137, and
  169 with 20%. MRR rises only a little (0.54 to 0.57); a verdict on that we did not compute.

## Task 2: Recursive without the sentence level

```
uv run python solution.py no_sentence_level
```

```
Variant                    Chunks avg tok  cut Hit@3   MRR  B2100  Tok@3
recursive 128                 510     101    0  0.58  0.49   0.83    308
recursive 128 no sent.        510     101    0  0.58  0.49   0.83    308
recursive 256                 240     214    0  0.69  0.56   0.92    648
recursive 256 no sent.        240     214    0  0.69  0.56   0.92    648
recursive 128 no sent. vs recursive 128: MRR ±0.00  no difference
recursive 256 no sent. vs recursive 256: MRR ±0.00  no difference
```

- Without the sentence level, not a single evidence sentence gets cut, not even at 128 tokens. The chunks are the same,
  chunk for chunk.
- The counting shows why:

  ```python
  from chunking import n_tokens, read_laws, sentences

  lines = [line for text in read_laws().values() for line in text.splitlines()
           if line and not line.startswith("#")]
  sum(n_tokens(line) > 128 for line in lines)      # 2 of 1,484 lines
  sum(len(sentences(line)) > 1 for line in lines)  # 0
  ```

- The sentence level acts only when a line is longer than the limit **and** holds more than one sentence. British
  legislation puts every numbered paragraph and every list item on a line of its own, and no line holds a second
  sentence: a paragraph is one long sentence, often running on into its list items. Only 2 of 1,484 lines are longer
  than 128 tokens, and they too are one sentence each. Splitting at sentences finds nothing to split there, so the words are next either way.
- Our handbook is the other way round: 76 of its 123 lines hold several sentences, but none is longer than 26
  tokens. There the sentence level would act only with chunks of fewer than 26 tokens.
- So the sentence level is a safety net that these texts do not need, and it costs nothing. It matters for prose with
  long paragraphs, for example text extracted from a PDF without line breaks. The default list of LangChain
  (paragraphs, lines, words) would cut sentences there.
- In passing: recursive 128 is weaker than recursive 256 (MRR 0.49 against 0.56, budget 0.83 against 0.92). Small
  chunks cut no sentence here, but each one carries less around the answer. We did not compute a verdict for it.

## Task 3: The percentile in semantic chunking

```
uv run python solution.py percentiles
```

```
Variant                    Chunks avg tok  cut Hit@3   MRR  B2100  Tok@3    Time
semantic p80                  341     150    0  0.62  0.59   0.75    893    25 s
semantic p90                  177     290    0  0.67  0.59   0.69  1,561    24 s
semantic p95                   95     540    0  0.75  0.59   0.56  2,818    26 s
```

- The higher the percentile, the fewer cuts: 341, 177 and 95 chunks, on average 150, 290 and 540 tokens.
- What you gain with fewer cuts: Hit@3 rises from 0.62 to 0.75, because three large chunks cover more of the law.
  MRR does not move (0.59 all three times): the first hit is not found any earlier.
- What you lose: three chunks cost three times the tokens (893 against 2,818), and at the budget of 2,100 tokens p95
  falls from 0.75 to 0.56. Fewer cuts buy hits at a fixed k with tokens; at the same budget they are a loss. We did
  not compute a verdict for it.
- The time stays the same: it goes almost entirely into embedding the sentences, not into cutting.

## Task 4: Which part of the header line works?

```
uv run python solution.py header
```

```
Variant                    Chunks avg tok  cut Hit@3   MRR  B2100  Tok@3
structure 512 no header       178     275    0  0.80  0.66   0.84    993
structure 512 prov. only      178     285    0  0.77  0.68   0.86  1,035
structure 512                 178     294    0  0.83  0.71   0.88  1,045
structure 512 prov. only vs structure 512 no header: MRR +0.02  may be chance
structure 512 vs structure 512 prov. only: MRR +0.03  holds, narrowly
```

- The provision alone ("Regulation 12 Rest breaks") brings +0.02, which may be chance (16 questions better,
  8 worse). Law and part on top bring +0.03, and that holds, but only narrowly: the range ends just above zero
  (11 questions better, 4 worse).
- Odd at first sight: the whole header line against none (K6 in the video, +0.05) may be chance, although its
  second step on its own holds. The bootstrap looks at the questions, not only at the mean: in the second step few
  questions change, almost all upwards; from no header to the whole line 25 questions change, 6 of them downwards.
  More movement in both directions makes the range wider.
- So which part works cannot be said with 64 questions. "Holds, narrowly" is a hint, not a key message, and with
  three comparisons on the same variants the strict reckoning from the video would weigh it down further. A guess to
  check: the name of the law helps questions that name a law ("on maternity leave"), the title of the provision helps
  questions that name its topic. Checking that would need more questions, split by these two kinds.
