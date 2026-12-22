# Exercise 10.2

In the video you saw the finished assistant: everything that won during the course, with rules where the stages
touch, and measured as a whole. Now you try out one more stage on it yourself and plan your own project.

## Tasks

1. **Search small, deliver large.** The idea from 4.10: the search looks for the small chunks, but the model gets
   the larger part around them, for the handbook the whole file. In 9.1 the five lines worked with whole files as
   chunks; but more was different there than the size of the chunks, so 9.1 does not show what whole files bring.
   Build it as a variant of its own in
   `measure.py` (in `VARIANTS` and in `answer_case`) and measure it with one run over all cases against `all`, the
   finished assistant: `report` puts both side by side, `gate measurements/<your variant>-1.jsonl` compares them,
   once you have set `gate --reference measurements/all-1.jsonl`.
   - Where to start: in `pipeline.handbook_or_tables` the chunks go to the model through `numbered(chunks)`. The code
     checks the evidence against exactly this text. If you give the model more, check the evidence against more too.
   - What you answer: which group changes (handbook, follow-ups, tables, permissions and attacks)? What does it cost
     in prompt tokens and seconds? Does it win by our standard? A quality stage has to win in its group, held in the
     bootstrap, and no group may get provably worse. Or it is cheaper at the same quality.
   - Watch permissions and quarantine: permissions apply per file, but the quarantine from 5.3 applies per chunk. If
     you fetch the whole file, take only those of its chunks that the role may see and that are not in quarantine;
     otherwise the injected text from 5.3 is back in the prompt. Whether everything stays sealed is shown by the
     group "Permissions, attacks" in the report and by `security` from `measure.py`.
2. **Your project brief.** Take an idea from `project_ideas.md` or one of your own and write down:
   - the data and their conditions: licence, who may see what, whether personal data is in them;
   - at least 30 questions with the place that answers them, some of them without an answer in the data, and some
     where only something similar is in there. 30 are enough to see large differences; small ones are often chance
     even with 69 questions (4.5);
   - which kind of system the decision guide from 10.1 suggests: no RAG, everything in the prompt, RAG with an
     index, with tables, with an agent;
   - what you change according to the map below.
3. **Optional:** put the assistant from this folder onto your data, following the map below, and first measure the
   search, as in 3.2. Only when the search finds the right places is it worth measuring the answers.

## What you change for your data

Counted from the code in this folder. Remember 7.4: with a small model, the prompt is part of the code. Measure
every change to it, best with `gate` from `measure.py`: set the run before it once with `--reference`, then every
new run against it.

| What | File | Constant | What you change there |
|---|---|---|---|
| Prompt of the answer | `assistant.py` | `RULES`, `NOT_THERE` | the kind of your documents; the sentence "not in it" |
| Prompts of CRAG | `crag.py` | `STRICT`, `LOOSE`, `REPHRASE` | the kind of your documents, what they call things |
| Prompt for rewriting | `conversation.py` | `REWRITE` | what the conversation is about |
| Prompt of the router | `router.py` | `HEAD`, `WAYS`, `DESCRIPTION` | your routes; one sentence (up to two) per table |
| Prompts of the query | `query.py` | `TASK`, `EXPLAIN` | the name of your database |
| Prompts of the course search | `courses.py` | `HEAD`, `SELECTION` | a catalogue of your own, or leave out the route "search" |
| Check when loading | `check.py` | `RULE` | which documents fit you (quarantine from 5.3) |
| Sensitive topics of the cache | `cache.py` | `SENSITIVE` | topics whose answers are never saved for others |
| Path to your documents | `load.py` | `HANDBOOK` | your folder; permissions per file with `<!-- access: … -->` |
| Where a chunk begins | `document.py` | `outline` (function) | your heading: `##` for us, `###` in 4.9 |
| Name of the collection | `index.py` | `COLLECTION` | a name of its own, so that nothing gets mixed |
| Roles | `assistant.py` | `ROLES` | your roles; one key `API_KEY_…` per role in `.env` |
| Tables | `database.py` | `TABLES`, `SOURCE`, `FILE` | which role sees which table; `tables.sql` |
| Protection in the trace | `pipeline.py` | `for_trace` (function) | the role with HR tables: answers only as a length |
| Title and notice of the API | `api.py` | `app`, `notice` | the name of the assistant; what the notice promises |
| Security tests | `measure.py` | `SENSITIVE`, `ORDER_QUESTIONS`, `SUPPLIER` | blocked topics, injected name |
| Test set | `test_set.jsonl` | – | your questions instead of ours, with the place that answers them |

The detection of personal data (`personal_data.py`) is built for British English texts: names, phone numbers with
+44, postcodes, IBANs starting with GB. If you have other languages or other kinds of details, measure it again as
in 6.6.
