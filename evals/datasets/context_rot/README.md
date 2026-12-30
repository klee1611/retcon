# Track A context-growth dataset (`0.1.0-draft`)

**Status: draft, not frozen.** The dataset is frozen only after the development
pilot is reviewed and the final hash is recorded. Until then, `dataset_hash.json`
is a draft hash.

All data is synthetic. Names are built from random syllables and answers are
random codes such as `QX-4821`. No model, tokenizer or network service is
called.

```sh
uv run python -m evals.datasets.context_rot.generate          # write data/ and dataset_hash.json
uv run python -m evals.datasets.context_rot.generate --check  # verify committed files
```

## Contents

| Split | Base tasks | Variants | Cases |
|---|---:|---|---:|
| `evaluation` | 48 (`ctx-eval-001`…`048`) | A1-600, A2-8k, A2-32k, A3-8k, A3-32k, A4-mem32k | 288 |
| `development` | 6 (`ctx-dev-*`) | same as evaluation | 36 |
| `s2_duplicate_memory` (S2) | 6 (`ctx-s2-*`) | A4-dup | 6 |
| `s6_capacity` (S6) | 6 (`ctx-s6-*`) | A4-cap | 6 |

- **A1**: short context of about 600 tokens, with neutral filler.
- **A2**: irrelevant filler at 8,000 and 32,000 tokens.
- **A3**: about half the filler states similar facts: a near-identical entity
  name, the same entity with a different attribute, or a nudged value. These are
  the distractors.
- **A4**: no turns. Instead there is a candidate memory set of about 32,000
  tokens, the length of the longest track A context, mixing neutral and
  similar-distractor memories. The evidence memory sits at the item's position.
- **S2**: like A4, plus three verbatim copies and two paraphrases of the
  evidence memory, inserted at random positions (`duplicate_memory_ids`).
- **S6**: like A4, but with a candidate memory set of about 64,000 tokens, twice
  the longest context. The set cannot fit into a single prompt, so it tests
  retrieval when the store exceeds context capacity.

Question kinds: `single_fact`, `multi_hop`, and `similar_distractor`.
`multi_hop` puts the answer behind two evidence turns: who leads a project, then
that person's attribute. `similar_distractor` adds one lure fact to every
condition, including A1. The evaluation items are 16 of each kind. The
development items are 2 of each kind.

Evidence positions in the evaluation split are 16 `beginning`, 16 `middle` and
16 `end`. Each base task keeps the same position, question and gold answer
across all its variants.

The Helium spot check pre-registers `ctx-eval-001`, `005`, `017`, `021`, `033`
and `034`, on variants A1-600 and A3-32k. That gives two items per position and
two per kind. The IDs are also recorded in `evals/manifest.json`.

## Case format

Each `data/<split>/<case_id>.json` holds these fields:

- identity: `case_id`, `base_task_id`, `dataset_version`, `status`,
  `synthetic`, `split`
- seeds: `seed` (per case) and `base_seed`
- condition: `condition` and `variant`
- question: `question_kind`, `final_question`, `instruction`
- expected output: `gold_answer`, or `expected_action` as `ACTION: <name>`. All
  current cases use answers.
- `distractors`: every distractor value present in the case, used by scoring.
- `evidence`: `position` (`beginning`, `middle` or `end`), `relative_depth`, and
  `turn_indices` or `memory_ids`.
- `size`: the token target, the estimate, the tolerance and the estimate method.
- `turns` (A1–A3) and `memories` (A4)

The output is deterministic: fixed seeds, insertion-ordered keys, no
timestamps, and LF line endings.

## Token estimate and tolerance

Estimates use `ceil(characters / 4)`. This is an offline estimate, not a
tokenizer count.

- For turns, the estimate covers all turn contents, the final question and the
  instruction.
- For A4, it covers the memory texts.

Each filled context lands in `[target − 64, target]` by this estimate, so no
case exceeds the 32,000-token manifest limit by estimate. Exact provider counts
cannot be produced offline, and the provider tokenizer may count more tokens
for the same text. The development pilot must record the provider-reported
input tokens. If any 32K variant exceeds the manifest limit, lower the targets
here and regenerate before freezing.

## Scoring

`evals/scoring.py` scores by exact match after collapsing whitespace and
ignoring case. It returns one of four labels:

- `correct`
- `distractor`: the output matches a known distractor value of the case.
- `wrong`
- `malformed`: the output is empty or not text, or no `ACTION: <name>` could be
  parsed when the case expects an action.
