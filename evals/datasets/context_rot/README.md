# Track A context-growth dataset (`0.1.0-draft`)

**Status: draft, not frozen.** The dataset is frozen only after the development
pilot is reviewed and the final hash is recorded. Until then, `dataset_hash.json`
is a draft hash.

All data is synthetic. Names are built from random syllables and answers are
random codes such as `QX-4821`. No model, tokenizer or network service is
called.

While the dataset is a draft, the repository's source of truth is the
generator (`generate.py`) and its hash (`dataset_hash.json`), not the generated
files. `data/` is a local build output: generate it when you need the cases.

```sh
uv run python -m evals.datasets.context_rot.generate          # write data/ and dataset_hash.json
uv run python -m evals.datasets.context_rot.generate --check  # regenerate in memory; compare with
                                                              # dataset_hash.json, and with data/ if present
```

`--check` and the tests do not need `data/`: the tests build cases in memory
with `render_files()` or write them to a temporary directory. Run the
generator after any generator change so `dataset_hash.json` matches.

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
- **S6**: like A4, but defined by memory count, not tokens: each item stores
  between 120 and 200 memories (inclusive), above the P6 eviction threshold of
  100 active memories, so capacity eviction must remove some. S6 is not a
  long-context test and makes no claim about prompt size. Only S6 memories carry
  `pinned` (boolean) and `created_at` (see below); the other splits keep
  `memory_id` and `text` only.

Question kinds: `single_fact`, `multi_hop`, and `similar_distractor`.
`multi_hop` puts the answer behind two evidence pieces: who leads a project, then
that person's attribute. `similar_distractor` adds one lure fact to every
condition, including A1. The evaluation items are 16 of each kind. The
development items are 2 of each kind.

### multi_hop layout

- The two evidence pieces are never adjacent. They keep their order (lead, then
  attribute) and are separated by `max(2, 10% of the items)` other items, in
  every variant including A4 memories.
- Both pieces lie inside the position's band: for `beginning` the lead is the
  first item; for `end` the attribute is the last item; for `middle` the pair is
  centred on the middle item.
- Every multi_hop case, in every condition (A1–A4), also has 3 unrelated
  project/person pairs: another person leads another project (not a similar
  name), and that person has the same attribute as the question with a
  different code. They never answer the question and their codes never equal
  the gold answer. Because they answer the right attribute for the wrong lead,
  their codes are plausible wrong answers and are listed in `distractors`, also
  in A1 and A2. The same pairs appear in every variant of a base task.
- Related facts are always placed apart: the unrelated pairs and the two-fact
  distractor pairs (another lead on a similar-named project) get at least one
  other item between their halves, so adjacency is never a cue.

### S6 memory fields

Each S6 memory has `memory_id`, `text`, `pinned` and `created_at`.

- `created_at` is a synthetic UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) from a fixed
  start (2026-01-05 09:00) plus seeded gaps of 5 to 720 minutes. It increases
  with memory order, so a `beginning` evidence memory is among the oldest and an
  `end` one among the newest. The real clock is never read.
- Between 12 and 24 non-evidence memories per item are `pinned: true`; these must
  survive eviction. The evidence memory is never pinned, so capacity eviction
  can affect it.
- The case's `capacity` block records the memory count, the threshold (100), the
  pinned memory IDs and `evidence_pinned: false`.
- `size.target_tokens` is `null` for S6. `size.estimated_tokens` is still the
  `ceil(characters / 4)` estimate of that case's memory texts. The manifest's
  S6 token figure (40,000) is the earlier phase-derived estimate, not a
  measurement of these texts.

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
- expected output: `gold_answer`, or `expected_action`. `expected_action` may
  be stored as a bare name (`abstain`) or as `ACTION: abstain`; scoring treats
  both the same. No current track A case sets `expected_action`; all use answers.
- `distractors`: every distractor value present in the case, used by scoring.
  Values are bare (`QX-4812`) or, for action cases, a bare action name or
  `ACTION: <name>`.
- `evidence`: `position` (`beginning`, `middle` or `end`); `pieces` (`["fact"]`,
  or `["lead", "attribute"]` for multi_hop); `relative_depth`, which is the depth
  of the first evidence piece (`relative_depth_of: "first evidence piece"`);
  `relative_depths`, one per piece in the same order; and `turn_indices` or
  `memory_ids`, one per piece.
- `size`: the token target (or, for S6, `null` with `memory_count` and
  `memory_count_range`), the estimate, the tolerance and the estimate method.
- `capacity` (S6 only): see [S6 memory fields](#s6-memory-fields).
- `turns` (A1–A3) and `memories` (A4)

The output is deterministic: fixed seeds, insertion-ordered keys, no wall-clock
timestamps (S6 `created_at` values are synthetic and seeded), and LF line
endings.

## Token estimate and tolerance

Estimates use `ceil(characters / 4)`. This is an offline estimate, not a
tokenizer count.

- For turns, the estimate covers all turn contents, the final question and the
  instruction.
- For A4, it covers the memory texts.

Each token-targeted context (all variants except S6) lands in `[target − 64, target]` by this estimate, so no
case exceeds the 32,000-token manifest limit by estimate. Exact provider counts
cannot be produced offline, and the provider tokenizer may count more tokens
for the same text. The development pilot must record the provider-reported
input tokens. If any 32K variant exceeds the manifest limit, lower the targets
here and regenerate before freezing.

## Scoring

`evals/scoring.py` scores by exact match after collapsing whitespace and
ignoring case. It returns one of four labels:

- `correct`
- `distractor`: the output matches a known distractor value of the case. For an
  action case, a parsed action that is not the expected one is checked against
  the distractors (bare names or `ACTION: <name>`) before it is scored `wrong`.
- `wrong`
- `malformed`: the output is empty or not text, or no `ACTION: <name>` could be
  parsed when the case expects an action.
