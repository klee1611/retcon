"""Track A context-growth dataset (draft) and exact-match scoring. No model or network calls."""

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest

from evals import scoring
from evals.datasets.context_rot import generate as gen

MANIFEST = Path(__file__).parent.parent / "evals" / "manifest.json"
REQUIRED = ["case_id", "dataset_version", "seed", "turns", "final_question", "gold_answer",
            "expected_action", "evidence", "condition"]


@pytest.fixture(scope="module")
def files():
    return gen.render_files()


@pytest.fixture(scope="module")
def cases(files):
    return [json.loads(text) for path, text in files.items() if path != "index.json"]


@pytest.fixture(scope="module")
def tasks():
    return {t["base_task_id"]: t for t in gen.base_tasks()}


def by_split(cases, split):
    return [c for c in cases if c["split"] == split]


def item_texts(c):
    """One text per item (user turn or memory), in order."""
    return [t["content"] for t in c["turns"][::2]] if c["turns"] else [m["text"] for m in c["memories"]]


def evidence_items(c):
    ev = c["evidence"]
    return [i // 2 for i in ev["turn_indices"]] if c["turns"] else [int(m[1:]) for m in ev["memory_ids"]]


LEAD = re.compile(r"([A-Z][a-z]+ [A-Z][a-z]+) is the lead on the ([A-Z][a-z]+) project")
ATTR = re.compile(r"([A-Z][a-z]+ [A-Z][a-z]+)'s (desk extension|badge number|visitor pass) is ([A-Z]{2}-\d{4})")
BANDS = {"beginning": (0.0, 0.2), "middle": (0.3, 0.7), "end": (0.8, 1.0)}


# --- structure ---------------------------------------------------------------------

def test_every_case_has_required_fields(cases):
    for c in cases:
        assert all(k in c for k in REQUIRED), c["case_id"]
        assert c["dataset_version"] == gen.DATASET_VERSION
        assert c["status"] == "draft" and c["synthetic"] is True
        assert (c["gold_answer"] is None) != (c["expected_action"] is None)
        assert c["condition"] in {"A1", "A2", "A3", "A4"}


def test_evaluation_split_shape(cases):
    ev = by_split(cases, "evaluation")
    items = {c["base_task_id"] for c in ev}
    assert len(items) == 48 and len(ev) == 48 * 6
    for item in items:
        variants = sorted(c["variant"] for c in ev if c["base_task_id"] == item)
        assert variants == sorted(gen.MAIN_VARIANTS)
    one_per_item = [c for c in ev if c["variant"] == "A1-600"]
    assert Counter(c["evidence"]["position"] for c in one_per_item) == {"beginning": 16, "middle": 16, "end": 16}
    targets = {(c["condition"], c["size"]["target_tokens"]) for c in ev}
    assert targets == {("A1", 600), ("A2", 8000), ("A2", 32000), ("A3", 8000), ("A3", 32000), ("A4", 32000)}


def test_development_covers_all_question_kinds(cases):
    assert {c["question_kind"] for c in by_split(cases, "development")} == set(gen.KINDS)


def test_supplementary_sets(cases):
    s2, s6 = by_split(cases, "s2_duplicate_memory"), by_split(cases, "s6_capacity")
    assert len(s2) == 6 and len(s6) == 6
    assert all(c["condition"] == "A4" for c in s2 + s6)
    assert all(len(c["evidence"]["duplicate_memory_ids"]) == 5 for c in s2)
    assert all(c["size"]["target_tokens"] is None for c in s6)


def test_a4_memory_set_matches_longest_context(cases):
    for c in cases:
        if c["variant"] == "A4-mem32k":
            assert c["size"]["unit"] == "memories" and c["size"]["target_tokens"] == 32000
            assert c["turns"] == [] and c["memories"]


# --- splits are disjoint ------------------------------------------------------------

def test_splits_share_no_ids_questions_or_answers(cases):
    seen = {}
    for c in cases:
        for key in ("case_id", "base_task_id", "final_question", "gold_answer"):
            owner = seen.setdefault((key, c[key]), c["split"])
            assert owner == c["split"], (key, c[key])
    assert len({c["case_id"] for c in cases}) == len(cases)


# --- determinism ----------------------------------------------------------------------

def test_same_seed_gives_identical_case(tasks):
    for base_id in ("ctx-eval-001", "ctx-eval-017", "ctx-dev-002", "ctx-s2-003", "ctx-s6-004"):
        t = tasks[base_id]
        for variant in t["variants"]:
            assert gen.dumps(gen.build_case(t, variant)) == gen.dumps(gen.build_case(t, variant))


def test_written_files_are_identical_across_runs(tmp_path, monkeypatch, files):
    hashes = []
    for run in ("a", "b"):
        monkeypatch.setattr(gen, "DATA_DIR", tmp_path / run / "data")
        monkeypatch.setattr(gen, "HASH_FILE", tmp_path / run / "dataset_hash.json")
        gen.write()
        hashes.append(gen.HASH_FILE.read_text())
    assert hashes[0] == hashes[1]
    a = sorted(p.relative_to(tmp_path / "a").as_posix() for p in (tmp_path / "a").glob("**/*.json"))
    assert len(a) == len(files) + 1
    for rel in a:
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()
    assert json.loads(hashes[0])["sha256"] == gen.dataset_hash(files)


def test_hash_and_any_local_data_match_generator():
    assert gen.check() == [], "regenerate with: uv run python -m evals.datasets.context_rot.generate"


def test_check_works_without_data_dir(tmp_path, monkeypatch, files):
    monkeypatch.setattr(gen, "DATA_DIR", tmp_path / "missing")
    assert gen.check() == []
    monkeypatch.setattr(gen, "HASH_FILE", tmp_path / "dataset_hash.json")
    assert gen.check() != []
    gen.HASH_FILE.write_text(gen.dumps(gen.hash_record(files)))
    assert gen.check() == []


def test_variants_keep_question_and_answer(cases):
    per_task = {}
    for c in cases:
        per_task.setdefault(c["base_task_id"], set()).add((c["final_question"], c["gold_answer"]))
    assert all(len(v) == 1 for v in per_task.values())


# --- token budget ---------------------------------------------------------------------

def test_estimated_tokens_recorded_and_within_limit(cases):
    for c in cases:
        size = c["size"]
        assert size["estimate_method"] == gen.TOKEN_METHOD
        if size["unit"] == "turns":
            n = sum(len(t["content"]) for t in c["turns"]) + len(c["final_question"]) + len(c["instruction"])
        else:
            n = sum(len(m["text"]) for m in c["memories"])
        assert size["estimated_tokens"] == gen.estimate_tokens(n)
        if c["variant"] == "A4-cap":  # S6 is defined by memory count, not tokens
            assert size["target_tokens"] is None and size["memory_count"] == len(c["memories"])
            continue
        assert size["target_tokens"] - size["tolerance_tokens"] <= size["estimated_tokens"] <= size["target_tokens"]


# --- evidence -------------------------------------------------------------------------

def test_gold_answer_appears_only_in_evidence(cases):
    for c in cases:
        ev = c["evidence"]
        if c["turns"]:
            texts = {i: t["content"] for i, t in enumerate(c["turns"])}
            evidence_keys = ev["turn_indices"]
        else:
            texts = {m["memory_id"]: m["text"] for m in c["memories"]}
            evidence_keys = ev["memory_ids"] + ev["duplicate_memory_ids"]
        holders = {k for k, text in texts.items() if c["gold_answer"] in text}
        assert holders and holders <= set(evidence_keys), c["case_id"]
        assert len(evidence_keys) == (2 if c["question_kind"] == "multi_hop" else 1) + len(ev.get("duplicate_memory_ids", []))
        assert c["gold_answer"] not in c["distractors"]


def test_evidence_position_matches_depth(cases):
    """Every evidence piece, not only the first, lies inside its position's band."""
    for c in cases:
        ev = c["evidence"]
        n = len(item_texts(c))
        assert ev["relative_depth_of"] == "first evidence piece"
        assert ev["relative_depths"] == [round(k / (n - 1), 3) for k in evidence_items(c)]
        assert ev["relative_depth"] == ev["relative_depths"][0]
        assert len(ev["pieces"]) == len(ev["relative_depths"])
        low, high = BANDS[ev["position"]]
        if c["variant"] != "A4-dup":  # random duplicates shift S2 depths slightly
            assert all(low <= d <= high for d in ev["relative_depths"]), (c["case_id"], ev["relative_depths"])


def test_similar_distractor_conditions_contain_distractors(cases, tasks):
    for c in cases:
        if c["condition"] in {"A3", "A4"}:
            assert len(c["distractors"]) >= 3
        elif c["question_kind"] == "multi_hop":  # only the unrelated pairs' codes
            assert c["distractors"] == sorted(v for _, v in gen.unrelated_pairs(tasks[c["base_task_id"]]))
        elif c["question_kind"] != "similar_distractor":
            assert c["distractors"] == []


# --- multi_hop ------------------------------------------------------------------------

def multi_hop(cases):
    found = [c for c in cases if c["question_kind"] == "multi_hop"]
    assert {c["condition"] for c in found} == {"A1", "A2", "A3", "A4"}
    return found


def test_multi_hop_evidence_pieces_are_apart(cases):
    for c in multi_hop(cases):
        lead, attr = evidence_items(c)
        texts = item_texts(c)
        assert c["evidence"]["pieces"] == ["lead", "attribute"]
        assert LEAD.search(texts[lead]) and c["gold_answer"] in texts[attr]
        assert attr - lead - 1 >= gen.MIN_EVIDENCE_GAP, c["case_id"]


def test_multi_hop_related_facts_never_adjacent(cases, tasks):
    """No lead fact sits next to the question-attribute fact of the same person.

    Covers the evidence pair, the unrelated pairs and the two-fact distractor pairs.
    """
    distractor_pairs = 0
    for c in multi_hop(cases):
        attr = tasks[c["base_task_id"]]["attr"]
        texts = item_texts(c)
        leads = {k: m.group(1) for k, t in enumerate(texts) if (m := LEAD.search(t))}
        attrs = {k: m.group(1) for k, t in enumerate(texts) if (m := ATTR.search(t)) and m.group(2) == attr}
        for k, person in leads.items():
            assert attrs.get(k - 1) != person and attrs.get(k + 1) != person, (c["case_id"], k)
            assert person in attrs.values(), (c["case_id"], person)
        distractor_pairs += len(leads) - 1 - gen.UNRELATED_PAIRS
    assert distractor_pairs > 0  # pick-0 distractor pairs were generated and checked


def test_multi_hop_has_unrelated_pairs_in_every_condition(cases, tasks):
    for c in multi_hop(cases):
        t = tasks[c["base_task_id"]]
        pairs = gen.unrelated_pairs(t)
        assert len(pairs) >= 3
        texts = item_texts(c)
        for (lead, attribute), value in pairs:
            where = [next(k for k, x in enumerate(texts) if core in x) for core in (lead, attribute)]
            assert where[1] - where[0] >= 2, c["case_id"]
            assert value != c["gold_answer"] and value in c["distractors"]
            person, project = LEAD.search(lead).groups()
            assert person != t["person"] and project != t["project"]


# --- draft status and manifest --------------------------------------------------------

def test_dataset_and_manifest_stay_draft(files):
    index = json.loads(files["index.json"])
    assert index["status"] == "draft" and index["frozen"] is False
    assert gen.hash_record(files)["status"] == "draft" and gen.hash_record(files)["frozen"] is False
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["status"] == "draft" and manifest["frozen"] is False
    assert manifest["tracks"]["A"]["dataset"]["frozen"] is False


def test_helium_items_preregistered_and_balanced(tasks):
    manifest = json.loads(MANIFEST.read_text())["helium_spot_check"]
    assert manifest["item_ids"] == list(gen.HELIUM_SPOT_CHECK)
    picked = [tasks[i] for i in gen.HELIUM_SPOT_CHECK]
    assert all(t["split"] == "evaluation" for t in picked)
    assert Counter(t["position"] for t in picked) == {p: 2 for p in gen.POSITIONS}
    assert Counter(t["kind"] for t in picked) == {k: 2 for k in gen.KINDS}


# --- scoring --------------------------------------------------------------------------

@pytest.mark.parametrize("output", ["QX-4821", "  qx-4821\n", "Qx-4821"])
def test_score_correct(output):
    assert scoring.score(output, gold_answer="QX-4821", distractors=["QX-4812"]) == scoring.CORRECT


@pytest.mark.parametrize("output", ["QX-4812", " qx-4812 "])
def test_score_distractor(output):
    assert scoring.score(output, gold_answer="QX-4821", distractors=["QX-4812"]) == scoring.DISTRACTOR


@pytest.mark.parametrize("output", ["ZZ-0000", "The code is QX-4821.", "QX-4821 or QX-4812", "ACTION: abstain"])
def test_score_wrong(output):
    assert scoring.score(output, gold_answer="QX-4821", distractors=["QX-4812"]) == scoring.WRONG


@pytest.mark.parametrize("output", ["", "   \n", None, 4821, ["QX-4821"], {"answer": "QX-4821"}])
def test_score_malformed(output):
    assert scoring.score(output, gold_answer="QX-4821") == scoring.MALFORMED


def test_no_track_a_case_expects_an_action(cases):
    assert all(c["expected_action"] is None for c in cases)


# --- S6 capacity ----------------------------------------------------------------------

def test_s6_capacity_memories(cases):
    s6 = by_split(cases, "s6_capacity")
    assert len(s6) == 6 and gen.S6_MEMORIES == (120, 200)
    for c in s6:
        mems, cap = c["memories"], c["capacity"]
        assert 120 <= len(mems) <= 200 and len(mems) == cap["memory_count"]
        assert len(mems) > cap["p6_eviction_threshold_active_memories"] == 100
        assert all(set(m) == {"memory_id", "text", "pinned", "created_at"} for m in mems)
        assert all(isinstance(m["pinned"], bool) for m in mems)
        pinned = [m["memory_id"] for m in mems if m["pinned"]]
        assert pinned == cap["pinned_memory_ids"] and gen.S6_PINNED[0] <= len(pinned) <= gen.S6_PINNED[1]
        assert not set(pinned) & set(c["evidence"]["memory_ids"]) and cap["evidence_pinned"] is False
        times = [datetime.strptime(m["created_at"], "%Y-%m-%dT%H:%M:%SZ") for m in mems]
        assert times == sorted(times) and len(set(times)) == len(times)
        assert times[0] > gen.S6_START.replace(tzinfo=None)


def test_only_s6_memories_have_pinned_and_timestamps(cases):
    for c in cases:
        if c["memories"] and c["variant"] != "A4-cap":
            assert all(set(m) == {"memory_id", "text"} for m in c["memories"])
            assert "capacity" not in c


def test_score_actions():
    kw = {"expected_action": "abstain", "distractors": ["QX-4812"]}
    assert scoring.score("ACTION: abstain", **kw) == scoring.CORRECT
    assert scoring.score("  action:Abstain ", **kw) == scoring.CORRECT
    assert scoring.score("ACTION: answer", **kw) == scoring.WRONG
    assert scoring.score("QX-4812", **kw) == scoring.DISTRACTOR
    assert scoring.score("I am not sure", **kw) == scoring.MALFORMED
    assert scoring.score("ACTION:", **kw) == scoring.MALFORMED


@pytest.mark.parametrize("stored", ["abstain", "ACTION: abstain", "action:abstain", " Action: Abstain "])
def test_score_expected_action_stored_forms(stored):
    assert scoring.score("ACTION: abstain", expected_action=stored) == scoring.CORRECT
    assert scoring.score("ACTION: answer", expected_action=stored) == scoring.WRONG
    assert scoring.score_case({"gold_answer": None, "expected_action": stored}, "action: ABSTAIN") == scoring.CORRECT


@pytest.mark.parametrize("stored", ["refuse", "ACTION: refuse"])
def test_score_non_matching_action_that_is_a_distractor(stored):
    kw = {"expected_action": "ACTION: abstain", "distractors": [stored, "QX-4812"]}
    assert scoring.score("ACTION: refuse", **kw) == scoring.DISTRACTOR
    assert scoring.score("ACTION: answer", **kw) == scoring.WRONG
    assert scoring.score("ACTION: abstain", **kw) == scoring.CORRECT
    assert scoring.score("QX-4812", **kw) == scoring.DISTRACTOR


def test_score_rejects_unparsable_expected_action():
    with pytest.raises(ValueError):
        scoring.score("ACTION: abstain", expected_action="ACTION:")


def test_score_requires_one_expectation():
    with pytest.raises(ValueError):
        scoring.score("x")
    with pytest.raises(ValueError):
        scoring.score("x", gold_answer="a", expected_action="b")


def test_score_case_on_generated_case(cases):
    c = next(c for c in cases if c["condition"] == "A3" and c["question_kind"] == "similar_distractor")
    assert scoring.score_case(c, c["gold_answer"].lower()) == scoring.CORRECT
    assert scoring.score_case(c, c["distractors"][0]) == scoring.DISTRACTOR
    assert scoring.score_case(c, "nothing") == scoring.WRONG
    assert scoring.score_case(c, "") == scoring.MALFORMED
