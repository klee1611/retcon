"""Deterministic generator for the track A context-growth dataset (draft, not frozen).

All content is synthetic: names are built from random syllables and values are
random codes. Nothing here calls a model, a tokenizer or any network service.

    uv run python -m evals.datasets.context_rot.generate          # write data/ and the hash
    uv run python -m evals.datasets.context_rot.generate --check  # verify the hash (and data/ if present)

While the dataset is a draft, only this generator and dataset_hash.json are the
committed source of truth; data/ is a local build output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

DATASET = "track_a_context_rot"
DATASET_VERSION = "0.1.0-draft"
STATUS = "draft"
FROZEN = False
MASTER_SEED = 20261231

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
HASH_FILE = HERE / "dataset_hash.json"

CHARS_PER_TOKEN = 4
TOKEN_METHOD = (
    "ceil(characters / 4); turns: all turn contents + final question + instruction; "
    "memories: all memory texts. Offline estimate, no tokenizer call."
)
# Filled contexts land in [target - TOKEN_SLACK, target] by the estimate above.
TOKEN_SLACK = 64
INSTRUCTION = "Answer the final question using only the information above. Reply with only the requested value."

POSITIONS = ("beginning", "middle", "end")
KINDS = ("single_fact", "multi_hop", "similar_distractor")

# variant -> (condition, target tokens, unit, filler); None = defined by memory count instead
VARIANTS = {
    "A1-600": ("A1", 600, "turns", "irrelevant"),
    "A2-8k": ("A2", 8000, "turns", "irrelevant"),
    "A2-32k": ("A2", 32000, "turns", "irrelevant"),
    "A3-8k": ("A3", 8000, "turns", "similar"),
    "A3-32k": ("A3", 32000, "turns", "similar"),
    "A4-mem32k": ("A4", 32000, "memories", "similar"),
    "A4-dup": ("A4", 32000, "memories", "similar"),  # S2: evidence stored several times
    "A4-cap": ("A4", None, "memories", "similar"),  # S6: defined by memory count, see S6_MEMORIES
}

# S6 capacity items: stored memory count per item (inclusive), above the P6 eviction threshold.
S6_MEMORIES = (120, 200)
P6_EVICTION_THRESHOLD = 100  # active memories
S6_PINNED = (12, 24)  # pinned memories per S6 item (inclusive), never the evidence
S6_START = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)  # synthetic clock start; never the real clock
S6_GAP_MINUTES = (5, 720)

# multi_hop: unrelated project/person pairs added to every condition, and the minimum
# number of other items between the two evidence pieces.
UNRELATED_PAIRS = 3
MIN_EVIDENCE_GAP = 2
EVIDENCE_GAP_FRACTION = 0.1
MAIN_VARIANTS = ("A1-600", "A2-8k", "A2-32k", "A3-8k", "A3-32k", "A4-mem32k")

# split -> (id prefix, item count, variants, question kinds)
SPLITS = {
    "evaluation": ("ctx-eval", 48, MAIN_VARIANTS, KINDS),
    "development": ("ctx-dev", 6, MAIN_VARIANTS, KINDS),
    "s2_duplicate_memory": ("ctx-s2", 6, ("A4-dup",), ("single_fact",)),
    "s6_capacity": ("ctx-s6", 6, ("A4-cap",), ("single_fact",)),
}

# Two per evidence position and two per question kind; run on A1-600 and A3-32k.
HELIUM_SPOT_CHECK = ("ctx-eval-001", "ctx-eval-005", "ctx-eval-017", "ctx-eval-021", "ctx-eval-033", "ctx-eval-034")
HELIUM_VARIANTS = ("A1-600", "A3-32k")

SYLLABLES = ["ka", "ri", "mo", "ve", "lu", "sa", "to", "ne", "bi", "ro", "da", "fe", "li", "zu", "pa", "no", "te", "mi", "go", "ha"]
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
PLACES = ["Hall", "Studio", "Depot", "Annex", "Lodge", "Yard", "Works", "Gallery"]
ATTRS = ["door code", "booking reference", "locker code", "storage unit code",
         "parking permit", "shuttle pass", "invoice number", "alarm code"]
PERSON_ATTRS = ["desk extension", "badge number", "visitor pass"]

FACT_TEMPLATES = ["Quick note for later: {core}.", "Please remember that {core}.",
                  "Just so you know, {core}.", "Writing this down here: {core}."]
ACKS = ["Got it, I will keep that in mind.", "Noted.", "Okay, I have written that down.", "Thanks, noted for later."]
SUBJECTS = ["I", "My cousin", "Our neighbor", "The book club", "My coworker", "My brother", "A friend from class"]
ACTIVITIES = [
    "tried a new soup recipe", "repotted the basil on the balcony", "took a long walk by the river",
    "worked on an old jigsaw puzzle", "read another chapter of a mystery novel", "fixed the squeaky kitchen door",
    "cleaned out the garden shed", "practiced a few songs on the guitar", "sorted a box of old photographs",
    "baked bread that came out a little flat", "watched a documentary about whales",
    "rearranged the living room furniture",
]
TIMES = ["last weekend", "this morning", "after dinner", "before the rain started",
         "on the way home", "yesterday afternoon", "late last night"]
COMMENTS = ["It was more fun than expected.", "It took longer than planned.", "Everyone seemed to enjoy it.",
            "I might do it again soon.", "Nothing special, but it was nice.", "The weather made it a bit tricky."]
REPLIES = ["That sounds relaxing.", "Thanks for sharing that.", "Nice, how did it turn out?", "Good to hear.",
           "That sounds like a good way to spend the time.", "Glad it went well."]


def estimate_tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


def derive_seed(*parts: object) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def cap(text: str) -> str:
    return text[0].upper() + text[1:]


# --- synthetic names and values -------------------------------------------------

def make_name(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(3)).capitalize()


def similar_name(rng: random.Random, name: str) -> str:
    while (other := name[:-2] + rng.choice(SYLLABLES)) == name:
        pass
    return other


def random_value(rng: random.Random) -> str:
    return "".join(rng.choice(LETTERS) for _ in range(2)) + "-" + "".join(rng.choice("0123456789") for _ in range(4))


def similar_value(rng: random.Random, value: str) -> str:
    """Same letters, digits nudged: one swap or one changed digit."""
    letters, digits = value.split("-")
    while True:
        d = list(digits)
        i = rng.randrange(4)
        if rng.random() < 0.5 and i < 3:
            d[i], d[i + 1] = d[i + 1], d[i]
        else:
            d[i] = rng.choice("0123456789")
        if (other := f"{letters}-{''.join(d)}") != value:
            return other


def similar_entity(rng: random.Random, name: str, place: str) -> str:
    if rng.random() < 0.5:
        return f"{name} {rng.choice([p for p in PLACES if p != place])}"
    return f"{similar_name(rng, name)} {place}"


# --- base tasks -------------------------------------------------------------------

def base_tasks() -> list[dict]:
    """Every base task in every split, drawn from one RNG so names and values never repeat."""
    rng = random.Random(MASTER_SEED)
    used: set[str] = set()

    def fresh(make):
        while (x := make(rng)) in used:
            pass
        used.add(x)
        return x

    tasks = []
    for split, (prefix, count, variants, kinds) in SPLITS.items():
        for i in range(count):
            base_id = f"{prefix}-{i + 1:03d}"
            t = {"base_task_id": base_id, "split": split, "kind": kinds[i * len(kinds) // count],
                 "position": POSITIONS[i % 3], "seed": derive_seed(MASTER_SEED, base_id),
                 "variants": variants, "lure": None}
            value = fresh(random_value)
            if t["kind"] == "multi_hop":
                first, last, project = fresh(make_name), fresh(make_name), fresh(make_name)
                attr = rng.choice(PERSON_ATTRS)
                person = f"{first} {last}"
                t.update(first=first, last=last, person=person, project=project, attr=attr, value=value,
                         question=f"What is the {attr} of the lead on the {project} project?",
                         evidence=[f"{person} is the lead on the {project} project", f"{person}'s {attr} is {value}"])
            else:
                name, place, attr = fresh(make_name), rng.choice(PLACES), rng.choice(ATTRS)
                entity = f"{name} {place}"
                t.update(name=name, place=place, entity=entity, attr=attr, value=value,
                         question=f"What is the {attr} for {entity}?",
                         evidence=[f"the {attr} for {entity} is {value}"])
                if t["kind"] == "similar_distractor":
                    lure_value = similar_value(rng, value)
                    used.add(lure_value)
                    t["lure"] = (f"the {attr} for {similar_entity(rng, name, place)} is {lure_value}", lure_value)
            tasks.append(t)
    return tasks


def distractor(rng: random.Random, t: dict) -> tuple[list[str], str]:
    """Facts that look like the evidence but never answer the question."""
    v = similar_value(rng, t["value"]) if rng.random() < 0.7 else random_value(rng)
    while v == t["value"]:
        v = random_value(rng)
    pick = rng.randrange(3)
    if t["kind"] == "multi_hop":
        if pick == 0:
            while (other := f"{make_name(rng)} {make_name(rng)}") == t["person"]:
                pass
            project = similar_name(rng, t["project"])
            return [f"{other} is the lead on the {project} project", f"{other}'s {t['attr']} is {v}"], v
        if pick == 1:
            attr = rng.choice([a for a in PERSON_ATTRS if a != t["attr"]])
            return [f"{t['person']}'s {attr} is {v}"], v
        return [f"{t['first']} {similar_name(rng, t['last'])}'s {t['attr']} is {v}"], v
    attr, entity = t["attr"], t["entity"]
    if pick == 0:
        entity = similar_entity(rng, t["name"], t["place"])
    elif pick == 1:
        attr = rng.choice([a for a in ATTRS if a != t["attr"]])
    else:
        while (entity := f"{make_name(rng)} {rng.choice(PLACES)}") == t["entity"]:
            pass
    return [f"the {attr} for {entity} is {v}"], v


def unrelated_pairs(t: dict) -> list[tuple[list[str], str]]:
    """multi_hop only: other leads on other (not similar) projects, each with the same attribute.

    The same pairs appear in every variant of the base task. Their codes answer the attribute for
    the wrong lead, so they are plausible wrong answers and are scored as distractors.
    """
    rng = random.Random(derive_seed(t["seed"], "unrelated_pairs"))
    taken_names = {t["first"], t["last"], t["project"]}
    taken_values = {t["value"]}
    pairs = []
    for _ in range(UNRELATED_PAIRS):
        while (project := make_name(rng)) in taken_names:
            pass
        while (person := f"{make_name(rng)} {make_name(rng)}") == t["person"] or project in person:
            pass
        while (value := random_value(rng)) in taken_values:
            pass
        taken_names.add(project)
        taken_values.add(value)
        pairs.append(([f"{person} is the lead on the {project} project", f"{person}'s {t['attr']} is {value}"], value))
    return pairs


# --- items: one exchange (turns) or one memory ----------------------------------

def fact_items(rng: random.Random, cores: list[str], tag: str, value: str | None, as_memory: bool) -> list[dict]:
    items = []
    for core in cores:
        parts = [cap(core) + "."] if as_memory else [rng.choice(FACT_TEMPLATES).format(core=core), rng.choice(ACKS)]
        items.append({"tag": tag, "parts": parts, "values": []})
    if value is not None:
        items[-1]["values"] = [value]
    return items


def neutral_item(rng: random.Random, as_memory: bool, small: bool) -> dict:
    if as_memory:
        return {"tag": "filler", "parts": [f"The user {rng.choice(ACTIVITIES)} {rng.choice(TIMES)}."], "values": []}
    sentences = []
    for _ in range(1 if small else rng.randint(1, 3)):
        sentences.append(f"{rng.choice(SUBJECTS)} {rng.choice(ACTIVITIES)} {rng.choice(TIMES)}.")
        if not small and rng.random() < 0.5:
            sentences.append(rng.choice(COMMENTS))
    return {"tag": "filler", "parts": [" ".join(sentences), rng.choice(REPLIES)], "values": []}


def chars(items: list[dict]) -> int:
    return sum(len(p) for item in items for p in item["parts"])


def insert_apart(rng: random.Random, items: list[dict], pair: list[dict]) -> None:
    """Insert two related items in order, with at least one other item between them."""
    if not items:
        raise ValueError("need at least one other item to separate a pair")
    i = rng.randrange(len(items))
    j = rng.randint(i + 2, len(items) + 1)
    items.insert(i, pair[0])
    items.insert(j, pair[1])


def evidence_slots(position: str, n: int, pieces: int) -> list[int]:
    """Final indices of the evidence pieces in a list of n items.

    One piece sits at the first, middle or last index. Two pieces (multi_hop) keep their
    order and are separated by max(MIN_EVIDENCE_GAP, 10% of n) other items, placed so that
    both pieces stay inside the position's band: from the start, centred on the middle, or
    ending at the last index.
    """
    if pieces == 1:
        return [{"beginning": 0, "middle": (n - 1) // 2, "end": n - 1}[position]]
    span = max(MIN_EVIDENCE_GAP, round(EVIDENCE_GAP_FRACTION * n)) + 1
    start = {"beginning": 0, "middle": (n - 1) // 2 - span // 2, "end": n - 1 - span}[position]
    return [start, start + span]


def synthetic_timestamps(rng: random.Random, n: int) -> list[str]:
    """Increasing created_at values from a fixed synthetic start with random gaps."""
    at, out = S6_START, []
    for _ in range(n):
        at += timedelta(minutes=rng.randint(*S6_GAP_MINUTES))
        out.append(at.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return out


def build_case(task: dict, variant: str) -> dict:
    condition, target, unit, filler = VARIANTS[variant]
    seed = derive_seed(task["seed"], variant)
    rng = random.Random(seed)
    as_memory = unit == "memories"
    capacity = variant == "A4-cap"

    evidence = fact_items(rng, task["evidence"], "evidence", None, as_memory)
    lure = fact_items(rng, [task["lure"][0]], "lure", task["lure"][1], as_memory) if task["lure"] else []
    duplicates = []
    if variant == "A4-dup":
        paraphrases = [f"{task['entity']} uses {task['value']} as its {task['attr']}",
                       f"the {task['attr']} of {task['entity']} is {task['value']}"]
        duplicates = [{**evidence[0], "tag": "duplicate"} for _ in range(3)]
        duplicates += fact_items(rng, paraphrases, "duplicate", None, as_memory)
    # Two-item units are related facts that must be placed apart.
    pairs = [fact_items(rng, cores, "unrelated_pair", value, as_memory)
             for cores, value in (unrelated_pairs(task) if task["kind"] == "multi_hop" else [])]
    fixed = evidence + lure + duplicates + [item for p in pairs for item in p]

    def filler_unit(small: bool) -> list[dict]:
        if filler == "similar" and rng.random() < 0.5:
            cores, value = distractor(rng, task)
            return fact_items(rng, cores, "distractor", value, as_memory)
        return [neutral_item(rng, as_memory, small=small)]

    units: list[list[dict]] = []
    if capacity:
        memory_count = rng.randint(*S6_MEMORIES)
        room = memory_count - len(fixed)
        while room > 0:
            if len(new := filler_unit(small=False)) <= room:
                units.append(new)
                room -= len(new)
    else:
        budget = CHARS_PER_TOKEN * target - chars(fixed)
        if not as_memory:
            budget -= len(task["question"]) + len(INSTRUCTION)
        misses = 0
        while misses < 50:
            new = filler_unit(small=budget < 1000)
            if chars(new) <= budget:
                units.append(new)
                budget -= chars(new)
                misses = 0
            else:
                misses += 1

    items = [u[0] for u in units if len(u) == 1]
    for pair in [u for u in units if len(u) == 2] + pairs:
        insert_apart(rng, items, pair)

    n = len(items) + len(evidence) + len(lure)
    placed = dict(zip(evidence_slots(task["position"], n, len(evidence)), evidence, strict=True))
    if lure:
        lure_position = POSITIONS[(POSITIONS.index(task["position"]) + 1) % 3]
        placed[evidence_slots(lure_position, n, 1)[0]] = lure[0]
    others = iter(items)
    items = [placed[k] if k in placed else next(others) for k in range(n)]
    for dup in duplicates:
        items.insert(rng.randint(0, len(items)), dup)

    def depth(k: int) -> float:
        return round(k / max(1, len(items) - 1), 3)

    ev_index = [k for k, item in enumerate(items) if item["tag"] == "evidence"]
    location = {"position": task["position"],
                "pieces": ["lead", "attribute"] if task["kind"] == "multi_hop" else ["fact"],
                "relative_depth": depth(ev_index[0]),
                "relative_depth_of": "first evidence piece",
                "relative_depths": [depth(k) for k in ev_index]}
    turns, memories = [], []
    if as_memory:
        memories = [{"memory_id": f"m{k:04d}", "text": item["parts"][0]} for k, item in enumerate(items)]
        location["memory_ids"] = [f"m{k:04d}" for k in ev_index]
        location["duplicate_memory_ids"] = [f"m{k:04d}" for k, i in enumerate(items) if i["tag"] == "duplicate"]
        used = sum(len(m["text"]) for m in memories)
    else:
        for item in items:
            turns += [{"role": "user", "content": item["parts"][0]}, {"role": "assistant", "content": item["parts"][1]}]
        location["turn_indices"] = [2 * k for k in ev_index]
        used = sum(len(t["content"]) for t in turns) + len(task["question"]) + len(INSTRUCTION)

    size = {"unit": unit, "target_tokens": target, "estimated_tokens": estimate_tokens(used),
            "tolerance_tokens": TOKEN_SLACK, "estimate_method": TOKEN_METHOD}
    capacity_info = None
    if capacity:
        candidates = [k for k in range(len(items)) if k not in ev_index]
        pinned = set(rng.sample(candidates, rng.randint(*S6_PINNED)))
        for k, (memory, at) in enumerate(zip(memories, synthetic_timestamps(rng, len(memories)), strict=True)):
            memory["pinned"] = k in pinned
            memory["created_at"] = at
        size = {"unit": unit, "target_tokens": None, "memory_count": len(memories),
                "memory_count_range": list(S6_MEMORIES), "estimated_tokens": estimate_tokens(used),
                "tolerance_tokens": None, "estimate_method": TOKEN_METHOD}
        capacity_info = {
            "p6_eviction_threshold_active_memories": P6_EVICTION_THRESHOLD,
            "memory_count": len(memories),
            "pinned_memory_ids": [f"m{k:04d}" for k in sorted(pinned)],
            "evidence_pinned": False,
            "timestamp_field": "created_at",
            "timestamp_note": "synthetic, increasing with memory order from a fixed start; not the real clock",
        }

    case = {
        "case_id": f"{task['base_task_id']}--{variant}",
        "base_task_id": task["base_task_id"],
        "dataset": DATASET,
        "dataset_version": DATASET_VERSION,
        "status": STATUS,
        "synthetic": True,
        "split": task["split"],
        "seed": seed,
        "base_seed": task["seed"],
        "condition": condition,
        "variant": variant,
        "question_kind": task["kind"],
        "final_question": task["question"],
        "instruction": INSTRUCTION,
        "gold_answer": task["value"],
        "expected_action": None,
        "distractors": sorted({v for item in items for v in item["values"]}),
        "evidence": location,
        "size": size,
    }
    if capacity_info:
        case["capacity"] = capacity_info
    case["turns"] = turns
    case["memories"] = memories
    return case


# --- files --------------------------------------------------------------------------

def dumps(obj: object) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def render_files() -> dict[str, str]:
    """Relative path under data/ -> file text, for every generated file."""
    tasks = base_tasks()
    files, splits = {}, {}
    for t in tasks:
        split = splits.setdefault(t["split"], {"variants": list(t["variants"]), "base_task_ids": [], "case_ids": []})
        split["base_task_ids"].append(t["base_task_id"])
        for variant in t["variants"]:
            case = build_case(t, variant)
            split["case_ids"].append(case["case_id"])
            files[f"{t['split']}/{case['case_id']}.json"] = dumps(case)
    files["index.json"] = dumps({
        "dataset": DATASET, "dataset_version": DATASET_VERSION, "status": STATUS, "frozen": FROZEN,
        "synthetic": True, "master_seed": MASTER_SEED,
        "token_estimate": {"method": TOKEN_METHOD, "tolerance_tokens": TOKEN_SLACK},
        "variants": {v: {"condition": c, "target_tokens": n, "unit": u, "filler": f}
                     | ({"memory_count_range": list(S6_MEMORIES)} if n is None else {})
                     for v, (c, n, u, f) in VARIANTS.items()},
        "multi_hop": {"unrelated_pairs_per_case": UNRELATED_PAIRS, "min_items_between_evidence": MIN_EVIDENCE_GAP,
                      "evidence_gap_fraction": EVIDENCE_GAP_FRACTION},
        "helium_spot_check": {"base_task_ids": list(HELIUM_SPOT_CHECK), "variants": list(HELIUM_VARIANTS)},
        "splits": splits,
    })
    return files


def dataset_hash(files: dict[str, str]) -> str:
    lines = "".join(f"{path}\t{hashlib.sha256(text.encode()).hexdigest()}\n" for path, text in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def hash_record(files: dict[str, str]) -> dict:
    return {
        "dataset": DATASET, "dataset_version": DATASET_VERSION, "status": STATUS, "frozen": FROZEN,
        "label": "draft hash, not frozen: record the final hash only after the development pilot is reviewed",
        "algorithm": "sha256 of sorted lines '<path under data/>\\t<sha256 of file bytes>\\n'",
        "file_count": len(files), "sha256": dataset_hash(files),
    }


def write() -> None:
    files = render_files()
    for old in DATA_DIR.glob("**/*.json"):
        old.unlink()
    for path, text in files.items():
        (DATA_DIR / path).parent.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / path).write_text(text, encoding="utf-8", newline="\n")
    HASH_FILE.write_text(dumps(hash_record(files)), encoding="utf-8", newline="\n")


def check() -> list[str]:
    """Regenerate in memory and compare with dataset_hash.json; also compare data/ if it exists."""
    files = render_files()
    problems = []
    if not HASH_FILE.exists() or HASH_FILE.read_text(encoding="utf-8") != dumps(hash_record(files)):
        problems.append(f"differs: {HASH_FILE.name} (regenerated sha256 {dataset_hash(files)})")
    if DATA_DIR.exists():
        on_disk = {p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.glob("**/*.json")}
        problems += [f"unexpected file {p}" for p in sorted(on_disk - files.keys())]
        for path, text in files.items():
            f = DATA_DIR / path
            if not f.exists() or f.read_text(encoding="utf-8") != text:
                problems.append(f"differs: {path}")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify dataset_hash.json (and data/ if present) instead of writing")
    if parser.parse_args().check:
        problems = check()
        print("\n".join(problems) or "ok")
        sys.exit(1 if problems else 0)
    write()
