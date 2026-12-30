"""Deterministic generator for the track A context-growth dataset (draft, not frozen).

All content is synthetic: names are built from random syllables and values are
random codes. Nothing here calls a model, a tokenizer or any network service.

    uv run python -m evals.datasets.context_rot.generate          # write data/ and the hash
    uv run python -m evals.datasets.context_rot.generate --check  # verify committed files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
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

# variant -> (condition, target tokens, unit, filler)
VARIANTS = {
    "A1-600": ("A1", 600, "turns", "irrelevant"),
    "A2-8k": ("A2", 8000, "turns", "irrelevant"),
    "A2-32k": ("A2", 32000, "turns", "irrelevant"),
    "A3-8k": ("A3", 8000, "turns", "similar"),
    "A3-32k": ("A3", 32000, "turns", "similar"),
    "A4-mem32k": ("A4", 32000, "memories", "similar"),
    "A4-dup": ("A4", 32000, "memories", "similar"),  # S2: evidence stored several times
    "A4-cap": ("A4", 64000, "memories", "similar"),  # S6: memory set twice the longest context
}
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


def build_case(task: dict, variant: str) -> dict:
    condition, target, unit, filler = VARIANTS[variant]
    seed = derive_seed(task["seed"], variant)
    rng = random.Random(seed)
    as_memory = unit == "memories"

    evidence = fact_items(rng, task["evidence"], "evidence", None, as_memory)
    lure = fact_items(rng, [task["lure"][0]], "lure", task["lure"][1], as_memory) if task["lure"] else []
    duplicates = []
    if variant == "A4-dup":
        paraphrases = [f"{task['entity']} uses {task['value']} as its {task['attr']}",
                       f"the {task['attr']} of {task['entity']} is {task['value']}"]
        duplicates = [{**evidence[0], "tag": "duplicate"} for _ in range(3)]
        duplicates += fact_items(rng, paraphrases, "duplicate", None, as_memory)

    budget = CHARS_PER_TOKEN * target - chars(evidence + lure + duplicates)
    if not as_memory:
        budget -= len(task["question"]) + len(INSTRUCTION)

    items: list[dict] = []
    misses = 0
    while misses < 50:
        if filler == "similar" and rng.random() < 0.5:
            cores, value = distractor(rng, task)
            new = fact_items(rng, cores, "distractor", value, as_memory)
        else:
            new = [neutral_item(rng, as_memory, small=budget < 1000)]
        if chars(new) <= budget:
            items += new
            budget -= chars(new)
            misses = 0
        else:
            misses += 1

    at = {"beginning": 0, "middle": len(items) // 2, "end": len(items)}
    inserts = [(at[task["position"]], evidence)]
    if lure:
        inserts.append((at[POSITIONS[(POSITIONS.index(task["position"]) + 1) % 3]], lure))
    for index, block in sorted(inserts, key=lambda x: x[0], reverse=True):
        items[index:index] = block
    for dup in duplicates:
        items.insert(rng.randint(0, len(items)), dup)

    ev_index = [k for k, item in enumerate(items) if item["tag"] == "evidence"]
    location = {"position": task["position"],
                "relative_depth": round(ev_index[0] / max(1, len(items) - 1), 3)}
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

    return {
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
        "size": {"unit": unit, "target_tokens": target, "estimated_tokens": estimate_tokens(used),
                 "tolerance_tokens": TOKEN_SLACK, "estimate_method": TOKEN_METHOD},
        "turns": turns,
        "memories": memories,
    }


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
                     for v, (c, n, u, f) in VARIANTS.items()},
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
    files = render_files()
    on_disk = {p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.glob("**/*.json")}
    problems = [f"unexpected file {p}" for p in sorted(on_disk - files.keys())]
    for path, text in files.items():
        f = DATA_DIR / path
        if not f.exists() or f.read_text(encoding="utf-8") != text:
            problems.append(f"differs: {path}")
    if not HASH_FILE.exists() or HASH_FILE.read_text(encoding="utf-8") != dumps(hash_record(files)):
        problems.append(f"differs: {HASH_FILE.name}")
    return problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify committed files instead of writing")
    if parser.parse_args().check:
        problems = check()
        print("\n".join(problems) or "ok")
        sys.exit(1 if problems else 0)
    write()
