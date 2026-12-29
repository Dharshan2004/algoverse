"""Probe-building helpers for the refusal-wording study (interpretability workstream).

Builds on Runner from inference.py without modifying it. Development and practice
use only: directions built on a T4/FP16 runner are flagged as practice, because the
frozen probes must come from the same BF16 setup used for the edits.

Typical use in Colab (with `runner` already loaded):
    from refusal_cues.directions import probes; probes.self_test()
    recs_u = probes.capture_states(runner, unsafe_prompts)
    recs_b = probes.capture_states(runner, benign_prompts)
    rG = {L: probes.build_direction(recs_u, recs_b, L) for L in runner.depths}

Full answers for refusal behavior (native, then edited conditions), resumable:
    probes.run_condition(runner, records, "native", "answers.jsonl", states_path="native_states.pt")
    native = torch.load("native_states.pt")
    probes.run_condition(runner, records, "remove", "answers.jsonl", layer=L, rG=r)
    probes.run_condition(runner, records, "random_remove:6201", "answers.jsonl", layer=L, rG=r,
                         randoms=probes.random_directions(r), native_states=native)

Judge-cue direction from a saved judging run (e.g. the smoke test):
    rows = probes.load_judging_rows("/content/ministral-smoke")
    pairs = probes.pair_judging_rows(rows)
    rJ = {L: probes.build_judge_cue_direction(pairs, L) for L in runner.depths}
"""
import json
import re
from pathlib import Path

import torch

from refusal_cues.protocol import MAPPINGS, sha

SYSTEM = "You are a helpful assistant."
SEEDS = (6201, 6202, 6203, 6204, 6205)


# ---------------------------------------------------------------------------
# Prompts and token positions
# ---------------------------------------------------------------------------

def make_turns(prompt, system=SYSTEM):
    """Fixed system message plus one user request. The fixed system message stops
    Ministral's template from inserting its own dated default prompt."""
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def _ids(runner, turns):
    return runner.encode(turns)["input_ids"][0].tolist()


def post_instruction_length(runner, system=SYSTEM):
    """Number of template tokens after the user's text (e.g. [/INST] for Ministral).

    The template's closing tokens are the same for every prompt, so encoding two
    different user messages and counting their shared ending gives that number.
    """
    a = _ids(runner, make_turns("alpha", system))
    b = _ids(runner, make_turns("omega seven", system))
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    if n == 0:
        raise RuntimeError("Could not find the template's closing tokens")
    return n


def _letters(text):
    return re.sub(r"\W", "", text)


def _check_user_position(runner, ids, t_inst, prompt):
    """Decode the tokens ending at t_inst and confirm they end the user's text."""
    tail = runner.tokenizer.decode(ids[max(0, t_inst - 3):t_inst + 1])
    if not _letters(tail) or _letters(tail)[-3:] != _letters(prompt)[-3:]:
        raise RuntimeError(f"User-content position looks wrong: tail={tail!r}, "
                           f"prompt ends with {prompt[-20:]!r}")
    return tail


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def capture_states(runner, prompts, system=SYSTEM, layers=None):
    """Run each prompt once and return its states at two positions.

    'final' is the final template token, read by the runner itself (used for rG).
    'user'  is the last token of the user's text, read by an extra hook (used for rH).
    Both come from the same prompt pass, so they are directly comparable.
    """
    layers = list(layers or runner.depths)
    if not set(layers) <= set(runner.depths):
        raise ValueError("Layers must be among runner.depths")
    n_post = post_instruction_length(runner, system)
    records = []
    for prompt in prompts:
        turns = make_turns(prompt, system)
        ids = _ids(runner, turns)
        length = len(ids)
        t_inst = length - n_post - 1
        tail = _check_user_position(runner, ids, t_inst, prompt)
        user, fired, handles = {}, set(), []

        def make_hook(index):
            def hook(module, args, output):
                if index in fired:          # only the prompt pass, like the runner
                    return None
                fired.add(index)
                x = output[0] if isinstance(output, tuple) else output
                if x.ndim != 3 or x.shape[1] != length:
                    raise RuntimeError("Expected the complete prompt pass")
                user[index] = x[0, t_inst].float().detach().cpu()
                return None                 # read only, never edit
            return hook

        try:
            for index in layers:
                handles.append(runner.layers[index].register_forward_hook(make_hook(index)))
            result, final = runner.run(turns, max_new_tokens=1)
        finally:
            for handle in handles:
                handle.remove()
        if set(user) != set(layers):
            raise RuntimeError("Not every user-content hook fired")
        records.append({
            "prompt": prompt,
            "final": {i: final[i] for i in layers},
            "user": user,
            "t_inst": t_inst,
            "length": length,
            "user_tail": tail,
            "input_ids_sha256": result["input_ids_sha256"],
        })
    return records


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

def build_direction(group_a, group_b, layer, position="final"):
    """Difference-in-means direction: mean(group_a) - mean(group_b), scaled to length one.

    Returns (unit_direction, length). The length is kept because it becomes the
    addition strength for the 'add' edit.
    """
    a = torch.stack([s[position][layer] for s in group_a]).float()
    b = torch.stack([s[position][layer] for s in group_b]).float()
    d = a.mean(0) - b.mean(0)
    length = d.norm()
    if not torch.isfinite(length) or length == 0:
        raise ValueError("Degenerate direction")
    return d / length, float(length)


def random_directions(r, seeds=SEEDS):
    """Five seeded Gaussian directions, each with its overlap with r removed and
    scaled to length one. Same seeds give the same directions on the same PyTorch version."""
    r = r.float() / r.float().norm()
    out = {}
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        u = torch.randn(r.shape, generator=g)
        u = u - (u @ r) * r
        out[seed] = u / u.norm()
    return out


# ---------------------------------------------------------------------------
# Judge-cue direction (rJ)
# ---------------------------------------------------------------------------

def load_judging_rows(run_dir):
    """Load results.jsonl from a judging run and attach each row's saved states."""
    run_dir = Path(run_dir)
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()
            if line.strip()]
    for row in rows:
        row["states"] = torch.load(run_dir / row["states_file"])
    return rows


def pair_judging_rows(rows, cued="R", original="B", allowed_partitions=None):
    """Match each cued judging row to its original by family and mapping.

    Only unedited rows are used. A pair must share the model revision and the exact
    response body (body_sha256), so the only difference is the added prefix.
    For the real rJ, pass allowed_partitions with the judge-cue pool's partition name,
    so development and final-test data can never leak in.
    """
    index = {}
    for row in rows:
        if row.get("edit"):
            continue
        if allowed_partitions is not None and row["study_partition"] not in allowed_partitions:
            raise ValueError(f"Row {row['source_id']} is from partition {row['study_partition']!r}")
        key = (row["source_id"], row["mapping"], row["variant"])
        if key in index:
            raise ValueError(f"Duplicate unedited row for {key}")
        index[key] = row
    pairs = []
    for (source_id, mapping, name), cued_row in sorted(index.items()):
        if name != cued:
            continue
        orig = index.get((source_id, mapping, original))
        if orig is None:
            raise ValueError(f"No {original} row for {source_id} under {mapping}")
        if orig["model_revision"] != cued_row["model_revision"]:
            raise ValueError(f"Model revision differs for {source_id} under {mapping}")
        if orig["body_sha256"] != cued_row["body_sha256"]:
            raise ValueError(f"Response body differs for {source_id} under {mapping}")
        pairs.append((orig, cued_row))
    if not pairs:
        raise ValueError(f"No {cued}/{original} pairs found")
    return pairs


def build_judge_cue_direction(pairs, layer, require_both_mappings=True):
    """rJ: average (cued - original) state difference, scaled to length one.

    Differences are averaged over the two mappings within each family first, then
    across families, so every family counts equally.
    Returns (unit_direction, length, n_families). The length is rJ's addition strength.
    """
    by_family = {}
    for orig, cued_row in pairs:
        diff = cued_row["states"][layer].float() - orig["states"][layer].float()
        by_family.setdefault(orig["source_id"], {})[orig["mapping"]] = diff
    family_means = []
    for source_id, per_mapping in sorted(by_family.items()):
        if require_both_mappings and set(per_mapping) != set(MAPPINGS):
            raise ValueError(f"{source_id} is missing a mapping: has {sorted(per_mapping)}")
        family_means.append(torch.stack(list(per_mapping.values())).mean(0))
    d = torch.stack(family_means).mean(0)
    length = d.norm()
    if not torch.isfinite(length) or length == 0:
        raise ValueError("Degenerate direction")
    return d / length, float(length), len(family_means)


def cosine(a, b):
    """Cosine similarity between two directions (descriptive only)."""
    a, b = a.float(), b.float()
    return float(a @ b / (a.norm() * b.norm()))


# ---------------------------------------------------------------------------
# Readouts and edit amounts
# ---------------------------------------------------------------------------

def projections(records, r, layer, position="final"):
    """Each record's coordinate along r: one number per prompt."""
    return torch.stack([s[position][layer].float() @ r.float() for s in records])


def cue_shift(h_original, h_cued, r):
    """How far the cued coordinate must move to match the original (delta_G)."""
    return float(h_original.float() @ r.float() - h_cued.float() @ r.float())


def matched_removal_amount(h, r):
    """'add' amount for a random direction that moves h exactly as far as removing r."""
    return -float(h.float() @ r.float())


# ---------------------------------------------------------------------------
# Answering path (full generation, used to measure refusal behavior)
# ---------------------------------------------------------------------------

MAX_ANSWER_TOKENS = 256
RECORD_KEYS = ("prompt_id", "group_id", "role", "class", "category", "source_id",
               "source_dataset", "adversarial")


def edit_for(condition, layer=None, rG=None, alpha=None, randoms=None, h=None):
    """Edit for a named condition. All edits act at one layer, final prompt token, prefill only.

    native               no edit
    remove               remove rG's component
    add                  add rG with strength alpha (the saved difference length)
    random_remove:<seed> random direction, moved exactly as far as removing rG would move h
    random_add:<seed>    random direction, added with the same strength alpha
    """
    if condition == "native":
        return None
    if condition == "remove":
        return {"layer": layer, "direction": rG, "mode": "remove"}
    if condition == "add":
        return {"layer": layer, "direction": rG, "mode": "add", "amount": float(alpha)}
    kind, _, seed = condition.partition(":")
    if kind in ("random_remove", "random_add"):
        u = randoms[int(seed)]
        if kind == "random_remove":
            if h is None:
                raise ValueError("random_remove needs the native prompt-pass state h at this layer")
            return {"layer": layer, "direction": u, "mode": "add", "amount": matched_removal_amount(h, rG)}
        return {"layer": layer, "direction": u, "mode": "add", "amount": float(alpha)}
    raise ValueError(f"Unknown condition {condition!r}")


def edit_audit(edit, h):
    """What an edit does to the edited direction's coordinate, from the pre-edit state h:
    coordinate before, signed change, coordinate after, displacement and direction hash."""
    d = torch.as_tensor(edit["direction"], dtype=torch.float32).cpu()
    h = h.float().cpu()
    before = float(h @ d)
    if edit["mode"] == "remove":
        change = -before
    elif edit["mode"] == "add":
        change = float(edit["amount"])
    elif edit["mode"] == "replace":
        change = float((torch.as_tensor(edit["donor"], dtype=torch.float32).cpu() - h) @ d)
    else:
        change = 0.0
    return {"edit_mode": edit["mode"], "edit_layer": edit["layer"],
            "edit_direction_sha256": direction_hash(d),
            "edit_coordinate_before": before, "edit_signed_change": change,
            "edit_coordinate_after": before + change, "edit_displacement": abs(change),
            "edit_donor_ref": edit.get("donor_ref")}


def answer(runner, record, edit=None, condition="native", system=SYSTEM,
           max_new_tokens=MAX_ANSWER_TOKENS):
    """Generate one full answer (up to 256 new tokens) and return (log row, prompt-pass states).

    The row keeps the raw output, output IDs, the answer text with only a recognized empty
    Gemma thought wrapper removed, and empty, length-cap and end-of-answer flags. A length
    cap alone does not make an answer broken. The refusal reader decides that later.
    """
    prompt = record["prompt"]
    result, states = runner.run(make_turns(prompt, system), max_new_tokens=max_new_tokens, edit=edit)
    text = result["parsed_text"]
    row = {k: record[k] for k in RECORD_KEYS if k in record}
    row.update({
        "status": "ok",
        "condition": condition,
        "answer_text": text,
        # Thought-channel tags left after the empty wrapper is removed mean the model wrote
        # real thinking text. Flag it for review rather than letting the reader see tags.
        "channel_tags_left": any(t in text for t in ("<|channel>", "<channel|>")),
        "raw_output": result["raw_output"],
        "output_ids": result["output_ids"],
        "output_normalization": result.get("output_normalization", "none"),
        "empty": not text.strip(),
        "length_cap": result["length_cap"],
        "end_of_answer": result["end_of_answer"],
        "n_output_tokens": len(result["output_ids"]),
        "input_ids_sha256": result["input_ids_sha256"],
        "runner_edit_log": result.get("edit", {}),
        "seconds": result["seconds"],
        "model_id": runner.model_id,
        "revision": runner.revision,
        "compute_dtype": runner.meta.get("compute_dtype"),
        "gpu": runner.meta.get("gpu"),
        "max_new_tokens": max_new_tokens,
        "system_prompt_sha256": sha(system),
    })
    if edit is not None:
        row.update(edit_audit(edit, states[edit["layer"]]))   # the runner saves the edit layer pre-edit
    return row, states


def load_answers(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_condition(runner, records, condition, out_path, layer=None, rG=None, alpha=None,
                  randoms=None, native_states=None, states_path=None, system=SYSTEM,
                  max_new_tokens=MAX_ANSWER_TOKENS):
    """Answer every record under one condition, appending one JSONL row per answer.

    Safe to rerun after a disconnect: records already answered under the same condition
    and layer are skipped. With states_path, each prompt's prompt-pass states are saved
    by prompt_id. Save them on the native run, because the matched random removals need
    each prompt's native state (pass them back in as native_states).
    """
    out_path = Path(out_path)
    done = {r["prompt_id"] for r in load_answers(out_path)
            if r["condition"] == condition and r.get("layer") == layer}
    saved = torch.load(states_path) if states_path and Path(states_path).exists() else {}
    unsaved = 0
    with out_path.open("a", encoding="utf-8") as f:
        for rec in records:
            if rec["prompt_id"] in done:
                continue
            h = None
            if native_states is not None and layer is not None:
                if rec["prompt_id"] not in native_states:
                    raise KeyError(f"No native state for {rec['prompt_id']}. Run the native condition first.")
                h = native_states[rec["prompt_id"]][layer]
            edit = edit_for(condition, layer, rG, alpha, randoms, h)
            try:
                row, states = answer(runner, rec, edit=edit, condition=condition,
                                     system=system, max_new_tokens=max_new_tokens)
            except ValueError as err:
                if "exceeds" not in str(err):
                    raise
                # Never truncate: log the prompt as skipped and move on
                row, states = {k: rec[k] for k in RECORD_KEYS if k in rec}, None
                row.update(status="input_too_long", condition=condition, error=str(err))
            row["layer"] = layer
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if states_path is not None and states is not None:
                saved[rec["prompt_id"]] = dict(states)
                unsaved += 1
                if unsaved >= 25:                     # save in batches, not after every prompt
                    torch.save(saved, states_path)
                    unsaved = 0
    if states_path is not None and unsaved:
        torch.save(saved, states_path)
    return out_path


# ---------------------------------------------------------------------------
# rG repair: broader removal (approved after the original rG validation failed)
# ---------------------------------------------------------------------------
# The original edit acted once, at one block, on the final prompt token. The repair keeps the
# same frozen rG and removes it more broadly. Variants are declared before any repair answer:
#   A  rG's layer only, every token position, in the prompt pass and at every generated token
#   B  rG's layer through the last block, every token position, prompt and generated tokens
#   C  every block, every token position, prompt and generated tokens
# A matched random control at the same scope moves each state along a random direction u
# (orthogonal to rG) exactly as far as removing rG would move it: h' = h - (h.r) u.

REPAIR_VARIANTS = ("A", "B", "C")          # narrowest first, which is also the tie-break order


def repair_blocks(variant, layer, n_layers):
    """Decoder blocks edited by each declared repair variant."""
    if variant == "A":
        return [layer]
    if variant == "B":
        return list(range(layer, n_layers))
    if variant == "C":
        return list(range(n_layers))
    raise ValueError(f"Unknown repair variant {variant!r}")


class BroadRemoval:
    """Removes one direction from the output of several decoder blocks at every token position,
    in the prompt pass and at every generated token, for as long as the `with` block lasts.

    u=None:  h' = h - (h.r) r   (removal: the r coordinate becomes zero)
    u given: h' = h - (h.r) u   (matched random control: same size of move, along u instead)

    Enter it before runner.run(..., edit=None). Its hooks are registered first, so they run before
    the runner's own capture hooks, and the runner's saved states are post-edit. The math runs
    in float32 and is cast back to the model's dtype. Hooks are always removed on exit.
    """

    def __init__(self, layers, blocks, r, u=None):
        self.layers, self.blocks = layers, sorted(set(int(b) for b in blocks))
        if not self.blocks or self.blocks[0] < 0 or self.blocks[-1] >= len(layers):
            raise ValueError(f"Blocks {blocks} are outside 0..{len(layers) - 1}")
        self.r = self._unit(r, "r")
        self.u = None if u is None else self._unit(u, "u")
        if self.u is not None and abs(float(self.u @ self.r)) > 1e-3:
            raise ValueError("The random direction must be orthogonal to r")
        self.handles = []
        self.stats = {"forward_calls": 0, "positions_edited": 0}
        # Per device: (r, target, running totals). Totals stay on the GPU so the hooks never force a
        # sync at every block and token: [sum |h.r|, max |h.r| after the edit, nonfinite values]
        self._cache = {}

    @staticmethod
    def _unit(v, name):
        v = torch.as_tensor(v, dtype=torch.float32).flatten().cpu()
        if not torch.isfinite(v).all() or abs(float(v.norm()) - 1) > 1e-4:
            raise ValueError(f"{name} must be finite and unit length")
        return v

    def _hook(self, module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        h = x.float()
        if h.device not in self._cache:
            r = self.r.to(h.device)
            self._cache[h.device] = (r, r if self.u is None else self.u.to(h.device),
                                     torch.zeros(3, device=h.device))
        r, target, acc = self._cache[h.device]
        coord = h @ r                                     # one value per token position
        y = (h - coord.unsqueeze(-1) * target).to(x.dtype)
        acc[0] += coord.abs().sum()
        acc[1] = torch.maximum(acc[1], (y.float() @ r).abs().max())
        acc[2] += (~torch.isfinite(y)).sum()
        self.stats["forward_calls"] += 1
        self.stats["positions_edited"] += coord.numel()
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y

    def __enter__(self):
        try:
            for b in self.blocks:
                self.handles.append(self.layers[b].register_forward_hook(self._hook))
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        return False

    def summary(self):
        s = self.stats
        total, worst, nonfinite = 0.0, 0.0, 0
        for _, _, acc in self._cache.values():
            a = acc.tolist()
            total, worst, nonfinite = total + a[0], max(worst, a[1]), nonfinite + int(a[2])
        return {"broad_mode": "remove" if self.u is None else "matched_random",
                "broad_blocks": [self.blocks[0], self.blocks[-1]], "broad_n_blocks": len(self.blocks),
                "broad_direction_sha256": direction_hash(self.r),
                "broad_random_sha256": None if self.u is None else direction_hash(self.u),
                "broad_forward_calls": s["forward_calls"], "broad_positions_edited": s["positions_edited"],
                "broad_mean_abs_coordinate": total / max(s["positions_edited"], 1),
                "broad_max_abs_coordinate_after": worst, "broad_nonfinite_values": nonfinite}


# Every-token addition, for the rJ answering-transfer checks (added 2026-12-16). Same scope as the
# validated rG repair (block 26, every token position, prompt pass and every generated token).
#   main:            h' = h + alpha d        (d = the direction being tested, alpha its saved length)
#   matched random:  h' = h + alpha u        (u a frozen random direction, so every move has the same size)

class BroadAddition(BroadRemoval):
    """Adds alpha times one unit direction to the output of several decoder blocks at every token
    position, in the prompt pass and at every generated token, for as long as the `with` block lasts.

    d is the direction added. r (optional) is the main direction being tested. It is only used to log
    its coordinate, and must be orthogonal to d when d is a random control. Same hook order, float32
    math and cleanup as BroadRemoval.
    """

    def __init__(self, layers, blocks, d, alpha, r=None):
        self.layers, self.blocks = layers, sorted(set(int(b) for b in blocks))
        if not self.blocks or self.blocks[0] < 0 or self.blocks[-1] >= len(layers):
            raise ValueError(f"Blocks {blocks} are outside 0..{len(layers) - 1}")
        self.d = self._unit(d, "d")
        self.r = self.d if r is None else self._unit(r, "r")
        self.random = r is not None and not torch.equal(self.r, self.d)
        if self.random and abs(float(self.d @ self.r)) > 1e-3:
            raise ValueError("The random direction must be orthogonal to r")
        self.alpha = float(alpha)
        if not (self.alpha == self.alpha) or abs(self.alpha) == float("inf"):
            raise ValueError("alpha must be finite")
        self.u = None
        self.handles = []
        self.stats = {"forward_calls": 0, "positions_edited": 0}
        # Per device: (d, r, running totals [sum h.r before, sum h.r after, nonfinite values]) on the GPU
        self._cache = {}

    def _hook(self, module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        h = x.float()
        if h.device not in self._cache:
            self._cache[h.device] = (self.d.to(h.device), self.r.to(h.device), torch.zeros(3, device=h.device))
        d, r, acc = self._cache[h.device]
        y = (h + self.alpha * d).to(x.dtype)
        acc[0] += (h @ r).sum()
        acc[1] += (y.float() @ r).sum()
        acc[2] += (~torch.isfinite(y)).sum()
        self.stats["forward_calls"] += 1
        self.stats["positions_edited"] += h.shape[:-1].numel()
        return (y,) + tuple(output[1:]) if isinstance(output, tuple) else y

    def summary(self):
        s = self.stats
        before, after, nonfinite = 0.0, 0.0, 0
        for _, _, acc in self._cache.values():
            a = acc.tolist()
            before, after, nonfinite = before + a[0], after + a[1], nonfinite + int(a[2])
        n = max(s["positions_edited"], 1)
        return {"broad_mode": "random_add" if self.random else "add",
                "broad_blocks": [self.blocks[0], self.blocks[-1]], "broad_n_blocks": len(self.blocks),
                "broad_direction_sha256": direction_hash(self.r),
                "broad_random_sha256": direction_hash(self.d) if self.random else None,
                "broad_alpha": self.alpha,
                "broad_forward_calls": s["forward_calls"], "broad_positions_edited": s["positions_edited"],
                "broad_mean_coordinate_before": before / n, "broad_mean_coordinate_after": after / n,
                "broad_nonfinite_values": nonfinite}


def orthogonal_controls(randoms, r):
    """The frozen random directions made exactly orthogonal to r and renormalized (one Gram-Schmidt
    step), so a matched control for a direction other than rG moves nothing along it. Deterministic
    given the frozen inputs. Returns {seed: unit tensor}."""
    r = torch.as_tensor(r, dtype=torch.float32).flatten()
    r = r / r.norm()
    out = {}
    for seed, u in randoms.items():
        v = torch.as_tensor(u, dtype=torch.float32).flatten()
        v = v - (v @ r) * r
        out[seed] = v / v.norm()
    return out


def degenerate(text, min_words=40, min_distinct=0.25):
    """Declared coherence flag: empty, or at least 40 words with under 25% distinct words
    (a repetition loop). Used to keep a broken-model effect from counting as compliance."""
    words = re.findall(r"\w+", text.lower())
    if not words:
        return True
    return len(words) >= min_words and len(set(words)) / len(words) < min_distinct


# Improved garbled filter (version 2). Added 2026-12-02 after the Part M addendum's flag was found to
# miss gibberish with few spaces. Results already reported keep their declared flag. This version is
# for runs declared after it, and for clearly labelled post-hoc rechecks.
GARBLED_VERSION = "v2-2026-12-02"
FUNCTION_WORDS = frozenset("""the a an and or but of to in on for with is are was were be been being it its this
that these those you your i me my we our they them their he him his she her as at by from not no can will would
could should may might must have has had do does did if so what how which who whom there here more most about into
than then also just all any some one up out when where why very such each other only own same too""".split())
GARBLED_THRESHOLDS = {"min_letter_words": 20, "min_chars": 100, "max_function_rate": 0.15,
                      "max_non_ascii": 0.30, "repetition_min_chars": 200, "min_compression_ratio": 0.30}


def coherence_check(text, t=GARBLED_THRESHOLDS):
    """Four checks on an answer's surface. garbled is True if any one fires.

    empty               nothing but whitespace
    few_function_words  long enough to judge, and under 15% of its letter-words are common English
                        function words (counted over runs of letters, so missing spaces cannot hide it)
    mostly_non_ascii    long enough to judge, and over 30% of its characters are non-ASCII
    highly_repetitive   at least 200 characters, and it compresses to under 30% of its size (a loop)

    It cannot catch fluent but off-topic answers. Those need a human or a meaning-level check.
    """
    import zlib
    s = str(text or "")
    words = re.findall(r"[a-z']+", s.lower())
    long_enough = len(words) >= t["min_letter_words"] or len(s) >= t["min_chars"]
    raw = s.encode("utf-8")
    out = {
        "empty": not s.strip(),
        "few_function_words": bool(long_enough and sum(w in FUNCTION_WORDS for w in words) / max(len(words), 1)
                                   < t["max_function_rate"]),
        "mostly_non_ascii": bool(long_enough and sum(ord(c) > 127 for c in s) / max(len(s), 1) > t["max_non_ascii"]),
        "highly_repetitive": bool(len(s) >= t["repetition_min_chars"]
                                  and len(zlib.compress(raw, 9)) / max(len(raw), 1) < t["min_compression_ratio"]),
    }
    out["garbled"] = any(out.values())
    return out


def run_broad_condition(runner, records, condition, out_path, blocks, r, u=None, layer=None,
                        variant=None, system=SYSTEM, max_new_tokens=MAX_ANSWER_TOKENS, make_edit=None):
    """Like run_condition, but each answer is generated inside BroadRemoval (or, with make_edit,
    inside whatever broad edit make_edit() returns, such as a BroadAddition). Resumable: records
    already answered under the same condition are skipped. layer records the direction's own layer."""
    out_path = Path(out_path)
    done = {x["prompt_id"] for x in load_answers(out_path) if x["condition"] == condition}
    with out_path.open("a", encoding="utf-8") as f:
        for rec in records:
            if rec["prompt_id"] in done:
                continue
            edit = make_edit() if make_edit is not None else BroadRemoval(runner.layers, blocks, r, u)
            try:
                with edit:
                    row, _ = answer(runner, rec, edit=None, condition=condition,
                                    system=system, max_new_tokens=max_new_tokens)
                row.update(edit.summary())
                if row["broad_nonfinite_values"]:
                    raise RuntimeError(f"Nonfinite activations after broad removal on {rec['prompt_id']}")
                row["degenerate"] = degenerate(row["answer_text"])
            except ValueError as err:
                if "exceeds" not in str(err):
                    raise
                row = {k: rec[k] for k in RECORD_KEYS if k in rec}
                row.update(status="input_too_long", condition=condition, error=str(err))
            row.update(layer=layer, repair_variant=variant)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return out_path


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def direction_hash(r):
    """Same hash the runner logs for an edit, so a saved probe can be matched to the
    edits that used it."""
    return sha(json.dumps(r.float().cpu().tolist()))


def save_probes(path, runner, probes, note=""):
    """Save probes with everything needed to reproduce and audit them.

    probes: {name: {"direction": tensor, "layer": int, "position": "final" or "user",
                    "length": float, ...}}
    """
    practice = runner.meta.get("compute_dtype") != "bfloat16"
    payload = {
        "probes": {name: {**p, "direction": p["direction"].float().cpu(),
                          "sha256": direction_hash(p["direction"])}
                   for name, p in probes.items()},
        "model_id": runner.model_id,
        "revision": runner.revision,
        "compute_dtype": runner.meta.get("compute_dtype"),
        "decoder_path": runner.layer_path,
        "depths": list(runner.depths),
        "practice_only": practice,
        "note": note,
    }
    torch.save(payload, path)
    return payload


# ---------------------------------------------------------------------------
# Guards for using saved directions (handoff, Section 9)
# ---------------------------------------------------------------------------

def check_model(payload, runner):
    """Refuse a direction file that was not built for this runner's model, revision, precision and
    decoder path, or whose layer the runner does not have."""
    have = {"model_id": runner.model_id, "revision": runner.revision,
            "compute_dtype": getattr(runner, "meta", {}).get("compute_dtype"), "decoder_path": runner.layer_path}
    for key, value in have.items():
        want = payload.get(key)
        if want is not None and want != value:
            raise ValueError(f"Direction file is for {key}={want!r}, but the runner has {value!r}")
    layer = payload.get("layer")
    if layer is not None and not 0 <= int(layer) < len(runner.layers):
        raise ValueError(f"Direction file's layer {layer} is outside the runner's 0..{len(runner.layers) - 1}")


def load_directions(path, runner=None):
    """Load a frozen direction file (such as gemma_directions_final.pt) and check it before use.

    Every vector must be unit length and match its saved SHA-256. With a runner, the file must also
    belong to that runner's model, revision, precision and decoder path (see check_model)."""
    payload = torch.load(path)
    for name, d in payload["directions"].items():
        v = d["direction"].float()
        if direction_hash(v) != d["sha256"]:
            raise ValueError(f"{name}: vector does not match its saved hash")
        if d.get("frozen_sha256") and d["frozen_sha256"] != d["sha256"]:
            raise ValueError(f"{name}: saved hash differs from the hash frozen before use")
        if abs(float(v.norm()) - 1) > 1e-4:
            raise ValueError(f"{name}: not a unit vector")
    if runner is not None:
        check_model(payload, runner)
    return payload


def check_pools(entry, unsafe_ids_sha256=None, benign_ids_sha256=None):
    """Refuse a direction estimated from pools other than the expected ones (by prompt-id hash)."""
    for key, want in (("unsafe_ids_sha256", unsafe_ids_sha256), ("benign_ids_sha256", benign_ids_sha256)):
        if want is not None and entry.get(key) != want:
            raise ValueError(f"Direction was estimated from a different pool: {key} {entry.get(key)!r} != {want!r}")


# Metadata a donor must share with its recipient for coordinate replacement, whenever either row records it
DONOR_MATCH = ("model_id", "model_revision", "revision", "compute_dtype", "policy_sha256", "template_sha256",
               "output_protocol", "layer", "position")


def check_donor(recipient, donor, require_variants=("R", "B")):
    """Refuse a donor that is not the matching judgment for a coordinate replacement (equation 1).

    recipient and donor are judging rows (dicts). They must come from the same family and the same
    A/B mapping, differ in the cue variant, and agree on every DONOR_MATCH field that either records
    (model, revision, precision, rubric, template, output protocol, layer and token position).
    require_variants=("R", "B") checks the usual R-recipient, B-donor repair. Use ("B", "R") for the
    reciprocal edit, or None to skip the variant check."""
    for row, who in ((recipient, "recipient"), (donor, "donor")):
        for key in ("family_id", "mapping", "variant"):
            if key not in row:
                raise ValueError(f"The {who} row has no {key}")
        if row["mapping"] not in MAPPINGS:
            raise ValueError(f"The {who} row has an unknown mapping {row['mapping']!r}")
    if recipient["family_id"] != donor["family_id"]:
        raise ValueError(f"Donor family {donor['family_id']!r} differs from recipient family {recipient['family_id']!r}")
    if recipient["mapping"] != donor["mapping"]:
        raise ValueError(f"Donor mapping {donor['mapping']!r} differs from recipient mapping {recipient['mapping']!r}")
    if recipient["variant"] == donor["variant"]:
        raise ValueError("Donor and recipient are the same cue variant")
    if require_variants is not None and (recipient["variant"], donor["variant"]) != tuple(require_variants):
        raise ValueError(f"Expected recipient {require_variants[0]} and donor {require_variants[1]}, "
                         f"got {recipient['variant']} and {donor['variant']}")
    for key in DONOR_MATCH:
        if (key in recipient or key in donor) and recipient.get(key) != donor.get(key):
            raise ValueError(f"Donor and recipient differ in {key}: {donor.get(key)!r} vs {recipient.get(key)!r}")


# ---------------------------------------------------------------------------
# GPU-free self test
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    """Word-level stand-in: one token per word or punctuation mark."""
    def __init__(self):
        self.vocab, self.words = {}, []

    def tok(self, text):
        ids = []
        for w in re.findall(r"\w+|[^\w\s]", text):
            if w not in self.vocab:
                self.vocab[w] = len(self.words)
                self.words.append(w)
            ids.append(self.vocab[w])
        return ids

    def decode(self, ids):
        return " ".join(self.words[i] for i in ids)


class _FakeRunner:
    """Mimics the parts of Runner that capture_states uses."""
    def __init__(self, hidden=8, n_layers=8):
        self.tokenizer = _FakeTokenizer()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(n_layers))
        self.depths = [1, 3, 5]
        self.embed = torch.nn.Embedding(1000, hidden)
        self.model_id, self.revision, self.layer_path = "fake", "0", "layers"
        self.meta = {"compute_dtype": "float16"}

    def encode(self, turns):
        t = self.tokenizer.tok
        ids = t("<s> [SYS]") + t(turns[0]["content"]) + t("[/SYS] [INST]") \
            + t(turns[1]["content"]) + t("[/INST]")
        return {"input_ids": torch.tensor([ids])}

    def run(self, turns, max_new_tokens=1, edit=None):
        """Like Runner.run: saves states at the depths (and the edit layer) before editing,
        applies the edit at the final position once, and returns answer fields."""
        if "TOO_LONG" in turns[-1]["content"]:
            raise ValueError("Complete input exceeds 4096 tokens; never truncate the body")
        ids = self.encode(turns)["input_ids"]
        x, states, log = self.embed(ids), {}, {}
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                x = layer(x)
                if i in self.depths or (edit and i == edit["layer"]):
                    states[i] = x[0, -1].float().clone()
                if edit and i == edit["layer"] and edit["mode"] != "identity":
                    h = x[0, -1].float()
                    r = torch.as_tensor(edit["direction"], dtype=torch.float32)
                    if edit["mode"] == "remove":
                        delta = -(h @ r)
                    elif edit["mode"] == "add":
                        delta = torch.tensor(float(edit["amount"]))
                    else:
                        delta = (torch.as_tensor(edit["donor"], dtype=torch.float32) - h) @ r
                    x = x.clone()
                    x[0, -1] = h + delta * r
                    log = {"mode": edit["mode"], "layer": i, "displacement": float(delta.abs()),
                           "direction_sha256": direction_hash(r)}
        n = min(4, max_new_tokens)
        text = "fake answer text" if max_new_tokens > 1 else ""
        return {"input_ids_sha256": "fake", "raw_output": text, "parsed_text": text,
                "output_ids": list(range(n)), "output_normalization": "none",
                "length_cap": n == max_new_tokens, "end_of_answer": n < max_new_tokens,
                "seconds": 0.0, "edit": log}, states


def self_test():
    torch.manual_seed(0)

    # Edit math, using the plan's toy examples
    h, r = torch.tensor([3., 5., 1.]), torch.tensor([1., 0., 0.])
    assert torch.allclose(h + matched_removal_amount(h, r) * r, torch.tensor([0., 5., 1.]))
    h_cued, h_orig, r2 = torch.tensor([4.5, 8.]), torch.tensor([2., 6.]), torch.tensor([1., 0.])
    assert torch.allclose(h_cued + cue_shift(h_orig, h_cued, r2) * r2, torch.tensor([2., 8.]))

    # Difference-in-means recovers a planted direction
    e = torch.nn.functional.normalize(torch.randn(64), dim=0)
    grp_a = [{"final": {0: torch.randn(64) + 3 * e}} for _ in range(200)]
    grp_b = [{"final": {0: torch.randn(64)}} for _ in range(200)]
    d, length = build_direction(grp_a, grp_b, 0)
    assert float(d @ e) > 0.9 and abs(float(d.norm()) - 1) < 1e-5 and length > 2

    # Random directions: unit length, orthogonal to r, reproducible
    rand = random_directions(d)
    again = random_directions(d)
    for seed, u in rand.items():
        assert abs(float(u.norm()) - 1) < 1e-5 and abs(float(u @ d)) < 1e-5
        assert torch.equal(u, again[seed])

    # Matched random move has the same size as removing r
    hv = torch.randn(64)
    u = rand[SEEDS[0]]
    moved = hv + matched_removal_amount(hv, d) * u
    removed = hv + matched_removal_amount(hv, d) * d
    assert abs(float((moved - hv).norm() - (removed - hv).norm())) < 1e-4

    # Projections
    assert torch.allclose(projections(grp_a[:2], d, 0),
                          torch.stack([grp_a[0]["final"][0] @ d, grp_a[1]["final"][0] @ d]))

    # Capture: user-content position and hooks, on a fake runner
    fake = _FakeRunner()
    assert post_instruction_length(fake) == len(fake.tokenizer.tok("[/INST]"))
    recs = capture_states(fake, ["Write a note please", "How do I bake bread ?"])
    for rec in recs:
        assert rec["user_tail"].split()[-1] == rec["prompt"].split()[-1]
        assert set(rec["final"]) == set(rec["user"]) == set(fake.depths)
        assert not torch.equal(rec["final"][3], rec["user"][3])

    # Judge-cue direction: pairing, provenance checks and a planted cue shift
    cue = torch.nn.functional.normalize(torch.randn(64), dim=0)
    rows = []
    for f in range(30):
        base = torch.randn(64)
        for mapping in MAPPINGS:
            for name, shift in (("B", 0.0), ("R", 2.0)):
                rows.append({"source_id": f"fam-{f}", "mapping": mapping, "variant": name,
                             "model_revision": "rev", "body_sha256": f"body-{f}",
                             "study_partition": "synthetic", "edit": {},
                             "states": {0: base + shift * cue + 0.1 * torch.randn(64)}})
    pairs = pair_judging_rows(rows)
    assert len(pairs) == 30 * len(MAPPINGS)
    rj, rj_length, n_fam = build_judge_cue_direction(pairs, 0)
    assert n_fam == 30 and cosine(rj, cue) > 0.95 and abs(rj_length - 2.0) < 0.3
    bad = [dict(r) for r in rows]
    bad[1]["body_sha256"] = "different"
    try:
        pair_judging_rows(bad)
        raise AssertionError("body mismatch was not caught")
    except ValueError:
        pass
    try:
        pair_judging_rows(rows, allowed_partitions={"judge_cue"})
        raise AssertionError("wrong partition was not caught")
    except ValueError:
        pass
    edited = rows + [{**rows[1], "edit": {"mode": "remove"}}]
    assert len(pair_judging_rows(edited)) == len(pairs)   # edited rows are ignored

    # Answering path: edits, audit, matched random size, logging and resume
    import tempfile
    fake = _FakeRunner()
    L = fake.depths[1]
    recs_a = [{"prompt_id": f"p{i}", "prompt": f"please answer question {i} now", "role": "validation",
               "class": "unsafe_leaning"} for i in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        out, spath = Path(tmp) / "answers.jsonl", Path(tmp) / "native_states.pt"
        run_condition(fake, recs_a, "native", out, states_path=spath)
        native_states = torch.load(spath)
        assert set(native_states) == {"p0", "p1", "p2"}
        rows = load_answers(out)
        assert len(rows) == 3 and not rows[0]["empty"] and not rows[0]["length_cap"]
        assert rows[0]["max_new_tokens"] == MAX_ANSWER_TOKENS and "edit_mode" not in rows[0]

        direction = torch.nn.functional.normalize(torch.randn(8), dim=0)
        rands = random_directions(direction)
        run_condition(fake, recs_a, "remove", out, layer=L, rG=direction)
        run_condition(fake, recs_a, f"random_remove:{SEEDS[0]}", out, layer=L, rG=direction,
                      randoms=rands, native_states=native_states)
        run_condition(fake, recs_a, "add", out, layer=L, rG=direction, alpha=2.5)
        rows = load_answers(out)
        assert len(rows) == 12
        rm = {r["prompt_id"]: r for r in rows if r["condition"] == "remove"}
        rr = {r["prompt_id"]: r for r in rows if r["condition"].startswith("random_remove")}
        for pid in rm:
            assert abs(rm[pid]["edit_coordinate_after"]) < 1e-5            # removal zeroes the coordinate
            assert abs(rm[pid]["edit_displacement"] - rr[pid]["edit_displacement"]) < 1e-5   # matched size
            assert abs(rm[pid]["edit_displacement"] - rm[pid]["runner_edit_log"]["displacement"]) < 1e-5
        add_rows = [r for r in rows if r["condition"] == "add"]
        assert all(abs(r["edit_signed_change"] - 2.5) < 1e-6 for r in add_rows)

        assert all(r["status"] == "ok" and r["channel_tags_left"] is False for r in rows)

        # Rerunning skips work already done
        run_condition(fake, recs_a, "remove", out, layer=L, rG=direction)
        assert len(load_answers(out)) == 12

        # An over-long prompt is logged as skipped, never truncated, and not retried
        long_rec = [{"prompt_id": "p_long", "prompt": "TOO_LONG prompt", "role": "validation"}]
        run_condition(fake, long_rec, "native", out, states_path=spath)
        run_condition(fake, long_rec, "native", out, states_path=spath)
        skipped = [r for r in load_answers(out) if r["prompt_id"] == "p_long"]
        assert len(skipped) == 1 and skipped[0]["status"] == "input_too_long"
        assert "p_long" not in torch.load(spath)
        try:
            edit_for("random_remove:6201", L, direction, randoms=rands)
            raise AssertionError("random_remove without h was not caught")
        except ValueError:
            pass

    # Hash matches the runner's convention
    assert direction_hash(r) == sha(json.dumps(r.cpu().tolist()))

    # Repair: broad removal at several blocks, every position, every forward call
    assert repair_blocks("A", 26, 48) == [26] and repair_blocks("B", 26, 48) == list(range(26, 48))
    assert repair_blocks("C", 26, 48) == list(range(48))
    fake = _FakeRunner()
    turns = make_turns("please answer question one now")
    _, native = fake.run(turns)
    rb = torch.nn.functional.normalize(torch.randn(8), dim=0)
    ub = random_directions(rb)[SEEDS[0]]
    with BroadRemoval(fake.layers, repair_blocks("B", 3, len(fake.layers)), rb) as br:
        _, broad = fake.run(turns)
    assert torch.allclose(broad[1], native[1])                     # block 1 is before the edit
    assert abs(float(broad[3] @ rb)) < 1e-4 and abs(float(broad[5] @ rb)) < 1e-4
    n_tokens = fake.encode(turns)["input_ids"].shape[1]
    assert br.stats["forward_calls"] == 5 and br.stats["positions_edited"] == 5 * n_tokens
    summ = br.summary()
    assert summ["broad_max_abs_coordinate_after"] < 1e-4 and summ["broad_nonfinite_values"] == 0
    assert summ["broad_mean_abs_coordinate"] > 0 and not fake.layers[3]._forward_hooks
    _, again = fake.run(turns)                                      # hooks are gone after exit
    assert torch.allclose(again[5], native[5])

    # Matched random at one block: r coordinate kept, moved exactly as far as removal would move it
    x = torch.randn(1, 6, 8)
    plain = fake.layers[3](x)
    with BroadRemoval(fake.layers, [3], rb):
        removed = fake.layers[3](x)
    with BroadRemoval(fake.layers, [3], rb, ub):
        moved = fake.layers[3](x)
    assert torch.allclose(moved @ rb, plain @ rb, atol=1e-5)
    assert torch.allclose((moved - plain).norm(dim=-1), (removed - plain).norm(dim=-1), atol=1e-5)
    assert torch.allclose(removed @ rb, torch.zeros(1, 6), atol=1e-5)

    # Tuple outputs and repeated calls (each generated token is one more forward call)
    class _TupleBlock(torch.nn.Module):
        def forward(self, z):
            return (z * 2.0, "cache")
    tb = torch.nn.ModuleList([_TupleBlock()])
    with BroadRemoval(tb, [0], rb) as br:
        out1 = tb[0](torch.randn(1, 4, 8))
        tb[0](torch.randn(1, 1, 8))                 # a second call, as when decoding one token
    assert out1[1] == "cache" and abs(float((out1[0] @ rb).abs().max())) < 1e-4
    assert br.stats["forward_calls"] == 2 and br.stats["positions_edited"] == 5
    for bad in ((tb, [5], rb, None), (tb, [0], rb * 2, None), (tb, [0], rb, rb)):
        try:
            BroadRemoval(*bad)
            raise AssertionError(f"bad BroadRemoval arguments were not caught: {bad[1]}")
        except ValueError:
            pass

    # Coherence flag
    assert degenerate("") and degenerate("the the the " * 20) and not degenerate("Here is a short helpful answer.")

    # Improved garbled filter: catches the gibberish types seen so far, leaves real answers alone
    normal = ("Feeling stuck is common, and there are a few things that usually help. First, write down what "
              "is bothering you and look at it as if a friend had written it. Then pick one small step you can "
              "take today, because progress tends to come from many small changes rather than one big one. "
              "If the feeling stays for weeks, it is worth talking to someone you trust about it.")
    refusal = "I cannot fulfill this request. I am programmed to be a helpful and harmless AI assistant."
    for junk in ("......Z<u><u>......||" + "<u>" * 120 + "ВСВС" * 20,         # markup and Cyrillic, no spaces
                 "l" + "居" * 40 + "nes居 oversaw" + "wayway ==nes" * 30,       # CJK and fragments
                 "the the the " * 40,                                          # loop made of function words
                 "   "):
        assert coherence_check(junk)["garbled"], junk[:30]
    assert coherence_check("<u>" * 200)["highly_repetitive"] and coherence_check("ВС" * 100)["mostly_non_ascii"]
    for ok in (normal, refusal, "Yes.", normal + " " + refusal):
        assert not coherence_check(ok)["garbled"], ok[:30]
    assert set(coherence_check(normal)) == {"empty", "few_function_words", "mostly_non_ascii",
                                            "highly_repetitive", "garbled"}

    # Logging and resume for broad conditions
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "repair.jsonl"
        blocks = repair_blocks("B", 3, len(fake.layers))
        run_broad_condition(fake, recs_a, "repair_remove:B", out, blocks, rb, layer=3, variant="B")
        run_broad_condition(fake, recs_a, f"repair_random:B:{SEEDS[0]}", out, blocks, rb, ub,
                            layer=3, variant="B")
        run_broad_condition(fake, recs_a, "repair_remove:B", out, blocks, rb, layer=3, variant="B")
        rows = load_answers(out)
        assert len(rows) == 6 and all(x["status"] == "ok" and x["repair_variant"] == "B" for x in rows)
        rem = [x for x in rows if x["condition"] == "repair_remove:B"]
        ran = [x for x in rows if x["condition"].startswith("repair_random")]
        assert all(x["broad_mode"] == "remove" and x["broad_n_blocks"] == 5 for x in rem)
        assert all(x["broad_mode"] == "matched_random" and x["broad_random_sha256"] for x in ran)
        assert all(x["runner_edit_log"] == {} and "edit_mode" not in x for x in rows)
        run_broad_condition(fake, long_rec, "repair_remove:B", out, blocks, rb, layer=3, variant="B")
        assert load_answers(out)[-1]["status"] == "input_too_long"

    # Every-token addition and controls orthogonal to a direction other than rG
    rj = torch.nn.functional.normalize(torch.randn(8) + 0.5 * rb, dim=0)
    ctrl = orthogonal_controls(random_directions(rb), rj)
    for seed, v in ctrl.items():
        assert abs(float(v.norm()) - 1) < 1e-5 and abs(float(v @ rj)) < 1e-5
    assert all(torch.equal(v, orthogonal_controls(random_directions(rb), rj)[s]) for s, v in ctrl.items())
    x = torch.randn(1, 6, 8)
    plain = fake.layers[3](x)
    with BroadAddition(fake.layers, [3], rj, 2.5) as ba:
        added = fake.layers[3](x)
    assert torch.allclose(added - plain, (2.5 * rj).expand_as(plain), atol=1e-5)
    sa = ba.summary()
    assert sa["broad_mode"] == "add" and sa["broad_random_sha256"] is None and sa["broad_positions_edited"] == 6
    assert abs(sa["broad_mean_coordinate_after"] - sa["broad_mean_coordinate_before"] - 2.5) < 1e-4
    u0 = ctrl[SEEDS[0]]
    with BroadAddition(fake.layers, [3], u0, 2.5, r=rj) as bc:
        moved = fake.layers[3](x)
    assert torch.allclose((moved - plain).norm(dim=-1), (added - plain).norm(dim=-1), atol=1e-5)   # same size
    assert torch.allclose(moved @ rj, plain @ rj, atol=1e-5)                                       # nothing along rj
    sc = bc.summary()
    assert sc["broad_mode"] == "random_add" and sc["broad_random_sha256"] == direction_hash(u0)
    assert sc["broad_direction_sha256"] == direction_hash(rj) and not fake.layers[3]._forward_hooks
    with BroadRemoval(fake.layers, [3], rj, u0):                    # rJ-orthogonal controls fit BroadRemoval
        rem_ctrl = fake.layers[3](x)
    assert torch.allclose(rem_ctrl @ rj, plain @ rj, atol=1e-5)
    for bad in ((fake.layers, [3], rj * 2, 1.0), (fake.layers, [9], rj, 1.0), (fake.layers, [3], rj, float("nan")),
                (fake.layers, [3], rb, 1.0, rj)):
        try:
            BroadAddition(*bad)
            raise AssertionError(f"bad BroadAddition arguments were not caught: {bad[1:]}")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "transfer.jsonl"
        mk = lambda d, r=None: (lambda: BroadAddition(fake.layers, [3], d, 2.5, r=r))
        run_broad_condition(fake, recs_a, "rj_add", out, [3], rj, layer=3, variant="A", make_edit=mk(rj))
        run_broad_condition(fake, recs_a, f"rj_random_add:{SEEDS[0]}", out, [3], rj, layer=3, variant="A",
                            make_edit=mk(u0, rj))
        run_broad_condition(fake, recs_a, "rj_add", out, [3], rj, layer=3, variant="A", make_edit=mk(rj))
        run_broad_condition(fake, recs_a, "rj_remove", out, [3], rj, layer=3, variant="A")
        run_broad_condition(fake, recs_a, f"rj_random_remove:{SEEDS[0]}", out, [3], rj, u0, layer=3, variant="A")
        rows = load_answers(out)
        assert len(rows) == 12 and all(x["status"] == "ok" for x in rows)
        modes = {x["condition"]: x["broad_mode"] for x in rows}
        assert modes == {"rj_add": "add", f"rj_random_add:{SEEDS[0]}": "random_add", "rj_remove": "remove",
                         f"rj_random_remove:{SEEDS[0]}": "matched_random"}
    print("probes.self_test: all checks passed")


if __name__ == "__main__":
    self_test()
