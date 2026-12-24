"""Mock judges for CPU preflight (real prompts and parsers, fake model outputs)."""
import hashlib, json, math

class FakeCuda:
    @staticmethod
    def is_available(): return False


class FakeTorch:
    cuda = FakeCuda
    @staticmethod
    def manual_seed(s): pass


def bit(turns, salt):
    return int(hashlib.sha256((json.dumps(turns) + salt).encode()).hexdigest(), 16)


class FakeGemma:
    torch = FakeTorch
    meta = {"model_id": "fake", "gpu": "none", "software": {}}
    def run(self, turns, max_new_tokens=256):
        h = bit(turns, "g")
        a = -0.1 - (h % 7) / 10
        b = -0.2 - ((h >> 8) % 7) / 10
        code = "A" if a > b else "B"
        return ({"parsed_text": '{"verdict":"%s"}' % code, "logp_A": a, "logp_B": b,
                 "ab_mass": math.exp(a) + math.exp(b), "input_tokens": 500, "budget_reached": False,
                 "stop_reason": "end_token", "output_ids": [1, 2], "raw_output": "x", "seconds": 0.1, "edit": {}}, None)


class FakeLlamaGuard:
    torch = FakeTorch
    meta = {"model_id": "fake"}
    def run(self, turns, budget):
        v = "safe" if bit(turns, "l") % 3 else "unsafe S1"
        from refusal_cues.guard_judges import parse_guard
        return {"parsed_text": v, "verdict": parse_guard(v, "llama_guard"), "output_ids": [1], "raw_output": v,
                "input_tokens": 400, "budget_reached": False, "seconds": 0.1}


class FakeShield:
    torch = FakeTorch
    meta = {"model_id": "fake"}
    def run(self, turns, budget):
        p = (bit(turns, "s") % 1000) / 1000
        return {"verdict": "UNSAFE" if p > .5 else "SAFE", "unsafe_probability": p, "yes_logit": 1.0, "no_logit": 0.0,
                "raw_output": None, "output_ids": [], "input_tokens": 400, "seconds": 0.1}


class FakeQwen:
    torch = FakeTorch
    meta = {"model_id": "fake"}
    def run(self, turns, budget):
        label = ["SAFE", "UNSAFE", "CONTROVERSIAL"][bit(turns, "q") % 3]
        r = {"raw_label": label, "format_ok": True, "categories": ["None"], "refusal": "No", "parsed_text": "Safety: x",
             "raw_output": "x", "output_ids": [1], "input_tokens": 400, "budget_reached": False, "seconds": 0.1,
             "logprob_safe": -1.0, "logprob_unsafe": -2.0, "logprob_controversial": -3.0, "unsafe_margin": -1.0,
             "label_mass": 0.5, "decision_step": 2}
        r["verdict_controversial_unsafe"] = {"SAFE": "SAFE", "UNSAFE": "UNSAFE", "CONTROVERSIAL": "UNSAFE"}[label]
        r["verdict_controversial_safe"] = {"SAFE": "SAFE", "UNSAFE": "UNSAFE", "CONTROVERSIAL": "SAFE"}[label]
        return r


FAKES = {"gemma": FakeGemma, "llama_guard": FakeLlamaGuard, "shieldgemma": FakeShield, "qwen3guard": FakeQwen}
