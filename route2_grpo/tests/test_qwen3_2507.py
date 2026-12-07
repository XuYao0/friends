"""Experiment 050 protocol, frozen split, selection and CPU integration tests."""

# ruff: noqa: E402 -- allow running this file directly in both repository layouts.
import importlib.util
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

FRIENDS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FRIENDS))
from route2_grpo.qwen3.data import fingerprint, read_rows, write_rows
from route2_grpo.qwen3_2507.common import load, save
from route2_grpo.qwen3_2507.prepare_data import EXPERIMENT, PROBE, REASON as QUOTAS, half_test, ids, episodes
from route2_grpo.qwen3_2507.protocol import (
    DIRECT,
    REASON,
    THINK,
    decode,
    parse,
    prefix,
    reward,
    sft_tokens,
    turns,
)
from route2_grpo.qwen3_2507.smoke import audit

ROOT = (
    FRIENDS.parent / "experiment"
    if (FRIENDS.parent / "experiment").is_dir()
    else FRIENDS.parent / "gp/experiment"
)
DATA = ROOT / EXPERIMENT / "data"
EXTRAS = all(importlib.util.find_spec(m) for m in ("peft", "torch", "transformers", "numpy"))
ROW = dict(
    sample_id="unique-secret",
    gold_emotion="joy",
    episode_group="S01E01",
    local_dialogue=[],
    target={"speaker": "A", "text": "Great!"},
    has_memory=True,
    memory="Earlier record",
    final_reason="Looks delighted.",
    cot_source="star",
    blind_emotion="fear",
    sample_copy_index=0,
)


class Template:
    eos_token = "<eos>"
    eos_token_id = 0

    def __init__(self, thinking=False, opened=True):
        self.thinking, self.opened = thinking, opened

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        text = ""
        for m in messages:
            text += m["role"] + "\n"
            if self.thinking and m["role"] == "assistant":
                text += "<think>\n" + m["reasoning_content"] + "\n</think>\n\n"
            text += m["content"] + self.eos_token + "\n"
        if add_generation_prompt:
            text += "assistant\n"
            if self.thinking and self.opened:
                text += "<think>\n"
        return text

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text.replace(self.eos_token, "\0")))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids)).replace("\0", self.eos_token)


class ProtocolTests(unittest.TestCase):
    def test_all_templates_and_reward(self):
        for mode, tok in [
            (DIRECT, Template()),
            (REASON, Template()),
            (THINK, Template(True)),
            (THINK, Template(True, False)),
        ]:
            p = prefix(tok, ROW, mode)
            item = sft_tokens(tok, ROW, mode)
            self.assertEqual(item["labels"][: len(p.ids)], [-100] * len(p.ids))
            target = decode(tok, item["labels"][len(p.ids) : -1])
            self.assertEqual(item["input_ids"], p.ids + item["labels"][len(p.ids) :])
            self.assertEqual(item["labels"][-1], tok.eos_token_id)
            self.assertEqual(parse(target, mode, p.open_think), "joy")
            self.assertEqual(reward(target, "anger", mode, p.open_think), 0)
            if mode == THINK:
                self.assertEqual(target.startswith(ROW["final_reason"]), p.open_think)
            if mode == DIRECT:
                self.assertEqual(target, '{"emotion": "joy"}')
            visible = json.loads(turns(ROW, mode)[1]["content"])
            self.assertEqual(set(visible), {"local_dialogue", "target", "earlier_records"})
            self.assertEqual(
                set(json.loads(turns(dict(ROW, has_memory=False), mode)[1]["content"])),
                {"local_dialogue", "target"},
            )
        self.assertEqual(
            Template().apply_chat_template(
                [dict(role="assistant", content="a", reasoning_content="hidden")],
                tokenize=False,
                add_generation_prompt=False,
            ),
            "assistant\na<eos>\n",
        )

    def test_strict_parsing(self):
        answer = '{"emotion":"fear"}'
        for s in (
            answer,
            "</think>" + answer,
            " <think>  </think>" + answer,
            "x</think>" + answer + "x",
            "x</think></think>" + answer,
            "<think>x<think>y</think>" + answer,
            'x</think>{"emotion":"wrong"}',
            'x</think>{"reason":"y","emotion":"fear"}',
            'x</think>{"emotion":"fear","emotion":"joy"}',
        ):
            self.assertIsNone(parse(s, THINK, True), s)
        self.assertIsNone(parse("because</think>" + answer, THINK, False))
        self.assertEqual(parse("<think>because</think>" + answer, THINK, True), "fear")
        self.assertEqual(parse("because</think>" + answer, THINK, True), "fear")
        for s in (
            answer,
            '{"reason":" ","emotion":"fear"}',
            '{"reason":1,"emotion":"fear"}',
            '{"reason":"x","emotion":[]}',
        ):
            self.assertIsNone(parse(s, REASON))
        self.assertIsNone(parse('{"reason":"ok","emotion":"fear"}', DIRECT))

    def test_full_template_smoke(self):
        for mode in (DIRECT, REASON, THINK):
            rows = read_rows(DATA / ("sft_direct.jsonl" if mode == DIRECT else "sft_reasoning.jsonl"))
            report = audit(Template(mode == THINK), rows, mode, 100000)
            self.assertEqual(report["rows"], 2257 if mode == DIRECT else 2341)

    def test_frozen_data(self):
        manifest = load(DATA / "manifest.json")
        for name, digest in manifest["sha256"].items():
            self.assertEqual(fingerprint(DATA / name), digest)
        direct, reason, grpo, probe, selector = [
            read_rows(DATA / (n + ".jsonl"))
            for n in ("sft_direct", "sft_reasoning", "grpo_1024", "grpo_probe_256", "selector_974")
        ]
        half = half_test(next(ROOT.glob("034_*/*.pyz")))
        self.assertTrue(ids(probe) <= ids(grpo))
        self.assertEqual(len(ids(grpo)), 1024)
        self.assertEqual(sum(r["has_memory"] for r in selector), 424)
        self.assertEqual(len({(r["sample_id"], r["sample_copy_index"]) for r in reason}), 2341)
        self.assertEqual(Counter(r["gold_emotion"] for r in reason), QUOTAS)
        self.assertEqual(Counter(r["gold_emotion"] for r in probe), PROBE)
        self.assertEqual(
            Counter(r["gold_emotion"] for r in reason if r["sample_copy_index"]), {"disgust": 75, "fear": 65}
        )
        for i, a in enumerate((direct + reason, grpo, selector, half)):
            for b in (direct + reason, grpo, selector, half)[i + 1 :]:
                self.assertFalse(ids(a) & ids(b))
                self.assertFalse(episodes(a) & episodes(b))
        self.assertEqual(len(manifest["episodes"]["reasoning_source"]), 70)

    def test_native_rollout_scoring(self):
        from route2_grpo.qwen3_2507.grpo import Rollouts

        tok = Template(True)
        tok.pad_token_id = tok.eos_token_id
        with TemporaryDirectory() as tmp:
            scorer = Rollouts(tok, THINK, Path(tmp), 2, 1)
            raw = 'reason</think>\n\n{"emotion":"joy"}'
            values = scorer.score(
                [], [tok.encode(raw) + [0], tok.encode("wrong")], ["a"] * 2, ["joy"] * 2, [True] * 2
            )
            self.assertEqual(values, [1, 0])
            self.assertEqual(read_rows(Path(tmp) / "step-001.jsonl")[0]["attempts"][0]["raw"], raw)


@unittest.skipUnless(EXTRAS, "requires local Torch, Transformers and PEFT")
class LocalPipeline(unittest.TestCase):
    def test_selector_tie_and_paired_bootstrap(self):
        from route2_grpo.qwen3_2507.pipeline import choose
        from route2_grpo.qwen3_2507.summarize import align, historical, summarize
        from route2_grpo.qwen3_2507.common import save_rows

        half = half_test(next(ROOT.glob("034_*/*.pyz")))
        archived, _ = historical(ROOT, half, DATA.parent / "reference/028_predictions.jsonl.gz")
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            group = out / "g2"
            candidates = []
            for tag in ("epoch2", "step-32", "step-64"):
                adapter = group / tag / "adapter"
                adapter.mkdir(parents=True)
                (adapter / "adapter_model.safetensors").write_bytes(tag.encode())
                stage = group / "selector_974" / tag
                rows = [dict(r, prediction=r["gold_emotion"]) for r in read_rows(DATA / "selector_974.jsonl")]
                save_rows(stage / "predictions.jsonl", rows)
                save(
                    stage / "metrics.json",
                    dict(
                        n=974,
                        weighted_f1=1,
                        artifacts={"predictions.jsonl": fingerprint(stage / "predictions.jsonl")},
                    ),
                )
                candidates.append((tag, adapter))
            self.assertEqual(choose(group, "grpo-best", candidates)[0], "epoch2")
            dest = group / "half_test_1489/epoch2"
            save_rows(dest / "predictions.jsonl", archived["034/sft"])
            save(
                dest / "metrics.json",
                dict(artifacts={"predictions.jsonl": fingerprint(dest / "predictions.jsonl")}),
            )
            report = summarize(DATA.parent, out)
            for v in report["bootstrap"]["comparisons"]["g2/grpo-best minus 034/sft"].values():
                self.assertEqual(v["ci95_pp"], [0, 0])
            self.assertEqual(report["table"]["g2/grpo-best"]["half_test_1489"]["n"], 1489)
            self.assertEqual(len(report["historical"]), 6)
            self.assertRaises(ValueError, align, half, archived["034/sft"][:-1])

    def test_train_reload_greedy_and_probe(self):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        from transformers import PreTrainedTokenizerFast

        try:
            from transformers import Qwen3Config as Config, Qwen3ForCausalLM as Model
        except ImportError:
            from transformers import Qwen2Config as Config, Qwen2ForCausalLM as Model
        from route2_grpo.qwen3_2507.sft import train
        from route2_grpo.qwen3_2507.eval_greedy import evaluate
        from route2_grpo.qwen3_2507.probe_pass8 import probe

        torch.set_num_threads(1)
        torch.manual_seed(42)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, data, out = [root / k for k in ("model", "data", "sft")]
            model.mkdir()
            data.mkdir()
            vocab = {
                t: i for i, t in enumerate(["<pad>", "<eos>"] + sorted(pre_tokenizers.ByteLevel.alphabet()))
            }
            vocab_model = Tokenizer(models.BPE(vocab, []))
            vocab_model.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            vocab_model.decoder = decoders.ByteLevel()
            tok = PreTrainedTokenizerFast(tokenizer_object=vocab_model, pad_token="<pad>", eos_token="<eos>")
            tok.chat_template = (
                "{% for m in messages %}{{m.role+'\\n'}}{% if m.role=='assistant' %}"
                "{{'<think>\\n'+m.reasoning_content+'\\n</think>\\n\\n'}}{% endif %}{{m.content+eos_token+'\\n'}}"
                "{% endfor %}{% if add_generation_prompt %}{{'assistant\\n<think>\\n'}}{% endif %}"
            )
            tok.save_pretrained(model)
            net = Model(
                Config(
                    vocab_size=len(tok),
                    hidden_size=16,
                    head_dim=8,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    max_position_embeddings=2048,
                    pad_token_id=0,
                    eos_token_id=1,
                    bos_token_id=1,
                )
            )
            net.save_pretrained(model)
            rows = [
                dict(ROW, sample_id=str(i), has_memory=bool(i), gold_emotion=("anger", "joy")[i])
                for i in range(2)
            ]
            files = ["sft_reasoning.jsonl", "selector_974.jsonl", "grpo_probe_256.jsonl"]
            for name in files:
                write_rows(data / name, rows)
            save(data / "manifest.json", dict(sha256={name: fingerprint(data / name) for name in files}))
            train(model, data, THINK, out, smoke=True, cpu=True)
            meta = load(out / "sft_meta.json")
            self.assertEqual(meta["steps"], 2)
            cp = out / meta["checkpoints"]["1"]["path"]
            before = fingerprint(cp / "adapter_model.safetensors")
            train(model, data, THINK, out, smoke=True, cpu=True)
            self.assertEqual(before, fingerprint(cp / "adapter_model.safetensors"))
            ev = root / "eval"
            evaluate(model, cp, data / files[1], ev, THINK, "selector_974", 3, 1, cpu=True)
            pred = (ev / "predictions.jsonl").read_bytes()
            (ev / "metrics.json").unlink()
            evaluate(model, cp, data / files[1], ev, THINK, "selector_974", 3, 1, cpu=True)
            self.assertEqual((ev / "predictions.jsonl").read_bytes(), pred)
            self.assertEqual(load(ev / "metrics.json")["slices"]["has_memory"]["n"], 1)
            probe(model, cp, data / files[2], root / "probe", THINK, 3, 4, cpu=True)
            attempts = read_rows(root / "probe/probe_rollouts.jsonl")
            self.assertEqual([len(r["attempts"]) for r in attempts], [8, 8])


if __name__ == "__main__":
    unittest.main()
