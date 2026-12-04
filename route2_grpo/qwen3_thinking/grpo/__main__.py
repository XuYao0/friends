"""One trainer GPU plus one TRL vLLM generation server (school TRL 0.18.2)."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer
from trl.extras.vllm_client import VLLMClient

from route2_grpo.qwen3.data import fingerprint, read_rows, write_rows
from route2_grpo.qwen3.train import adapter, load_json, save_json, stage, training_args
from ..protocol import correctness_reward, decode, parse, prompt_ids, turns


def select_checkpoint(source, epoch):
    folder = source / "sft-42"
    settings = load_json(folder / "settings.json")
    if (settings["stage"], settings["seed"], settings["protocol"]) != ("sft", 42, "qwen3-native-thinking"):
        raise ValueError("Expected the completed 035 seed-42 thinking SFT")
    selection = source / "selector/selection.json"
    chosen = None
    if epoch == "auto" and selection.exists():
        table = load_json(selection)
        epoch = table["epoch"]
        chosen = table["epochs"][str(epoch)]
        rule = "035 internal selector"
    elif epoch == "auto":
        epoch, rule = 2, "final SFT epoch; selector unavailable at launch"
    else:
        epoch, rule = int(epoch), "explicit epoch"
    if epoch not in (1, 2):
        raise ValueError(f"Invalid SFT epoch: {epoch}")
    cp = folder / f"checkpoint-{64 * epoch}"
    weights = fingerprint(cp / "adapter_model.safetensors")
    config = fingerprint(cp / "adapter_config.json")
    if chosen and (cp.name, weights, config) != (
        chosen["checkpoint"], chosen["weights_sha256"], chosen["adapter_config_sha256"]
    ):
        raise ValueError("Selected 035 adapter differs from the selector record")
    return cp, epoch, rule, dict(adapter_sha256=weights, adapter_config_sha256=config), settings


class Rollouts:
    def __init__(self, tok, folder):
        self.tok, self.folder = tok, folder
        self.seen = set()
        self.step = 0
        folder.mkdir()

    def reward(self, completions, completion_ids, sample_id, gold_emotion, **kwargs):
        # TRL's text decoder skips special tokens. Decode the actual rollout IDs
        # with native tags intact, removing only the end/padding from each sequence.
        replies = []
        for ids in completion_ids:
            stop = next((i for i, t in enumerate(ids) if t in (self.tok.eos_token_id, self.tok.pad_token_id)), len(ids))
            replies.append(decode(self.tok, ids[:stop]))
        rewards = correctness_reward(replies, gold_emotion)
        groups, mixed = [], 0
        for i in range(0, len(replies), 8):
            sid = sample_id[i]
            if sid in self.seen or sample_id[i:i + 8] != [sid] * 8 or gold_emotion[i:i + 8] != [gold_emotion[i]] * 8:
                raise ValueError("TRL rollout group is duplicated or incomplete")
            self.seen.add(sid)
            group_rewards = rewards[i:i + 8]
            mixed += 0 < sum(group_rewards) < 8
            groups.append(dict(sample_id=sid, gold=gold_emotion[i], answers=replies[i:i + 8],
                               predictions=[parse(r) for r in replies[i:i + 8]], rewards=group_rewards))
        self.step += 1
        write_rows(self.folder / f"step-{self.step:03}.jsonl", groups)
        invalid = sum(parse(r) is None for r in replies)
        print(f"rollout {self.step}/128  reward={sum(rewards)/len(rewards):.3f}  "
              f"invalid={invalid}/{len(replies)}  mixed={mixed}/{len(groups)}", flush=True)
        return rewards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "manifest", "sft", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--epoch", choices=("auto", "1", "2"), default="auto")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--group-port", type=int, required=True)
    a = p.parse_args()
    if torch.cuda.device_count() != 1:
        p.error("Expose only the training GPU to this process")
    a.dtype, a.seed, a.cpu, a.micro_batch = torch.bfloat16, 42, False, 2
    cp, epoch, rule, signature, sft = select_checkpoint(a.sft, a.epoch)
    print(f"GRPO warm start: {cp} ({rule}), seed=42", flush=True)
    for name, digest in sft["model_files"].items():
        if fingerprint(a.model / name) != digest:
            raise ValueError(f"Base snapshot differs from 035: {name}")
    path = a.data / "grpo.jsonl"
    digest = fingerprint(path)
    if digest != load_json(a.manifest)["sha256"][path.name]:
        raise ValueError("Frozen GRPO data mismatch")
    records = read_rows(path)
    if (len({r["sample_id"] for r in records}) != 2048 or
            Counter(r["has_memory"] for r in records) != {True: 1024, False: 1024}):
        raise ValueError("Expected the full frozen 2048-example GRPO set")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = []
    for r in records:
        text = tok.apply_chat_template(turns(r), tokenize=False, enable_thinking=True, add_generation_prompt=True)
        ids = tok.encode(text)
        if ids != prompt_ids(tok, r) or len(ids) + 1024 > 8192:
            raise ValueError(f"Invalid thinking prefix or context length: {r['sample_id']}")
        rows.append(dict(sample_id=r["sample_id"], prompt=text, gold_emotion=r["gold_emotion"]))
    probes = [next(row["prompt"] for row, r in zip(rows, records) if r["has_memory"] == flag) for flag in (True, False)]
    from vllm.transformers_utils.tokenizer import get_tokenizer
    engine_tok = get_tokenizer(str(a.model))
    if any(engine_tok.encode(text) != tok.encode(text) for text in probes):
        raise ValueError("vLLM and the training tokenizer disagree on the native thinking prefix")
    cfg = dict(seed=42, sft_epoch=epoch, **signature, data_sha256=digest, model_files=sft["model_files"],
               code_sha256=fingerprint(Path(__file__)), protocol="035-native-thinking", n=2048,
               generations=8, prompts_per_step=16, max_new_tokens=1024, beta=0.04, temperature=1.0, lr=1e-5)
    with stage(a.out / f"grpo-42-from-epoch{epoch}", cfg) as dest:
        if dest is None:
            return
        save_json(dest / "initialization.json", dict(checkpoint=str(cp), selection_rule=rule, **signature))
        set_seed(42)
        policy = adapter(a, cp, trainable=True)
        args = GRPOConfig(**training_args(a, dest), learning_rate=1e-5, gradient_accumulation_steps=64,
                          num_train_epochs=1, num_generations=8, beta=0.04, loss_type="grpo",
                          max_prompt_length=None, max_completion_length=1024, temperature=1.0, top_p=1.0,
                          top_k=None, num_iterations=1, use_vllm=True, vllm_mode="server",
                          vllm_server_base_url=f"http://127.0.0.1:{a.port}", save_strategy="no")
        audit = Rollouts(tok, dest / "rollouts")

        class CheckedTrainer(GRPOTrainer):
            def _move_model_to_vllm(self):
                super()._move_model_to_vllm()
                if self.state.global_step > 1:
                    return
                token_lists = self.vllm_client.generate(probes, n=1, temperature=0.0, max_tokens=1)
                gaps = []
                for prompt, tokens in zip(probes, token_lists, strict=True):
                    batch = tok(prompt, add_special_tokens=False, return_tensors="pt").to(self.accelerator.device)
                    with torch.inference_mode():
                        scores = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    gaps.append((scores.max() - scores[tokens[0]]).item())
                save_json(dest / f"vllm_sync_step{self.state.global_step}.json", dict(logit_gaps=gaps))
                if any(gap > 0.5 for gap in gaps):
                    raise ValueError("vLLM and the training policy disagree after weight sync")

        with patch("trl.trainer.grpo_trainer.VLLMClient", partial(VLLMClient, group_port=a.group_port)):
            trainer = CheckedTrainer(model=policy, processing_class=tok, args=args,
                                     train_dataset=Dataset.from_list(rows), reward_funcs=audit.reward)
        reference = adapter(a, cp).requires_grad_(False).eval()
        trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
        trainer.train()
        if trainer.state.global_step != 128 or audit.seen != {r["sample_id"] for r in records}:
            raise ValueError("Incomplete GRPO optimization or prompt coverage")
        trainer.save_model(str(dest / "adapter"))
        save_json(dest / "training_log.json", trainer.state.log_history)
        print(f"GRPO complete: 128 updates; SFT epoch {epoch}", flush=True)


if __name__ == "__main__":
    main()
