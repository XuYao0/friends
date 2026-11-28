"""Run from friends/ with python -m memory_engine.cli."""

import argparse
import json
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory

from . import batch
from .anonymize import run_anonymize
from .llm import MockLLMClient, OpenAIChatClient, OpenAIResponsesClient
from .splits import build_split
from .stage_a import StageAConfig, build_fast_memory, build_slow_cards
from .stage_b import StageBConfig, run_stage_b

PACKAGE = Path(__file__).resolve().parent
DEFAULT_DB = PACKAGE.parents[1] / "experiment/MELD_Friends_DB/meld_friends.sqlite3"


def _temperature(value):
    return None if value.lower() == "none" else float(value)


def _model_options(parser):
    parser.add_argument("--client", choices=["mock", "chat", "responses"], default="mock")
    parser.add_argument("--model", help="Model name sent to the endpoint (required for HTTP clients)")
    parser.add_argument("--mock-mode", choices=["auto", "search", "direct"], default="auto")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable name")
    parser.add_argument("--allow-empty-api-key", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--instructions", help="Additional Responses API instructions")
    parser.add_argument("--timeout-s", type=float, default=60)
    parser.add_argument("--max-retries", type=int, default=2, help="Transient HTTP retries")
    parser.add_argument("--max-token-field", choices=["max_completion_tokens", "max_tokens"],
                        default="max_completion_tokens")


def _client(args, parser):
    if args.client == "mock":
        return MockLLMClient(args.mock_mode, args.model or "offline-mock")
    if not args.model:
        parser.error("--model is required for chat and responses")
    options = {k: getattr(args, k) for k in ("model", "base_url", "api_key_env", "allow_empty_api_key",
                                              "reasoning_effort", "timeout_s", "max_retries")}
    if args.client == "chat":
        return OpenAIChatClient(**options, max_token_field=args.max_token_field)
    return OpenAIResponsesClient(**options, instructions=args.instructions)


def _config_options(parser, config):
    # Unspecified switches inherit dataclass defaults, keeping CLI and Python runs identical.
    for f in fields(config):
        opts = {"default": argparse.SUPPRESS}
        if f.name == "db_path":
            opts = {"type": Path, "default": DEFAULT_DB}
        elif f.name in {"store_dir", "output_dir", "exp014_dir", "split_manifest"}:
            opts.update(type=Path, required=f.name in {"store_dir", "output_dir"})
        elif f.name in {"seasons", "episodes", "splits", "characters"}:
            opts.update(nargs="+", type=int if f.name in {"seasons", "episodes"} else str)
        elif f.name == "context_mode":
            opts["choices"] = ["meld_dialog", "same_scene", "script_window"]
        elif f.name == "split_subset":
            opts["type"] = str
        elif f.name == "subset":
            opts["choices"] = ["all", "014_positive", "balanced_1to1"]
        elif f.name == "temperature":
            opts.update(type=_temperature, help="Float, or 'none' to omit from the HTTP request")
        elif isinstance(f.default, bool):
            opts["action"] = argparse.BooleanOptionalAction
        else:
            opts["type"] = float if isinstance(f.default, float) else int
        parser.add_argument("--" + f.name.replace("_", "-"), **opts)


def _batch_commands(subs):
    for layer in ("fast", "slow", "recognize-r1"):
        prepare = subs.add_parser(f"batch-prepare-{layer}", help=f"Prepare pending {layer} requests offline")
        prepare.add_argument("--batch-dir", type=Path, required=True)
        prepare.add_argument("--model", required=True)
        prepare.add_argument("--endpoint", choices=batch.ENDPOINTS, default=batch.RESPONSES)
        prepare.add_argument("--reasoning-effort")
        if layer == "recognize-r1":
            _config_options(prepare, StageBConfig)
            continue
        prepare.add_argument("--db-path", type=Path, default=DEFAULT_DB)
        prepare.add_argument("--store-dir", type=Path, required=True)
        prepare.add_argument("--temperature", type=_temperature, default=0.0)
        prepare.add_argument("--max-tokens", type=int, default=1536)
        prepare.add_argument("--overwrite", action="store_true")
        if layer == "fast":
            prepare.add_argument("--seasons", nargs="+", type=int)
            prepare.add_argument("--episodes", nargs="+", type=int)
            prepare.add_argument("--max-keywords", type=int, default=8)
        else:
            prepare.add_argument("--season", required=True, type=int)
            prepare.add_argument("--characters", nargs="+", default=argparse.SUPPRESS)
            prepare.add_argument("--min-extra-character-scenes", type=int)
    for name in ("submit", "status", "collect-fast", "collect-slow", "collect-recognize-r1", "collect-recognize-r2"):
        sub = subs.add_parser("batch-" + name)
        sub.add_argument("--batch-dir", type=Path, required=True)
        sub.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable name")
        if name == "submit":
            sub.add_argument("--force", action="store_true")
        elif name == "status":
            sub.add_argument("--wait", action="store_true")
            sub.add_argument("--poll-interval-s", type=float, default=30)
        else:
            sub.add_argument("--from-local", action="store_true")
            if name != "collect-recognize-r2":
                sub.add_argument("--store-dir", type=Path, help="Override the store saved in the manifest")
            if name.startswith("collect-recognize"):
                sub.add_argument("--output-dir", type=Path)
            if name == "collect-recognize-r1":
                sub.add_argument("--r2-batch-dir", type=Path)


def _run_batch(args):
    if args.command.startswith("batch-prepare"):
        cls, prepare = StageAConfig, batch.prepare_fast
        if args.command == "batch-prepare-recognize-r1":
            cls, prepare = StageBConfig, batch.prepare_recognize_r1
        config = {f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)}
        if args.command == "batch-prepare-slow":
            config["seasons"] = [args.season]
            prepare = batch.prepare_slow
        return prepare(cls(**config), args.batch_dir, args.model, endpoint=args.endpoint,
                       reasoning_effort=args.reasoning_effort)
    options = {"api_key_env": args.api_key_env}
    if args.command == "batch-submit":
        return batch.submit_batch(args.batch_dir, force=args.force, **options)
    if args.command == "batch-status":
        return batch.batch_status(args.batch_dir, wait=args.wait, poll_interval_s=args.poll_interval_s,
                                  **options)
    if args.command == "batch-collect-recognize-r1":
        return batch.collect_recognize_r1(args.batch_dir, r2_batch_dir=args.r2_batch_dir, store_dir=args.store_dir,
                                          output_dir=args.output_dir, from_local=args.from_local, **options)
    if args.command == "batch-collect-recognize-r2":
        return batch.collect_recognize_r2(args.batch_dir, output_dir=args.output_dir,
                                          from_local=args.from_local, **options)
    return batch.collect_batch(args.batch_dir, args.command.removeprefix("batch-collect-"),
                               store_dir=args.store_dir, from_local=args.from_local, **options)


def _demo(args, root):
    store = root / "memory"
    output = root / "recognition"
    client = MockLLMClient(args.mock_mode)
    config = StageAConfig(args.db_path, store, seasons=[args.memory_season],
                          episodes=[args.memory_episode], max_workers=args.max_workers)
    fast = build_fast_memory(client, config)
    slow = build_slow_cards(client, config)
    recognition = run_stage_b(client, StageBConfig(
        args.db_path, store, output, seasons=[args.target_season], episodes=[args.target_episode],
        limit=args.limit, max_workers=args.max_workers))
    paths = [store / name for name in ("fast_index.json", "slow_index.json",
                                       "stage_a_fast_trace.jsonl", "stage_a_slow_trace.jsonl")]
    paths.extend(output / name for name in ("predictions.jsonl", "trace.jsonl", "summary.json"))
    if (not all(p.is_file() and p.stat().st_size for p in paths)
            or fast["errors"] or slow["errors"] or not recognition["completed"] or recognition["errors"]):
        raise RuntimeError("demo did not produce the complete set of successful offline artifacts")
    return {"client": "offline-mock", "fast": fast, "slow": slow, "recognition": recognition,
            "artifacts": [str(p) for p in paths] if args.output_dir else [],
            "temporary_artifacts_removed": args.output_dir is None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    actions = {"build-fast": (StageAConfig, build_fast_memory),
               "build-slow": (StageAConfig, build_slow_cards),
               "recognize": (StageBConfig, run_stage_b)}
    for name, (config, _) in actions.items():
        sub = subs.add_parser(name)
        _config_options(sub, config)
        _model_options(sub)
    split = subs.add_parser("build-split", help="Freeze chronological Scheme A episode subsets")
    experiment = DEFAULT_DB.parent.parent
    anon = subs.add_parser("anonymize", help="Verify the read-only backup and generate main-six copies")
    anon.add_argument("--experiment-dir", type=Path, default=experiment)
    anon.add_argument("--product", choices=["backup", "db", "memory", "all"], default="all")
    split.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    split.add_argument("--exp014-dir", type=Path, default=experiment / "014_MELD_long_history")
    split.add_argument("--deepseek-tsv", type=Path,
                       help="Defaults to the historical comparison under --exp014-dir if present")
    split.add_argument("--output-dir", type=Path, default=experiment / "MELD_Friends_splits")
    split.add_argument("--name", default="scheme_a_v1")
    split.add_argument("--seed", type=int, default=42)
    _batch_commands(subs)
    demo = subs.add_parser("demo", help="Verify both stages offline on two small episode slices")
    demo.add_argument("--db-path", type=Path, default=DEFAULT_DB)
    demo.add_argument("--output-dir", type=Path, help="Retain memory/ and recognition/ here")
    demo.add_argument("--memory-season", type=int, default=1)
    demo.add_argument("--memory-episode", type=int, default=1)
    demo.add_argument("--target-season", type=int, default=2)
    demo.add_argument("--target-episode", type=int, default=1)
    demo.add_argument("--max-workers", type=int, default=4)
    demo.add_argument("--limit", type=int, default=4)
    demo.add_argument("--mock-mode", choices=["auto", "search", "direct"], default="search")
    args = parser.parse_args(argv)
    if args.command.startswith("batch-"):
        try:
            result = _run_batch(args)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"{args.command}: {exc}\n")
    elif args.command == "anonymize":
        result = run_anonymize(args.experiment_dir, args.product)
    elif args.command == "build-split":
        ds = args.deepseek_tsv
        if ds is None:
            historical = args.exp014_dir / "analysis/historical_deepseek_vs_014.tsv"
            ds = historical if historical.is_file() else None
        try:
            manifest = build_split(args.db_path, args.exp014_dir, args.output_dir,
                                   deepseek_tsv=ds, name=args.name, seed=args.seed)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"build-split: {exc}\n")
        result = {"manifest": str(args.output_dir / f"{args.name}.json"),
                  "samples": str(args.output_dir / manifest["samples_file"]),
                  "subset_counts": manifest["subset_counts"]}
    elif args.command == "demo":
        if args.output_dir:
            result = _demo(args, args.output_dir)
        else:
            with TemporaryDirectory(prefix="demo-", dir=PACKAGE) as temp:
                result = _demo(args, Path(temp))
    else:
        config, run = actions[args.command]
        cfg = config(**{f.name: getattr(args, f.name) for f in fields(config) if hasattr(args, f.name)})
        result = run(_client(args, parser), cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(any(result.get(k) for k in ("errors", "incomplete_seasons", "api_errors",
                                            "parse_errors", "missing")))


if __name__ == "__main__":
    raise SystemExit(main())
