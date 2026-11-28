"""Friends + MELD causal scene memory, character cards, and retrieval.

Both stages support realtime and OpenAI Batch requests. Batch preparation is offline;
collection can replay the archived raw responses from local files.
"""

from .batch import (batch_status, collect_batch, collect_recognize_r1, collect_recognize_r2,
                    prepare_fast, prepare_recognize_r1, prepare_slow, submit_batch)
from .db import (
    ContextMode, ContextUtterance, MeldTarget, SceneScript, ScriptUtterance, get_local_context,
    load_exp014_flags, load_meld_targets, load_scenes,
)
from .retriever import (
    RetrievalResult, RetrievedFastRecord, SearchQuery, parse_search_query, retrieve,
)
from .schema import (
    CharacterCard, FastMemoryRecord, parse_card_markdown, parse_fast_markdown,
    render_card_markdown, render_fast_markdown,
)
from .splits import (build_split, get_sample_tiers, get_subset_sample_ids, load_split_manifest,
                     stratified_sample_by_emotion)
from .store import MemoryStore

from .llm import (LLMClient, LLMMessage, LLMResponse, MockLLMClient, OpenAIChatClient,
                  OpenAIResponsesClient, ToolCall, ToolDefinition)
from .prompts import (EMOTIONS, SEARCH_MEMORY_TOOL, build_fast_writer_messages,
                      build_recognizer_messages, build_slow_card_messages,
                      format_retrieval_tool_output, parse_emotion_prediction, scene_record_id)
from .stage_a import StageAConfig, build_fast_memory, build_slow_cards
from .stage_b import StageBConfig, classification_metrics, run_stage_b

__all__ = [
    "build_split", "get_sample_tiers", "get_subset_sample_ids", "load_split_manifest",
    "stratified_sample_by_emotion",
    "ContextMode", "EMOTIONS", "LLMClient", "LLMMessage", "LLMResponse", "MockLLMClient",
    "OpenAIChatClient", "OpenAIResponsesClient", "SEARCH_MEMORY_TOOL", "StageAConfig",
    "StageBConfig", "ToolCall", "ToolDefinition", "build_fast_memory", "build_fast_writer_messages",
    "build_recognizer_messages", "build_slow_card_messages", "build_slow_cards",
    "classification_metrics", "format_retrieval_tool_output", "load_exp014_flags",
    "parse_emotion_prediction", "run_stage_b", "scene_record_id",
    "CharacterCard", "ContextUtterance", "FastMemoryRecord", "MeldTarget", "MemoryStore",
    "RetrievalResult", "RetrievedFastRecord", "SceneScript", "ScriptUtterance", "SearchQuery",
    "get_local_context", "load_meld_targets", "load_scenes", "parse_card_markdown",
    "parse_fast_markdown", "parse_search_query", "render_card_markdown", "render_fast_markdown",
    "prepare_recognize_r1", "collect_recognize_r1", "collect_recognize_r2",
    "retrieve", "batch_status", "collect_batch", "prepare_fast", "prepare_slow", "submit_batch",
]
