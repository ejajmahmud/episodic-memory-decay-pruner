"""Core Ebbinghaus decay, recall reinforcement, and Jaccard deduplication pruner."""
from dataclasses import dataclass, field
import math
import re
from typing import Dict, FrozenSet, List, Optional, Sequence, Set


_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_text(text: str) -> FrozenSet[str]:
    """Normalize text into lowercase alphanumeric token set for Jaccard similarity."""
    return frozenset(_WORD_RE.findall(text.lower()))


def jaccard_similarity(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


@dataclass
class EpisodicMemory:
    """Single agent episodic memory record."""

    memory_id: str
    content: str
    created_at: float
    last_recalled_at: Optional[float] = None
    recall_count: int = 0
    importance: float = 0.5
    pinned: bool = False
    tags: List[str] = field(default_factory=list)

    @property
    def effective_timestamp(self) -> float:
        return self.last_recalled_at if self.last_recalled_at is not None else self.created_at


@dataclass
class ScoredMemory:
    """Memory annotated with retention and composite utility."""

    memory: EpisodicMemory
    retention: float
    utility: float
    stability: float


@dataclass
class PruneReport:
    """Result of deduplicating and pruning an episodic memory set."""

    kept: List[ScoredMemory]
    pruned_ids: List[str]
    deduped_ids: List[str]
    total_input: int


class MemoryPruner:
    """Scores, reinforces, deduplicates, and prunes agent episodic memories."""

    def __init__(
        self,
        base_stability: float = 24.0,
        reinforcement_gain: float = 1.65,
        min_retention: float = 0.15,
        jaccard_threshold: float = 0.75,
        max_memories: Optional[int] = None,
    ) -> None:
        if base_stability <= 0.0:
            raise ValueError("base_stability must be positive")
        if reinforcement_gain < 1.0:
            raise ValueError("reinforcement_gain must be >= 1.0")
        if not 0.0 <= min_retention <= 1.0:
            raise ValueError("min_retention must be in [0, 1]")
        if not 0.0 <= jaccard_threshold <= 1.0:
            raise ValueError("jaccard_threshold must be in [0, 1]")
        if max_memories is not None and max_memories < 0:
            raise ValueError("max_memories must be non-negative")
        self.base_stability = base_stability
        self.reinforcement_gain = reinforcement_gain
        self.min_retention = min_retention
        self.jaccard_threshold = jaccard_threshold
        self.max_memories = max_memories

    def stability_of(self, mem: EpisodicMemory) -> float:
        """Compute memory stability S boosted by recall count and importance."""
        imp = max(0.05, min(1.0, mem.importance))
        recalls = max(0, mem.recall_count)
        return self.base_stability * (self.reinforcement_gain ** recalls) * (0.5 + imp)

    def score(self, mem: EpisodicMemory, now: float) -> ScoredMemory:
        """Evaluate Ebbinghaus exponential retention and composite utility at time now."""
        dt = max(0.0, now - mem.effective_timestamp)
        stab = self.stability_of(mem)
        retention = math.exp(-dt / stab)
        imp = max(0.0, min(1.0, mem.importance))
        utility = 1.0 if mem.pinned else (retention * (0.4 + 0.6 * imp))
        return ScoredMemory(
            memory=mem,
            retention=retention,
            utility=utility,
            stability=stab,
        )

    def reinforce(self, mem: EpisodicMemory, now: float) -> EpisodicMemory:
        """Record a successful recall event, increasing stability and refreshing recency."""
        return EpisodicMemory(
            memory_id=mem.memory_id,
            content=mem.content,
            created_at=mem.created_at,
            last_recalled_at=max(now, mem.effective_timestamp),
            recall_count=mem.recall_count + 1,
            importance=mem.importance,
            pinned=mem.pinned,
            tags=list(mem.tags),
        )

    def prune(self, memories: Sequence[EpisodicMemory], now: float) -> PruneReport:
        """Deduplicate near-identical episodes, drop decayed ones, and enforce capacity."""
        if not memories:
            return PruneReport(kept=[], pruned_ids=[], deduped_ids=[], total_input=0)

        scored = [self.score(m, now) for m in memories]
        # Highest utility first so the strongest representative survives deduplication
        scored.sort(
            key=lambda s: (s.memory.pinned, s.utility, s.memory.effective_timestamp),
            reverse=True,
        )

        survivors: List[ScoredMemory] = []
        survivor_tokens: List[FrozenSet[str]] = []
        deduped_ids: List[str] = []

        for item in scored:
            toks = tokenize_text(item.memory.content)
            matched_idx: Optional[int] = None
            for idx, existing_toks in enumerate(survivor_tokens):
                if jaccard_similarity(toks, existing_toks) >= self.jaccard_threshold:
                    matched_idx = idx
                    break
            if matched_idx is not None and not item.memory.pinned:
                # Merge recall count & tags into the surviving representative
                rep = survivors[matched_idx].memory
                merged_tags = sorted(set(rep.tags) | set(item.memory.tags))
                rep_updated = EpisodicMemory(
                    memory_id=rep.memory_id,
                    content=rep.content,
                    created_at=min(rep.created_at, item.memory.created_at),
                    last_recalled_at=max(rep.effective_timestamp, item.memory.effective_timestamp),
                    recall_count=rep.recall_count + item.memory.recall_count,
                    importance=max(rep.importance, item.memory.importance),
                    pinned=rep.pinned,
                    tags=merged_tags,
                )
                survivors[matched_idx] = self.score(rep_updated, now)
                deduped_ids.append(item.memory.memory_id)
                continue
            survivors.append(item)
            survivor_tokens.append(toks)

        # Threshold decay pruning (never prune pinned memories)
        after_decay: List[ScoredMemory] = []
        pruned_ids: List[str] = []
        for item in survivors:
            if not item.memory.pinned and item.retention < self.min_retention:
                pruned_ids.append(item.memory.memory_id)
            else:
                after_decay.append(item)

        # Capacity enforcement
        after_decay.sort(
            key=lambda s: (s.memory.pinned, s.utility, s.memory.effective_timestamp),
            reverse=True,
        )
        if self.max_memories is not None and len(after_decay) > self.max_memories:
            kept: List[ScoredMemory] = []
            for item in after_decay:
                if len(kept) < self.max_memories or item.memory.pinned:
                    kept.append(item)
                else:
                    pruned_ids.append(item.memory.memory_id)
            # If pinned alone exceed max_memories, keep all pinned as invariant
        else:
            kept = after_decay

        return PruneReport(
            kept=kept,
            pruned_ids=pruned_ids,
            deduped_ids=deduped_ids,
            total_input=len(memories),
        )
