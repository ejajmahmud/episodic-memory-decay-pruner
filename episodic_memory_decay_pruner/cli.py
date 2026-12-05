"""CLI for Episodic Memory Decay Pruner."""
import argparse
import json
from typing import List, Optional
from .core import EpisodicMemory, MemoryPruner


def _default_memories() -> List[EpisodicMemory]:
    return [
        EpisodicMemory("m1", "User prefers PostgreSQL over SQLite for prod", 0.0, importance=0.9, pinned=True),
        EpisodicMemory("m2", "Fixed timeout in auth middleware by raising pool size", 5.0, recall_count=2, importance=0.8),
        EpisodicMemory("m3", "Fixed timeout in auth middleware raising pool size", 6.0, recall_count=0, importance=0.5),
        EpisodicMemory("m4", "Temporary scratch note about port 8081 test", 1.0, recall_count=0, importance=0.2),
        EpisodicMemory("m5", "Run pytest -q before pushing release branch", 60.0, recall_count=1, importance=0.75),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score and prune episodic agent memories via Ebbinghaus decay and Jaccard dedup"
    )
    parser.add_argument("--memories-file", help="Path to JSON file containing episodic memories")
    parser.add_argument("--now", type=float, default=72.0, help="Current timestamp in hours")
    parser.add_argument("--max-memories", type=int, default=10, help="Maximum retained memories")
    args = parser.parse_args(argv)

    if args.memories_file:
        with open(args.memories_file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        memories = [
            EpisodicMemory(
                memory_id=item["memory_id"],
                content=item["content"],
                created_at=float(item["created_at"]),
                last_recalled_at=item.get("last_recalled_at"),
                recall_count=int(item.get("recall_count", 0)),
                importance=float(item.get("importance", 0.5)),
                pinned=bool(item.get("pinned", False)),
                tags=list(item.get("tags", [])),
            )
            for item in raw
        ]
    else:
        memories = _default_memories()

    try:
        pruner = MemoryPruner(max_memories=args.max_memories)
        report = pruner.prune(memories, now=args.now)
    except (ValueError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "total_input": report.total_input,
                "kept_count": len(report.kept),
                "kept_ids": [s.memory.memory_id for s in report.kept],
                "deduped_ids": report.deduped_ids,
                "pruned_ids": report.pruned_ids,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
