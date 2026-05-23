"""Pydantic v2 contracts for the four cognitive layers.

These types live at every boundary between Memory, Perception, Decision, and
Action. No free-form dicts cross a role boundary.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


MemoryKind = Literal["fact", "preference", "tool_outcome", "scratchpad"]


class MemoryItem(BaseModel):
    id: str
    kind: MemoryKind
    keywords: list[str] = Field(default_factory=list)
    descriptor: str
    value: dict[str, Any] = Field(default_factory=dict)
    artifact_id: Optional[str] = None
    source: str = ""
    run_id: str = ""
    goal_id: Optional[str] = None
    confidence: float = 1.0
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Artifact(BaseModel):
    id: str
    content_type: str = "text/plain"
    size_bytes: int = 0
    source: str = ""
    descriptor: str = ""


class Goal(BaseModel):
    id: str
    text: str
    done: bool = False
    attach_artifact_id: Optional[str] = None


class Observation(BaseModel):
    goals: list[Goal] = Field(default_factory=list)

    @property
    def all_done(self) -> bool:
        return bool(self.goals) and all(g.done for g in self.goals)

    def next_unfinished(self) -> Optional[Goal]:
        for g in self.goals:
            if not g.done:
                return g
        return None


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # Optional id (e.g. from gateway's tool_call id) so the loop can pair calls
    # back to provider metadata if needed. Not load-bearing for dispatch.
    id: Optional[str] = None

    model_config = ConfigDict(extra="allow")


class DecisionOutput(BaseModel):
    answer: Optional[str] = None
    tool_call: Optional[ToolCall] = None

    @property
    def is_answer(self) -> bool:
        return self.answer is not None and self.tool_call is None


# --- internal LLM I/O schemas (used with gateway response_format) ---

class _PerceptionGoal(BaseModel):
    """One goal as emitted by the Perception LLM. Positional — no id field."""
    text: str
    done: bool = False
    # Integer index into the memory hits list (only entries that carry an
    # artifact_id). Mapped back to art:... by Python post-processing. The
    # LLM never emits a raw handle string, so it cannot hallucinate one.
    artifact_index: Optional[int] = None


class PerceptionLLMOut(BaseModel):
    goals: list[_PerceptionGoal] = Field(default_factory=list)


class MemoryClassifyOut(BaseModel):
    """Schema for the Memory.remember classification call."""
    kind: MemoryKind
    keywords: list[str] = Field(default_factory=list)
    descriptor: str
    value: dict[str, Any] = Field(default_factory=dict)
    # The classifier may emit "skip" semantically by returning kind="scratchpad"
    # with an empty descriptor; the caller decides whether to persist.
