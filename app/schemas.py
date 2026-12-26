"""Pydantic schemas for ASR API responses."""

from __future__ import annotations

from typing import Any, Literal, Dict, List, Optional

from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, StrictStr


class ExecutionStats(BaseModel):
    generation_retries: StrictInt | None = Field(None, ge=0)
    oom_retries: StrictInt | None = Field(None, ge=0)
    wall_s: StrictFloat | None = Field(None, ge=0, allow_inf_nan=False)
    peak_gib: StrictFloat | None = Field(None, ge=0, allow_inf_nan=False)
    asr_batches: list[StrictInt] | None = None
    align_batches: list[StrictInt] | None = None


class AcceptedStats(BaseModel):
    unaligned_clips: StrictInt | None = Field(None, ge=0)
    speech_clips: StrictInt | None = Field(None, ge=0)
    dual_align_clips: StrictInt | None = Field(None, ge=0)
    dual_align_fallbacks: StrictInt | None = Field(None, ge=0)
    dual_align_skipped: StrictInt | None = Field(None, ge=0)


class InferenceStats(BaseModel):
    execution: ExecutionStats | None = None
    accepted: AcceptedStats | None = None


class WordTimestampSchema(BaseModel):
    text: str
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")


class SegmentSchema(BaseModel):
    chunk: StrictInt | None = Field(None, ge=0)
    id: int
    start: float = Field(description="Segment start time in seconds")
    end: float = Field(description="Segment end time in seconds")
    text: str
    words: Optional[List[WordTimestampSchema]] = None


class UnalignedSegmentSchema(BaseModel):
    id: StrictInt = Field(ge=0)
    chunk: StrictInt = Field(ge=0)
    text: StrictStr
    start: None
    end: None
    words: List[WordTimestampSchema] = Field(max_length=0)
    alignment_error: Literal["ALIGNMENT_OUT_OF_BOUNDS"]


class EndAdjustment(BaseModel):
    chunk: StrictInt = Field(ge=0)
    word: StrictInt = Field(ge=0)
    local_end_sec: StrictFloat = Field(ge=0, allow_inf_nan=False)


class AudioClock(BaseModel):
    sample_rate: StrictInt = Field(gt=0)
    frames: StrictInt = Field(gt=0)
    chunk_ends: list[StrictInt]
    end_adjustments: list[EndAdjustment]


class TranscriptionResultSchema(BaseModel):
    audio_clock: AudioClock | None = None
    api_version: StrictStr | None = None
    capabilities: dict[str, StrictBool] | None = None
    model_revision: StrictStr | None = None
    aligner: StrictStr | None = None
    aligner_revision: StrictStr | None = None
    engine_version: StrictStr | None = None
    parameters: dict[str, StrictBool | StrictInt | StrictFloat | StrictStr] | None = (
        None
    )
    inference_stats: InferenceStats | None = None
    model: str
    language: str
    duration_sec: float
    processing_time_sec: float
    rtf: float = Field(
        default=0.0, description="Real-Time Factor (processing_time / audio_duration)"
    )
    text: str
    alignment_status: Literal["full", "partial"] | None = None
    segments: List[SegmentSchema | UnalignedSegmentSchema] = Field(default_factory=list)
    words: Optional[List[WordTimestampSchema]] = None


class TaskStatusSchema(BaseModel):
    task_id: str
    status: str = Field(
        description="queued | decoding | processing | cancelling | cancelled | completed | failed"
    )
    filename: Optional[str] = None
    duration_sec: Optional[float] = None
    total_chunks: int = 0
    completed_chunks: int = 0
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    language_requested: Optional[str] = None
    return_timestamps: bool = True
    include_words: bool = True
    allow_partial_alignment: StrictBool = False
    created_at: float
    updated_at: float
    completed_at: Optional[float] = None
    error: Optional[str] = None
    result: Optional[TranscriptionResultSchema] = None


class WorkerStatusSchema(BaseModel):
    gpu_id: str
    pid: Optional[int] = None
    alive: bool
    ready: bool = False
    generation: int = 0


class HealthResponseSchema(BaseModel):
    status: str
    backend: str
    model: str
    aligner_enabled: bool
    workers: List[WorkerStatusSchema]
    inflight_batches: int
    active_background_jobs: int
    readiness: bool = False


class OpenAIModelItem(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "qwen3-asr"


class OpenAIModelListResponse(BaseModel):
    object: str = "list"
    data: List[OpenAIModelItem]


def to_openai_verbose_json(
    result: Dict[str, Any], include_words: bool = True
) -> Dict[str, Any]:
    """Convert internal transcription result into OpenAI Whisper verbose_json format."""
    payload: Dict[str, Any] = {
        "task": "transcribe",
        "language": result.get("language", ""),
        "duration": result.get("duration_sec", 0.0),
        "text": result.get("text", ""),
        "segments": [
            {
                "id": seg["id"],
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
            for seg in result.get("segments", [])
        ],
    }
    if include_words and result.get("words") is not None:
        payload["words"] = [
            {"word": w["text"], "start": w["start"], "end": w["end"]}
            for w in result["words"]
        ]
    return payload
