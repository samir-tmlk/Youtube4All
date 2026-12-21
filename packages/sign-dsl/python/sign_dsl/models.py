"""Shared Pydantic v2 models for Youtube4All Sign DSL v1.0.

Strictly mirrors packages/sign-dsl/schema/*.schema.json and docs/API_CONTRACT.md.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SignLanguageCode = Literal["ASL", "LSF", "BSL", "DGS", "ISL"]
SentenceType = Literal[
    "statement",
    "polar_question",
    "wh_question",
    "rhetorical_question",
    "conditional",
    "imperative",
    "exclamation",
]
EyebrowState = Literal["neutral", "raised", "furrowed"]
HeadMotion = Literal["neutral", "nod", "shake", "tilt_forward", "tilt_side"]
MouthMorpheme = Literal["neutral", "cha", "mm", "oo", "puff", "tight"]
SpatialLocus = Literal[
    "center",
    "left_near",
    "left_far",
    "right_near",
    "right_far",
    "high_center",
    "signer_self",
    "addressee",
]
DominantHand = Literal["right", "left", "both"]
TokenKind = Literal["sign", "fingerspell", "pause"]
LlmMode = Literal["local", "online"]
ClipSource = Literal[
    "procedural",
    "mocap_mediapipe",
    "mocap_smplerx_wilor",
    "blender_authored",
]


class NonManualMarkers(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentence_type: SentenceType = "statement"
    eyebrows: EyebrowState = "neutral"
    head_motion: HeadMotion = "neutral"
    negation: bool = False
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    mouth_morpheme: MouthMorpheme = "neutral"


class SignToken(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: TokenKind
    sign_id: str | None = Field(default=None, pattern=r"^[A-Z0-9_]+$")
    text: str | None = Field(default=None, min_length=1, max_length=48)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=1)
    locus: SpatialLocus = "center"
    dominant_hand: DominantHand = "right"
    speed_scale: float = Field(default=1.0, ge=0.5, le=2.0)
    # A name, place, brand, acronym or number: never left out, signed at natural speed.
    is_name: bool | None = None

    @model_validator(mode="after")
    def validate_token_constraints(self) -> SignToken:
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be strictly greater than start_ms")
        if self.kind == "sign" and not self.sign_id:
            raise ValueError("sign_id is required when kind == 'sign'")
        if self.kind == "fingerspell" and not self.text:
            raise ValueError("text is required when kind == 'fingerspell'")
        return self


class SignClause(BaseModel):
    model_config = ConfigDict(extra="forbid")

    non_manual: NonManualMarkers
    tokens: list[SignToken] = Field(min_length=1)


class SignScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    language: SignLanguageCode
    cue_id: str = Field(min_length=1)
    cue_start_ms: int = Field(ge=0)
    cue_end_ms: int = Field(ge=1)
    source_text: str
    clauses: list[SignClause] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_cue_bounds(self) -> SignScore:
        if self.cue_end_ms <= self.cue_start_ms:
            raise ValueError("cue_end_ms must be strictly greater than cue_start_ms")
        return self


class QuaternionKeyframe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_ms: int = Field(ge=0)
    q: tuple[float, float, float, float]


class ScalarKeyframe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_ms: int = Field(ge=0)
    v: float = Field(ge=0.0, le=1.0)


class SignStroke(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_stroke_bounds(self) -> SignStroke:
        if self.end_ms <= self.start_ms:
            raise ValueError("stroke.end_ms must be strictly greater than stroke.start_ms")
        return self


class SignClip(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    sign_id: str = Field(pattern=r"^[A-Z0-9_]+$")
    language: SignLanguageCode
    fps: int = Field(ge=15, le=60)
    duration_ms: int = Field(ge=100, le=10000)
    license: str = Field(min_length=2)
    source: ClipSource = "procedural"
    anchor_hand: DominantHand = "right"
    stroke: SignStroke | None = None
    bone_tracks: dict[str, list[QuaternionKeyframe]] = Field(min_length=1)
    expression_tracks: dict[str, list[ScalarKeyframe]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_clip_stroke(self) -> SignClip:
        if self.stroke is not None and self.stroke.end_ms > self.duration_ms:
            raise ValueError("stroke.end_ms must not exceed clip duration_ms")
        return self


class LexiconEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sign_id: str = Field(pattern=r"^[A-Z0-9_]+$")
    gloss: str = Field(min_length=1)
    aliases: list[str]
    tags: list[str] = Field(default_factory=list)
    duration_ms: int = Field(ge=100)
    clip_path: str = Field(min_length=1)


class PackManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"] = "1.0"
    pack_id: str = Field(pattern=r"^[a-z0-9-]+$")
    language: SignLanguageCode
    display_name: str = Field(min_length=1)
    license: str = Field(min_length=2)
    has_fingerspelling: bool = True
    signs: list[LexiconEntry]


# --- Translator API Request / Response Models ---


class CaptionCue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cue_id: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=1)
    text: str


class TranslateStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(min_length=1)
    pack_id: str = Field(default="asl-starter", pattern=r"^[a-z0-9-]+$")
    source_language: str = "en"
    target_language: SignLanguageCode = "ASL"
    cues: list[CaptionCue] = Field(min_length=1)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    llm_mode: LlmMode
    active_model: str
    llm_reachable: bool | None = None
    default_pack_id: str
    available_packs: list[str]


class PackSummary(BaseModel):
    pack_id: str
    language: SignLanguageCode
    display_name: str
    version: str
    sign_count: int
    has_fingerspelling: bool


class PacksListResponse(BaseModel):
    packs: list[PackSummary]


class SseErrorPayload(BaseModel):
    cue_id: str | None = None
    code: str
    message: str


class SseDonePayload(BaseModel):
    translated_count: int
    error_count: int
    elapsed_ms: int
