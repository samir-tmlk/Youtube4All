/**
 * Shared TypeScript types for Youtube4All Sign DSL v1.0.
 * Strictly mirrors packages/sign-dsl/schema/*.schema.json and docs/API_CONTRACT.md.
 */

export type SignLanguageCode = "ASL" | "LSF" | "BSL" | "DGS" | "ISL";

export type SentenceType =
  | "statement"
  | "polar_question"
  | "wh_question"
  | "rhetorical_question"
  | "conditional"
  | "imperative"
  | "exclamation";

export type EyebrowState = "neutral" | "raised" | "furrowed";

export type HeadMotion = "neutral" | "nod" | "shake" | "tilt_forward" | "tilt_side";

export type MouthMorpheme = "neutral" | "cha" | "mm" | "oo" | "puff" | "tight";

export type SpatialLocus =
  | "center"
  | "left_near"
  | "left_far"
  | "right_near"
  | "right_far"
  | "high_center"
  | "signer_self"
  | "addressee";

export type DominantHand = "right" | "left" | "both";

export interface NonManualMarkers {
  sentence_type: SentenceType;
  eyebrows: EyebrowState;
  head_motion: HeadMotion;
  negation: boolean;
  intensity: number; // 0.0 .. 1.0
  mouth_morpheme?: MouthMorpheme;
}

export interface SignTokenBase {
  start_ms: number;
  end_ms: number;
  locus: SpatialLocus;
  dominant_hand?: DominantHand;
  speed_scale?: number;
  /** A name, place, brand, acronym or number: never left out, signed at natural speed. */
  is_name?: boolean;
}

export interface LexicalSignToken extends SignTokenBase {
  kind: "sign";
  sign_id: string;
}

export interface FingerspellToken extends SignTokenBase {
  kind: "fingerspell";
  text: string;
}

export interface PauseToken extends SignTokenBase {
  kind: "pause";
}

export type SignToken = LexicalSignToken | FingerspellToken | PauseToken;

export interface SignClause {
  non_manual: NonManualMarkers;
  tokens: SignToken[];
}

export interface SignScore {
  version: "1.0";
  language: SignLanguageCode;
  cue_id: string;
  cue_start_ms: number;
  cue_end_ms: number;
  source_text: string;
  clauses: SignClause[];
}

export interface QuaternionKeyframe {
  t_ms: number;
  /** Normalized quaternion [x, y, z, w] in VRM 1.0 normalized bone space. */
  q: [number, number, number, number];
}

export interface ScalarKeyframe {
  t_ms: number;
  v: number;
}

export interface SignStroke {
  start_ms: number;
  end_ms: number;
}

export interface SignClip {
  version: "1.0";
  sign_id: string;
  language: SignLanguageCode;
  fps: number;
  duration_ms: number;
  license: string;
  source?: "procedural" | "mocap_mediapipe" | "mocap_smplerx_wilor" | "blender_authored";
  anchor_hand?: DominantHand;
  stroke?: SignStroke;
  bone_tracks: Record<string, QuaternionKeyframe[]>;
  expression_tracks?: Record<string, ScalarKeyframe[]>;
}

export interface LexiconEntry {
  sign_id: string;
  gloss: string;
  aliases: string[];
  tags?: string[];
  duration_ms: number;
  clip_path: string;
}

export interface PackManifest {
  version: "1.0";
  pack_id: string;
  language: SignLanguageCode;
  display_name: string;
  license: string;
  has_fingerspelling: boolean;
  signs: LexiconEntry[];
}

// --- Translator API Request / Response Types ---

export type LlmMode = "local" | "online";

export interface CaptionCue {
  cue_id: string;
  start_ms: number;
  end_ms: number;
  text: string;
}

export interface TranslateStreamRequest {
  video_id: string;
  pack_id: string;
  source_language: string;
  target_language: SignLanguageCode;
  cues: CaptionCue[];
}

export interface HealthResponse {
  status: "ok";
  version: string;
  llm_mode: LlmMode;
  active_model: string;
  llm_reachable?: boolean;
  default_pack_id: string;
  available_packs: string[];
}

export interface PackSummary {
  pack_id: string;
  language: SignLanguageCode;
  display_name: string;
  version: string;
  sign_count: number;
  has_fingerspelling: boolean;
}

export interface PacksListResponse {
  packs: PackSummary[];
}

export interface SseErrorPayload {
  cue_id?: string;
  code: string;
  message: string;
}

export interface SseDonePayload {
  translated_count: number;
  error_count: number;
  elapsed_ms: number;
}

export interface ByokOverrideHeaders {
  "X-LLM-Mode"?: LlmMode;
  "X-LLM-Base-Url"?: string;
  "X-LLM-Model"?: string;
  "X-LLM-Api-Key"?: string;
}
