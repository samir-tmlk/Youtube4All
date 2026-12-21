#!/usr/bin/env node
/**
 * Zero-dependency contract sanity checker for packages/sign-dsl.
 * Validates schemas are valid JSON and golden fixtures satisfy key invariants.
 */

import { readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");

function loadJson(relPath) {
  const full = resolve(root, relPath);
  return JSON.parse(readFileSync(full, "utf-8"));
}

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`Contract validation failed: ${msg}`);
  }
}

// 1. Ensure all JSON schemas parse cleanly
const schemas = [
  "schema/sign_score.schema.json",
  "schema/sign_clip.schema.json",
  "schema/pack_manifest.schema.json",
];
for (const s of schemas) {
  const parsed = loadJson(s);
  assert(parsed.$schema && parsed.title, `Invalid schema structure in ${s}`);
}

// 2. Validate sample SignScore fixture
const score = loadJson("fixtures/sample_sign_score.json");
assert(score.version === "1.0", "SignScore version must be 1.0");
assert(score.cue_end_ms > score.cue_start_ms, "cue_end_ms must exceed cue_start_ms");
assert(Array.isArray(score.clauses) && score.clauses.length > 0, "SignScore must have clauses");
for (const clause of score.clauses) {
  assert(clause.non_manual, "Clause missing non_manual");
  assert(Array.isArray(clause.tokens) && clause.tokens.length > 0, "Clause missing tokens");
  for (const tok of clause.tokens) {
    assert(tok.end_ms > tok.start_ms, "Token end_ms must exceed start_ms");
    if (tok.kind === "sign") assert(typeof tok.sign_id === "string", "sign token requires sign_id");
    if (tok.kind === "fingerspell") assert(typeof tok.text === "string", "fingerspell token requires text");
    if ("is_name" in tok) assert(typeof tok.is_name === "boolean", "is_name must be a boolean");
  }
}

// 3. Validate sample SignClip fixture + optional stroke bounds
const clip = loadJson("fixtures/sample_sign_clip_hello.json");
assert(clip.version === "1.0", "SignClip version must be 1.0");
assert(clip.fps >= 15 && clip.fps <= 60, "SignClip fps out of range");
assert(Object.keys(clip.bone_tracks).length > 0, "SignClip needs at least one bone track");
if (clip.stroke) {
  assert(
    clip.stroke.start_ms >= 0 &&
      clip.stroke.end_ms > clip.stroke.start_ms &&
      clip.stroke.end_ms <= clip.duration_ms,
    "SignClip stroke bounds invalid"
  );
}
// VRM 1.0 axis check on HELLO rest pose (right arm lowered by +Z, so q.z > 0)
assert(
  clip.bone_tracks.rightUpperArm[0].q[2] > 0,
  "HELLO fixture rightUpperArm rest quaternion must use VRM 1.0 (+Z lowers right arm)"
);

// 3b. Validate canonical VRM 1.0 conventions file
const conventions = loadJson("conventions/vrm1_canonical.json");
assert(conventions.space === "vrm1_normalized", "vrm1_canonical.json must declare vrm1_normalized");
assert(conventions.skeleton && conventions.torso_box && conventions.axes, "Missing canonical sections");
for (const [bone, frames] of Object.entries(clip.bone_tracks)) {
  assert(frames.length > 0, `Empty track for ${bone}`);
  for (const f of frames) {
    assert(Array.isArray(f.q) && f.q.length === 4, `Invalid quaternion on ${bone}`);
    const norm = Math.hypot(...f.q);
    assert(Math.abs(norm - 1.0) < 0.02, `Quaternion on ${bone} not unit length (norm=${norm})`);
  }
}

// 4. Validate sample PackManifest fixture
const manifest = loadJson("fixtures/sample_pack_manifest.json");
assert(manifest.version === "1.0", "PackManifest version must be 1.0");
assert(Array.isArray(manifest.signs) && manifest.signs.length > 0, "PackManifest must list signs");

// 5. Cross-check SignScore references exist in PackManifest
const validIds = new Set(manifest.signs.map((s) => s.sign_id));
for (const clause of score.clauses) {
  for (const tok of clause.tokens) {
    if (tok.kind === "sign") {
      assert(validIds.has(tok.sign_id), `SignScore references unknown sign_id '${tok.sign_id}'`);
    }
  }
}

console.log("All Sign DSL v1.0 schemas and golden fixtures validated successfully.");
