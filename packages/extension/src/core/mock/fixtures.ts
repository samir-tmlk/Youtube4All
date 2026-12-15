/**
 * Frozen golden fixtures from `packages/sign-dsl/fixtures/`, bundled for
 * Mock Mode so the extension runs end-to-end without the Python backend.
 */

import type { PackManifest, SignClip, SignScore, TranslateStreamRequest } from "@youtube4all/sign-dsl";
import manifestJson from "@sign-dsl/fixtures/sample_pack_manifest.json";
import helloClipJson from "@sign-dsl/fixtures/sample_sign_clip_hello.json";
import scoreJson from "@sign-dsl/fixtures/sample_sign_score.json";
import requestJson from "@sign-dsl/fixtures/sample_translate_request.json";

export const FIXTURE_MANIFEST = manifestJson as unknown as PackManifest;
export const FIXTURE_HELLO_CLIP = helloClipJson as unknown as SignClip;
export const FIXTURE_SCORE = scoreJson as unknown as SignScore;
export const FIXTURE_REQUEST = requestJson as unknown as TranslateStreamRequest;
