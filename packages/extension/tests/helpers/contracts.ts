/**
 * Test helpers validating objects against the FROZEN JSON Schemas in
 * packages/sign-dsl/schema (draft 2020-12), so extension output is checked
 * against the real contract rather than a re-typed copy.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Ajv2020 from "ajv/dist/2020.js";

const schemaDir = resolve(import.meta.dirname, "../../../sign-dsl/schema");
const load = (name: string) => JSON.parse(readFileSync(resolve(schemaDir, name), "utf-8"));

const ajv = new Ajv2020({ allErrors: true, strict: false });
const validators = {
  score: ajv.compile(load("sign_score.schema.json")),
  clip: ajv.compile(load("sign_clip.schema.json")),
  manifest: ajv.compile(load("pack_manifest.schema.json")),
};

export function schemaErrors(kind: keyof typeof validators, value: unknown): string[] {
  const v = validators[kind];
  return v(value) ? [] : (v.errors ?? []).map((e) => `${e.instancePath} ${e.message}`);
}
