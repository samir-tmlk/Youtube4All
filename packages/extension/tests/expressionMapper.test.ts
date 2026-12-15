import { describe, expect, it } from "vitest";
import { ARKIT_BLENDSHAPES, ARKIT_TO_VRM_FALLBACK, ExpressionMapper, VRM_PRESETS } from "@/core/engine/expressionMapper";
import { MANNEQUIN_EXPRESSIONS } from "@/core/engine/mannequinAvatar";

describe("ExpressionMapper", () => {
  it("knows all 52 ARKit blendshapes and has a fallback entry for each", () => {
    expect(new Set(ARKIT_BLENDSHAPES).size).toBe(52);
    for (const name of ARKIT_BLENDSHAPES) expect(ARKIT_TO_VRM_FALLBACK[name]).toBeDefined();
  });

  it("drives ARKit blendshapes directly on perfect-sync avatars (case-insensitive)", () => {
    const m = new ExpressionMapper(ARKIT_BLENDSHAPES.map((n) => n[0]!.toUpperCase() + n.slice(1)));
    expect(m.supportsFullArkit).toBe(true);
    expect(m.map({ browInnerUp: 0.7, jawOpen: 0.4 })).toEqual({ BrowInnerUp: 0.7, JawOpen: 0.4 });
  });

  it("falls back to VRM 1.0 presets on standard avatars, combining with max", () => {
    const m = new ExpressionMapper(VRM_PRESETS);
    expect(m.supportsFullArkit).toBe(false);
    const out = m.map({ browInnerUp: 1, browOuterUpLeft: 1, jawOpen: 0.5, mouthSmileLeft: 0.5, eyeBlinkLeft: 1 });
    expect(out.surprised).toBeCloseTo(0.55);
    expect(out.aa).toBeCloseTo(0.45);
    expect(out.happy).toBeCloseTo(0.3);
    expect(out.blinkLeft).toBe(1);
  });

  it("passes VRM preset names straight through and ignores unknown names", () => {
    const m = new ExpressionMapper(VRM_PRESETS);
    expect(m.map({ happy: 0.8, notAThing: 1, sad: 0 })).toEqual({ happy: 0.8 });
  });

  it("clamps weights to [0, 1]", () => {
    const m = new ExpressionMapper(["jawOpen"]);
    expect(m.map({ jawOpen: 3 })).toEqual({ jawOpen: 1 });
  });

  it("maps the mannequin's native ARKit subset directly", () => {
    const m = new ExpressionMapper(MANNEQUIN_EXPRESSIONS);
    expect(m.map({ cheekPuff: 0.6, tongueOut: 1 })).toEqual({ cheekPuff: 0.6 });
  });
});
