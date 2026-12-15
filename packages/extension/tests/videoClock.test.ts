import { describe, expect, it, vi } from "vitest";
import { SimulatedMedia } from "@/core/overlay/simulatedMedia";
import { VideoClock } from "@/core/overlay/videoClock";

describe("VideoClock + SimulatedMedia", () => {
  it("tracks play / pause / seek / playbackRate in media time", () => {
    let wall = 0;
    const media = new SimulatedMedia(60_000, () => wall);
    const clock = new VideoClock(media, () => wall);
    const events: string[] = [];
    clock.on((e) => events.push(e));

    expect(clock.nowMs()).toBe(0);
    media.play();
    wall = 1000;
    expect(clock.nowMs()).toBeCloseTo(1000);
    media.playbackRate = 2;
    wall = 1500;
    expect(clock.nowMs()).toBeCloseTo(2000);
    media.pause();
    wall = 9000;
    expect(clock.nowMs()).toBeCloseTo(2000);
    media.currentTime = 30;
    expect(clock.nowMs()).toBe(30_000);
    expect(events).toEqual(["play", "ratechange", "pause", "seeking", "seeked"]);
    expect(clock.playing).toBe(false);
  });

  it("extrapolates between coarse currentTime updates, bounded", () => {
    let wall = 0;
    const media = { currentTime: 10, paused: false, playbackRate: 1, addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const clock = new VideoClock(media, () => wall);
    expect(clock.nowMs()).toBe(10_000);
    wall = 100;
    expect(clock.nowMs()).toBe(10_100);
    wall = 5000;
    expect(clock.nowMs()).toBe(10_300);
    media.currentTime = 10.25;
    expect(clock.nowMs()).toBe(10_250);
  });

  it("re-attaches to a replaced media element and unbinds the old one", () => {
    const a = new SimulatedMedia();
    const b = new SimulatedMedia();
    const clock = new VideoClock(a);
    const events: string[] = [];
    clock.on((e) => events.push(e));
    clock.attach(b);
    a.play();
    b.play();
    expect(events).toEqual(["play"]);
    expect(clock.element).toBe(b);
  });
});
