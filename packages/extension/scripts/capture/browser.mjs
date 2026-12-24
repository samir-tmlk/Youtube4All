/** Serves the capture pages of src/capture and drives them in headless Chrome. Shared by the capture tools. */

import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { createServer } from "vite";

const HERE = resolve(import.meta.dirname, "../..");
const REPO = resolve(HERE, "../..");
const AVATARS = join(REPO, "packs/asl-starter/avatars");
const CHROMES = [
  process.env.CHROME,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
];

export const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));

export function packDir(pack) {
  // Research packs live in the main checkout, also when this runs in a git worktree.
  const main = resolve(REPO, execFileSync("git", ["rev-parse", "--git-common-dir"], { cwd: REPO, encoding: "utf8" }).trim(), "..");
  const places = [resolve(pack), ...[REPO, main].flatMap((r) => [join(r, "packs", pack), join(r, "datasets/packs", pack)])];
  const dir = places.find((d) => existsSync(join(d, "manifest.json")));
  if (!dir) throw new Error(`no pack "${pack}" (looked in ${places.join(", ")})`);
  return dir;
}

/** Serves the capture page, the avatars and the clips of the pack. */
export async function serve(clips) {
  const server = await createServer({
    configFile: false,
    root: join(HERE, "src/capture"),
    publicDir: false,
    cacheDir: join(HERE, "node_modules/.vite-capture"),
    logLevel: "error",
    resolve: { alias: { "@sign-dsl": join(REPO, "packages/sign-dsl"), "@avatars": AVATARS, "@": join(HERE, "src") } },
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null, fs: { allow: [REPO] } },
    plugins: [
      {
        name: "capture-files",
        configureServer({ middlewares }) {
          middlewares.use((req, res, next) => {
            const [, kind, name] = /^\/(avatars|clips)\/([^/?]+)$/.exec(decodeURIComponent(req.url)) ?? [];
            if (!kind) return next();
            const file = kind === "clips" ? clips.get(name.replace(/\.json$/, "")) : join(AVATARS, name);
            if (file && existsSync(file)) return void res.end(readFileSync(file));
            res.statusCode = 404;
            res.end();
          });
        },
      },
    ],
  });
  await server.listen();
  return server;
}

/** A page in headless Chrome, driven over the DevTools protocol. */
export async function openPage(url, api = "avatarCapture") {
  const binary = CHROMES.find((c) => c && existsSync(c));
  if (!binary) throw new Error("Google Chrome not found; set CHROME to its path");
  const profile = mkdtempSync(join(tmpdir(), "avatar-capture-"));
  const flags = ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "about:blank"];
  const chrome = spawn(binary, flags, { stdio: ["ignore", "ignore", "pipe"] });
  const exited = once(chrome, "exit");
  let quit = async () => chrome.kill();
  const close = async () => {
    // Asked to quit, Chrome also ends its helper processes; on Windows, killing it leaves them holding the profile.
    await quit().catch(() => chrome.kill());
    const timer = setTimeout(() => chrome.kill(), 5000);
    await exited;
    clearTimeout(timer);
    try {
      rmSync(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
    } catch (e) {
      console.warn(`Could not delete the temporary folder ${profile}: ${e.message}`);
    }
  };
  try {
    const address = await new Promise((done, failed) => {
      let log = "";
      chrome.stderr.on("data", (d) => {
        const found = /ws:\/\/\S+/.exec((log += d));
        if (found) done(found[0]);
      });
      exited.then(() => failed(new Error(`Chrome did not start: ${log}`)));
    });
    const socket = new WebSocket(address);
    await once(socket, "open");
    let lastId = 0;
    const waiting = new Map();
    socket.onmessage = ({ data }) => {
      const { id, result, error } = JSON.parse(data);
      if (!id) return;
      const { done, failed } = waiting.get(id);
      waiting.delete(id);
      if (error) failed(new Error(error.message));
      else done(result);
    };
    socket.onclose = () => {
      for (const { failed } of waiting.values()) failed(new Error("Chrome closed"));
    };
    const send = (method, params, sessionId) =>
      new Promise((done, failed) => {
        waiting.set(++lastId, { done, failed });
        socket.send(JSON.stringify({ id: lastId, method, params, sessionId }));
      });
    quit = () => send("Browser.close");
    const { targetId } = await send("Target.createTarget", { url });
    const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
    const evaluate = async (expression) => {
      const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
      return r.result.value;
    };
    const deadline = Date.now() + 60_000;
    while (!(await evaluate(`Boolean(window.${api})`).catch(() => false))) {
      if (Date.now() > deadline) throw new Error("the capture page did not load");
      await new Promise((r) => setTimeout(r, 50));
    }
    const call = (method, ...args) => evaluate(`${api}.${method}(${args.map((a) => JSON.stringify(a)).join(",")})`);
    return { call, close };
  } catch (e) {
    await close();
    throw e;
  }
}
