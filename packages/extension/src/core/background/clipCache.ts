/**
 * Persistent clip cache (IndexedDB) used by the service worker.
 *
 * Clips are immutable per pack version (the API serves
 * `GET /v1/packs/{pack}/clips/{sign}?v=<pack.version>` with
 * `Cache-Control: immutable`), so entries never need revalidation:
 *  - key   = `${scope}|${version}|${signId}` with scope = `${backendOrigin}|${packId}`
 *  - a new pack version evicts every entry of the same scope with another version
 *  - the store is bounded (LRU on `lastUsed`, refreshed at most once per hour)
 */

import type { SignClip } from "@youtube4all/sign-dsl";

export interface PersistentClipCache {
  get(scope: string, version: string, signId: string): Promise<SignClip | undefined>;
  put(scope: string, version: string, signId: string, clip: SignClip): Promise<void>;
  /** Removes entries of `scope` whose version differs from `keepVersion`; returns the count. */
  evictOtherVersions(scope: string, keepVersion: string): Promise<number>;
  count(): Promise<number>;
  clear(): Promise<void>;
}

interface ClipRecord {
  key: string;
  scope: string;
  version: string;
  signId: string;
  clip: SignClip;
  lastUsed: number;
}

const DB_NAME = "youtube4all-clips";
const DB_VERSION = 1;
const STORE = "clips";
const TOUCH_INTERVAL_MS = 60 * 60 * 1000;

export const DEFAULT_MAX_PERSISTED_CLIPS = 4000;

function req<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

function done(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
  });
}

export class IdbClipCache implements PersistentClipCache {
  private db: Promise<IDBDatabase> | null = null;

  constructor(
    private readonly factory: IDBFactory = indexedDB,
    private readonly maxEntries = DEFAULT_MAX_PERSISTED_CLIPS,
    private readonly now: () => number = Date.now,
  ) {}

  private open(): Promise<IDBDatabase> {
    if (!this.db) {
      this.db = new Promise<IDBDatabase>((resolve, reject) => {
        const r = this.factory.open(DB_NAME, DB_VERSION);
        r.onupgradeneeded = () => {
          const store = r.result.createObjectStore(STORE, { keyPath: "key" });
          store.createIndex("scope", "scope");
          store.createIndex("lastUsed", "lastUsed");
        };
        r.onsuccess = () => resolve(r.result);
        r.onerror = () => reject(r.error);
      }).catch((err: unknown) => {
        this.db = null;
        throw err;
      });
    }
    return this.db;
  }

  static key(scope: string, version: string, signId: string): string {
    return `${scope}|${version}|${signId}`;
  }

  async get(scope: string, version: string, signId: string): Promise<SignClip | undefined> {
    const db = await this.open();
    const tx = db.transaction(STORE, "readwrite");
    const store = tx.objectStore(STORE);
    const rec = (await req(store.get(IdbClipCache.key(scope, version, signId)))) as ClipRecord | undefined;
    if (rec && this.now() - rec.lastUsed > TOUCH_INTERVAL_MS) {
      rec.lastUsed = this.now();
      store.put(rec);
    }
    await done(tx);
    return rec?.clip;
  }

  async put(scope: string, version: string, signId: string, clip: SignClip): Promise<void> {
    const db = await this.open();
    const tx = db.transaction(STORE, "readwrite");
    const store = tx.objectStore(STORE);
    const rec: ClipRecord = { key: IdbClipCache.key(scope, version, signId), scope, version, signId, clip, lastUsed: this.now() };
    store.put(rec);
    const total = await req(store.count());
    let excess = total - this.maxEntries;
    if (excess > 0) {
      const cursorReq = store.index("lastUsed").openCursor();
      await new Promise<void>((resolve, reject) => {
        cursorReq.onsuccess = () => {
          const cursor = cursorReq.result;
          if (!cursor || excess <= 0) return resolve();
          if ((cursor.value as ClipRecord).key !== rec.key) {
            cursor.delete();
            excess--;
          }
          cursor.continue();
        };
        cursorReq.onerror = () => reject(cursorReq.error);
      });
    }
    await done(tx);
  }

  async evictOtherVersions(scope: string, keepVersion: string): Promise<number> {
    const db = await this.open();
    const tx = db.transaction(STORE, "readwrite");
    const cursorReq = tx.objectStore(STORE).index("scope").openCursor(IDBKeyRange.only(scope));
    let removed = 0;
    await new Promise<void>((resolve, reject) => {
      cursorReq.onsuccess = () => {
        const cursor = cursorReq.result;
        if (!cursor) return resolve();
        if ((cursor.value as ClipRecord).version !== keepVersion) {
          cursor.delete();
          removed++;
        }
        cursor.continue();
      };
      cursorReq.onerror = () => reject(cursorReq.error);
    });
    await done(tx);
    return removed;
  }

  async count(): Promise<number> {
    const db = await this.open();
    return req(db.transaction(STORE, "readonly").objectStore(STORE).count());
  }

  async clear(): Promise<void> {
    const db = await this.open();
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).clear();
    await done(tx);
  }
}

/** Fallback when IndexedDB is unavailable (tests, private contexts). */
export class NoopClipCache implements PersistentClipCache {
  async get(): Promise<SignClip | undefined> {
    return undefined;
  }
  async put(): Promise<void> {}
  async evictOtherVersions(): Promise<number> {
    return 0;
  }
  async count(): Promise<number> {
    return 0;
  }
  async clear(): Promise<void> {}
}

export function createPersistentClipCache(): PersistentClipCache {
  return typeof indexedDB === "undefined" ? new NoopClipCache() : new IdbClipCache();
}
