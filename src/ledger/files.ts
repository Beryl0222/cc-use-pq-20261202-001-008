import { randomUUID } from "node:crypto";
import { closeSync, fsyncSync, linkSync, mkdirSync, openSync, readdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { demand, fields, identifier, WorkbenchError } from "../graph/wire.js";
import { canonical, digest, digestId } from "./digest.js";

export const COLLECTIONS = ["graphs", "inputs", "plans", "runs", "calibrations"] as const;
export type Collection = typeof COLLECTIONS[number];
export const MAX_RECORD_BYTES = 64 * 2 ** 20;

interface Envelope {
  schemaVersion: 1;
  collection: Collection;
  key: string;
  checksum: string;
  value: unknown;
}

function errno(error: unknown, code: string): boolean {
  return error instanceof Error && (error as NodeJS.ErrnoException).code === code;
}

function readEnvelope(raw: string, collection: Collection, key: string): Envelope {
  try {
    const record = fields(JSON.parse(raw), "记录", ["schemaVersion", "collection", "key", "checksum", "value"]);
    demand(record.schemaVersion === 1 && record.collection === collection && record.key === key,
      "CORRUPT", "记录版本或位置与内容不符");
    demand(record.checksum === digest(record.value), "CORRUPT", "记录内容的指纹不一致");
    return record as unknown as Envelope;
  } catch (error) {
    if (error instanceof WorkbenchError && error.code === "CORRUPT") throw error;
    throw new WorkbenchError("CORRUPT", `记录 ${collection}/${key} 无法解码`);
  }
}

function safeKey(collection: Collection, key: string): string {
  if (collection === "graphs") {
    const parts = key.split("/");
    demand(parts.length === 2, "FORMAT", "图键需要图名称与版本");
    return parts.map(part => identifier(part, "图键")).join(".");
  }
  return digestId(key, collection);
}

function syncDirectory(path: string): void {
  const fd = openSync(path, "r");
  try {
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

export class Ledger {
  readonly root: string;

  constructor(root: string) {
    this.root = resolve(root);
    mkdirSync(this.root, { recursive: true, mode: 0o700 });
    for (const name of COLLECTIONS) {
      mkdirSync(join(this.root, name), { recursive: true, mode: 0o700 });
    }
    syncDirectory(this.root);
  }

  private location(collection: Collection, key: string): string {
    return join(this.root, collection, safeKey(collection, key) + ".json");
  }

  graphVersions(id: string): string[] {
    const prefix = identifier(id, "graph.id") + ".";
    return readdirSync(join(this.root, "graphs"), { withFileTypes: true })
      .filter(entry => entry.isFile() && entry.name.startsWith(prefix) && entry.name.endsWith(".json"))
      .map(entry => entry.name.slice(prefix.length, -5))
      .filter(version => /^[A-Za-z][A-Za-z0-9_-]{0,47}$/.test(version))
      .sort();
  }

  checkDirectories(): void {
    try {
      for (const name of COLLECTIONS) {
        demand(statSync(join(this.root, name)).isDirectory(), "STORAGE_UNAVAILABLE", "记录目录配置有误");
      }
    } catch {
      throw new WorkbenchError("STORAGE_UNAVAILABLE", "本地记录目录无法读取");
    }
  }

  get(collection: Collection, key: string): unknown {
    const path = this.location(collection, key);
    try {
      const info = statSync(path);
      demand(info.isFile() && info.size <= MAX_RECORD_BYTES, "CORRUPT", "记录不是受支持的文件");
      const envelope = readEnvelope(readFileSync(path, "utf8"), collection, key);
      if (collection !== "graphs") {
        demand(envelope.checksum === key, "CORRUPT", "内容标识与文件名不一致");
      }
      return envelope.value;
    } catch (error) {
      if (errno(error, "ENOENT")) {
        throw new WorkbenchError("NOT_FOUND", `没有找到 ${collection}/${key}`);
      }
      throw error;
    }
  }

  put<T>(collection: Collection, key: string, value: T): T {
    const path = this.location(collection, key);
    const body = canonical(value);
    const checksum = digest(value);
    demand(collection === "graphs" || key === checksum, "STORE", "保存键与证据指纹不一致");
    const header = canonical({ schemaVersion: 1, collection, key, checksum });
    const payload = header.slice(0, -1) + ',"value":' + body + "}\n";
    demand(Buffer.byteLength(payload) <= MAX_RECORD_BYTES, "RECORD_LIMIT", "记录超过本地持久化上限");
    const directory = join(this.root, collection);
    const temporary = join(directory, "." + randomUUID() + ".tmp");
    const fd = openSync(temporary, "wx", 0o600);
    try {
      try {
        writeFileSync(fd, payload, "utf8");
        fsyncSync(fd);
      } finally {
        closeSync(fd);
      }
      try {
        linkSync(temporary, path);
      } catch (error) {
        if (!errno(error, "EEXIST")) throw error;
        demand(digest(this.get(collection, key)) === checksum,
          "CONFLICT", `已登记的 ${collection}/${key} 内容不同`);
      }
      syncDirectory(directory);
    } finally {
      unlinkSync(temporary);
    }
    return value;
  }

  save<T>(collection: Exclude<Collection, "graphs">, value: T): { id: string; value: T } {
    const id = digest(value);
    return { id, value: this.put(collection, id, value) };
  }
}
