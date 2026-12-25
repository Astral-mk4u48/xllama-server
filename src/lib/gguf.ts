import { HARDWARE_PROFILES, type HardwareProfileId } from "./hardware";

export interface GgufMetadataSummary {
  magic: string;
  version: number;
  tensorCount: number;
  metadataKvCount: number;
  architecture: string;
  modelName: string;
  contextLength: number | null;
  embeddingLength: number | null;
  blockCount: number | null;
  fileType: number | null;
  fileSizeBytes: number;
  metadataEntries: Record<string, string | number | boolean>;
  consoleCompatibility: {
    profileId: HardwareProfileId;
    fitsMemory: boolean;
    busTier: "optimal" | "shared-pool" | "exceeds-limit";
    estimatedTokensPerSec: number;
    note: string;
  };
}

const GGUF_MAGIC = 0x46554747; // "GGUF" in little-endian

const GGUF_TYPE = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

class BinaryCursor {
  private view: DataView;
  private bytes: Uint8Array;
  public offset = 0;

  constructor(buffer: Uint8Array) {
    this.bytes = buffer;
    this.view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  }

  remaining(): number {
    return this.bytes.byteLength - this.offset;
  }

  readUint8(): number {
    if (this.remaining() < 1) throw new Error("Unexpected EOF reading uint8");
    const v = this.view.getUint8(this.offset);
    this.offset += 1;
    return v;
  }

  readInt8(): number {
    if (this.remaining() < 1) throw new Error("Unexpected EOF reading int8");
    const v = this.view.getInt8(this.offset);
    this.offset += 1;
    return v;
  }

  readUint16(): number {
    if (this.remaining() < 2) throw new Error("Unexpected EOF reading uint16");
    const v = this.view.getUint16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readInt16(): number {
    if (this.remaining() < 2) throw new Error("Unexpected EOF reading int16");
    const v = this.view.getInt16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readUint32(): number {
    if (this.remaining() < 4) throw new Error("Unexpected EOF reading uint32");
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readInt32(): number {
    if (this.remaining() < 4) throw new Error("Unexpected EOF reading int32");
    const v = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readFloat32(): number {
    if (this.remaining() < 4) throw new Error("Unexpected EOF reading float32");
    const v = this.view.getFloat32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readUint64(): number {
    if (this.remaining() < 8) throw new Error("Unexpected EOF reading uint64");
    const v = this.view.getBigUint64(this.offset, true);
    this.offset += 8;
    return Number(v);
  }

  readInt64(): number {
    if (this.remaining() < 8) throw new Error("Unexpected EOF reading int64");
    const v = this.view.getBigInt64(this.offset, true);
    this.offset += 8;
    return Number(v);
  }

  readFloat64(): number {
    if (this.remaining() < 8) throw new Error("Unexpected EOF reading float64");
    const v = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readString(): string {
    const length = this.readUint64();
    if (length > 65_536 || length > this.remaining()) {
      throw new Error(`GGUF string length ${length} exceeds safe inspection bounds`);
    }
    const slice = this.bytes.subarray(this.offset, this.offset + length);
    this.offset += length;
    return new TextDecoder("utf-8").decode(slice);
  }

  skipValue(typeId: number): string | number | boolean | null {
    switch (typeId) {
      case GGUF_TYPE.UINT8:
        return this.readUint8();
      case GGUF_TYPE.INT8:
        return this.readInt8();
      case GGUF_TYPE.UINT16:
        return this.readUint16();
      case GGUF_TYPE.INT16:
        return this.readInt16();
      case GGUF_TYPE.UINT32:
        return this.readUint32();
      case GGUF_TYPE.INT32:
        return this.readInt32();
      case GGUF_TYPE.FLOAT32:
        return Number(this.readFloat32().toFixed(4));
      case GGUF_TYPE.BOOL:
        return this.readUint8() !== 0;
      case GGUF_TYPE.STRING:
        return this.readString();
      case GGUF_TYPE.UINT64:
        return this.readUint64();
      case GGUF_TYPE.INT64:
        return this.readInt64();
      case GGUF_TYPE.FLOAT64:
        return Number(this.readFloat64().toFixed(4));
      case GGUF_TYPE.ARRAY: {
        const elemType = this.readUint32();
        const count = this.readUint64();
        // Large token arrays can span megabytes; skip safely if beyond buffer slice.
        if (count > 2000) {
          throw new Error("ARRAY_TRUNCATED");
        }
        for (let i = 0; i < count; i += 1) {
          this.skipValue(elemType);
        }
        return `[array(${count})]`;
      }
      default:
        throw new Error(`Unsupported GGUF metadata type id: ${typeId}`);
    }
  }
}

export function parseGgufBuffer(
  buffer: Uint8Array,
  declaredFileSizeBytes: number,
  profileId: HardwareProfileId = "xbox-series-x"
): GgufMetadataSummary {
  if (buffer.byteLength < 24) {
    throw new Error("File is too small to contain a valid 24-byte GGUF header.");
  }

  const cursor = new BinaryCursor(buffer);
  const magic = cursor.readUint32();
  if (magic !== GGUF_MAGIC) {
    throw new Error("Invalid GGUF magic header. Expected ASCII bytes 'GGUF'.");
  }

  const version = cursor.readUint32();
  if (version < 2 || version > 3) {
    throw new Error(`Unsupported GGUF version ${version}. Expected v2 or v3.`);
  }

  const tensorCount = cursor.readUint64();
  const metadataKvCount = cursor.readUint64();
  const metadataEntries: Record<string, string | number | boolean> = {};

  const maxToInspect = Math.min(metadataKvCount, 64);
  for (let i = 0; i < maxToInspect; i += 1) {
    if (cursor.remaining() < 12) break;
    try {
      const key = cursor.readString();
      const valueType = cursor.readUint32();
      const val = cursor.skipValue(valueType);
      if (val !== null) {
        metadataEntries[key] = val;
      }
    } catch {
      // Stop reading metadata gracefully if only the leading file slice was uploaded.
      break;
    }
  }

  const architecture =
    typeof metadataEntries["general.architecture"] === "string"
      ? metadataEntries["general.architecture"]
      : "llama";
  const modelName =
    typeof metadataEntries["general.name"] === "string"
      ? metadataEntries["general.name"]
      : "gguf-model";

  const contextLength =
    typeof metadataEntries[`${architecture}.context_length`] === "number"
      ? (metadataEntries[`${architecture}.context_length`] as number)
      : null;
  const embeddingLength =
    typeof metadataEntries[`${architecture}.embedding_length`] === "number"
      ? (metadataEntries[`${architecture}.embedding_length`] as number)
      : null;
  const blockCount =
    typeof metadataEntries[`${architecture}.block_count`] === "number"
      ? (metadataEntries[`${architecture}.block_count`] as number)
      : null;
  const fileType =
    typeof metadataEntries["general.file_type"] === "number"
      ? (metadataEntries["general.file_type"] as number)
      : null;

  const sizeBytes = Math.max(declaredFileSizeBytes, buffer.byteLength);
  const sizeGb = sizeBytes / (1024 ** 3);
  const profile = HARDWARE_PROFILES[profileId];

  // Reserve ~0.8 GB for OS/runtime + KV cache overhead when evaluating console fit.
  const requiredGb = sizeGb + 0.8;
  let busTier: "optimal" | "shared-pool" | "exceeds-limit" = "optimal";
  let effectiveBandwidth = profile.optimalBandwidthGbps;
  let note = `Fits inside ${profile.shortLabel} fast GDDR6 bus (${profile.optimalBusMemoryGb} GB).`;

  if (requiredGb > profile.usableMemoryGb) {
    busTier = "exceeds-limit";
    effectiveBandwidth = profile.standardBandwidthGbps;
    note = `Exceeds ${profile.shortLabel} usable Dev Mode memory (${profile.usableMemoryGb} GB). Use Q4_K_M quantization or offload layers.`;
  } else if (requiredGb > profile.optimalBusMemoryGb) {
    busTier = "shared-pool";
    effectiveBandwidth = profile.standardBandwidthGbps;
    note = `Spills into ${profile.shortLabel} slower shared memory pool (${profile.standardBandwidthGbps} GB/s).`;
  }

  // Memory-bandwidth bound autoregressive decode rate approximation (~70% effective bus efficiency).
  const effectiveModelGb = Math.max(0.05, sizeGb);
  const estimatedTokensPerSec = Number(
    Math.min(480, (effectiveBandwidth * 0.7) / effectiveModelGb).toFixed(1)
  );

  return {
    magic: "GGUF",
    version,
    tensorCount,
    metadataKvCount,
    architecture,
    modelName,
    contextLength,
    embeddingLength,
    blockCount,
    fileType,
    fileSizeBytes: sizeBytes,
    metadataEntries,
    consoleCompatibility: {
      profileId,
      fitsMemory: busTier !== "exceeds-limit",
      busTier,
      estimatedTokensPerSec,
      note,
    },
  };
}

export function buildSampleGgufHeader(opts?: {
  name?: string;
  architecture?: string;
  contextLength?: number;
  embeddingLength?: number;
  blockCount?: number;
  tensorCount?: number;
}): Uint8Array {
  const name = opts?.name ?? "Llama-3.2-3B-Instruct-Q4_K_M";
  const arch = opts?.architecture ?? "llama";
  const ctx = opts?.contextLength ?? 8192;
  const embd = opts?.embeddingLength ?? 3072;
  const blocks = opts?.blockCount ?? 28;
  const tensorCount = opts?.tensorCount ?? 254;

  const encoder = new TextEncoder();
  const chunks: Uint8Array[] = [];

  const pushUint32 = (v: number) => {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v, true);
    chunks.push(b);
  };
  const pushUint64 = (v: number) => {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    chunks.push(b);
  };
  const pushString = (s: string) => {
    const encoded = encoder.encode(s);
    pushUint64(encoded.byteLength);
    chunks.push(encoded);
  };

  pushUint32(GGUF_MAGIC);
  pushUint32(3); // GGUF v3
  pushUint64(tensorCount);
  pushUint64(5); // 5 metadata entries

  pushString("general.architecture");
  pushUint32(GGUF_TYPE.STRING);
  pushString(arch);

  pushString("general.name");
  pushUint32(GGUF_TYPE.STRING);
  pushString(name);

  pushString(`${arch}.context_length`);
  pushUint32(GGUF_TYPE.UINT32);
  pushUint32(ctx);

  pushString(`${arch}.embedding_length`);
  pushUint32(GGUF_TYPE.UINT32);
  pushUint32(embd);

  pushString(`${arch}.block_count`);
  pushUint32(GGUF_TYPE.UINT32);
  pushUint32(blocks);

  const totalLen = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(totalLen);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}
