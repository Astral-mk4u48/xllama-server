import { estimateMemoryBudget, type HardwareProfileId, type QuantizationMode } from "./hardware";
import type { GgufMetadataSummary } from "./gguf";
import type { TrainedModelArtifact } from "./ml-engine";
import { logger } from "./logger";

export interface RuntimeLogEntry {
  id: string;
  timestamp: string;
  level: "info" | "warn" | "error";
  event: string;
  detail: string;
}

export interface ServerStateSnapshot {
  status: "stopped" | "running";
  serverId: string | null;
  startedAt: string | null;
  uptimeSeconds: number;
  profileId: HardwareProfileId;
  port: number;
  contextLength: number;
  quantization: QuantizationMode;
  activeModelId: string | null;
  activeModelName: string | null;
  ggufInspection: GgufMetadataSummary | null;
  requestCount: number;
  inferenceCount: number;
  exportCount: number;
  memoryBudget: ReturnType<typeof estimateMemoryBudget>;
  recentLogs: RuntimeLogEntry[];
}

interface InternalRuntimeState {
  status: "stopped" | "running";
  serverId: string | null;
  startedAtMs: number | null;
  profileId: HardwareProfileId;
  port: number;
  contextLength: number;
  quantization: QuantizationMode;
  activeModelId: string | null;
  models: Map<string, TrainedModelArtifact>;
  ggufInspection: GgufMetadataSummary | null;
  requestCount: number;
  inferenceCount: number;
  exportCount: number;
  logs: RuntimeLogEntry[];
  shuttingDown: boolean;
}

const globalForRuntime = globalThis as typeof globalThis & {
  __xllamaRuntime?: InternalRuntimeState;
  __xllamaShutdownHooked?: boolean;
};

function getRuntime(): InternalRuntimeState {
  if (!globalForRuntime.__xllamaRuntime) {
    globalForRuntime.__xllamaRuntime = {
      status: "stopped",
      serverId: null,
      startedAtMs: null,
      profileId: "xbox-series-x",
      port: 11434,
      contextLength: 4096,
      quantization: "int8",
      activeModelId: null,
      models: new Map(),
      ggufInspection: null,
      requestCount: 0,
      inferenceCount: 0,
      exportCount: 0,
      logs: [],
      shuttingDown: false,
    };
  }

  if (!globalForRuntime.__xllamaShutdownHooked && typeof process !== "undefined" && process.on) {
    globalForRuntime.__xllamaShutdownHooked = true;
    const handleShutdown = (signal: string) => {
      const rt = globalForRuntime.__xllamaRuntime;
      if (!rt || rt.shuttingDown) return;
      rt.shuttingDown = true;
      rt.status = "stopped";
      logger.info({ signal, serverId: rt.serverId }, "Gracefully draining xllama runtime state");
    };
    process.on("SIGTERM", () => handleShutdown("SIGTERM"));
    process.on("SIGINT", () => handleShutdown("SIGINT"));
  }

  return globalForRuntime.__xllamaRuntime;
}

function appendLog(
  level: RuntimeLogEntry["level"],
  event: string,
  detail: string
): void {
  const rt = getRuntime();
  rt.logs.unshift({
    id: crypto.randomUUID().slice(0, 8),
    timestamp: new Date().toISOString(),
    level,
    event,
    detail,
  });
  if (rt.logs.length > 40) {
    rt.logs.length = 40;
  }
}

async function mirrorStateToUpstash(snapshot: ServerStateSnapshot): Promise<void> {
  const url = process.env.UPSTASH_REDIS_REST_URL;
  const token = process.env.UPSTASH_REDIS_REST_TOKEN;
  if (!url || !token) return;

  try {
    await fetch(`${url.replace(/\/$/, "")}/set/xllama:runtime:latest`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        status: snapshot.status,
        serverId: snapshot.serverId,
        profileId: snapshot.profileId,
        port: snapshot.port,
        updatedAt: new Date().toISOString(),
      }),
      signal: AbortSignal.timeout(1500),
    });
  } catch (error) {
    logger.warn({ err: error }, "Upstash state mirror failed; continuing with local runtime");
  }
}

export function getServerSnapshot(): ServerStateSnapshot {
  const rt = getRuntime();
  const activeModel = rt.activeModelId ? rt.models.get(rt.activeModelId) ?? null : null;
  const weightsBytes = activeModel
    ? rt.quantization === "fp32"
      ? activeModel.quantized.fp32Bytes
      : activeModel.quantized.int8Bytes
    : 0;

  const memoryBudget = estimateMemoryBudget({
    profileId: rt.profileId,
    weightsBytes,
    contextLength: rt.contextLength,
    quantization: rt.quantization,
    externalGgufBytes: rt.ggufInspection?.fileSizeBytes,
  });

  return {
    status: rt.status,
    serverId: rt.serverId,
    startedAt: rt.startedAtMs ? new Date(rt.startedAtMs).toISOString() : null,
    uptimeSeconds:
      rt.status === "running" && rt.startedAtMs
        ? Math.max(0, Math.floor((Date.now() - rt.startedAtMs) / 1000))
        : 0,
    profileId: rt.profileId,
    port: rt.port,
    contextLength: rt.contextLength,
    quantization: rt.quantization,
    activeModelId: activeModel?.modelId ?? rt.activeModelId,
    activeModelName: activeModel?.name ?? null,
    ggufInspection: rt.ggufInspection,
    requestCount: rt.requestCount,
    inferenceCount: rt.inferenceCount,
    exportCount: rt.exportCount,
    memoryBudget,
    recentLogs: rt.logs.slice(0, 15),
  };
}

export async function startServerRuntime(opts: {
  profileId: HardwareProfileId;
  port: number;
  contextLength: number;
  quantization: QuantizationMode;
}): Promise<ServerStateSnapshot> {
  const rt = getRuntime();
  rt.status = "running";
  rt.serverId = `xllama-${crypto.randomUUID().slice(0, 8)}`;
  rt.startedAtMs = Date.now();
  rt.profileId = opts.profileId;
  rt.port = opts.port;
  rt.contextLength = opts.contextLength;
  rt.quantization = opts.quantization;
  rt.requestCount += 1;

  appendLog(
    "info",
    "server.started",
    `Runtime ${rt.serverId} bound on :${opts.port} (${opts.profileId}, ${opts.quantization.toUpperCase()}, ctx ${opts.contextLength})`
  );

  const snapshot = getServerSnapshot();
  await mirrorStateToUpstash(snapshot);
  return snapshot;
}

export async function stopServerRuntime(): Promise<ServerStateSnapshot> {
  const rt = getRuntime();
  const prevId = rt.serverId;
  rt.status = "stopped";
  rt.startedAtMs = null;
  rt.requestCount += 1;

  appendLog("info", "server.stopped", `Runtime ${prevId ?? "idle"} drained and stopped`);

  const snapshot = getServerSnapshot();
  await mirrorStateToUpstash(snapshot);
  return snapshot;
}

export function registerTrainedModel(model: TrainedModelArtifact): ServerStateSnapshot {
  const rt = getRuntime();
  // Cap retained in-memory models so repeated serverless invocations cannot leak memory.
  if (rt.models.size > 16) {
    const oldestKey = rt.models.keys().next().value;
    if (oldestKey) rt.models.delete(oldestKey);
  }
  rt.models.set(model.modelId, model);
  rt.activeModelId = model.modelId;
  rt.requestCount += 1;

  appendLog(
    "info",
    "model.loaded",
    `Loaded "${model.name}" (${model.classes.length} classes, ${model.featureDim} features, val ${(model.metrics.valAccuracy * 100).toFixed(1)}%)`
  );
  return getServerSnapshot();
}

export function registerGgufInspection(summary: GgufMetadataSummary): ServerStateSnapshot {
  const rt = getRuntime();
  rt.ggufInspection = summary;
  rt.requestCount += 1;
  appendLog(
    summary.consoleCompatibility.fitsMemory ? "info" : "warn",
    "gguf.parsed",
    `Parsed GGUF v${summary.version} "${summary.modelName}" (${summary.tensorCount} tensors, ${summary.consoleCompatibility.busTier})`
  );
  return getServerSnapshot();
}

export function getRegisteredModel(modelId?: string): TrainedModelArtifact | null {
  const rt = getRuntime();
  const id = modelId ?? rt.activeModelId;
  if (!id) return null;
  return rt.models.get(id) ?? null;
}

export function recordInferenceEvent(modelName: string, predicted: string, latencyMs: number): void {
  const rt = getRuntime();
  rt.requestCount += 1;
  rt.inferenceCount += 1;
  appendLog(
    "info",
    "model.infer",
    `Predicted "${predicted}" on "${modelName}" in ${latencyMs.toFixed(2)} ms`
  );
}

export function recordExportEvent(modelName: string, format: string, bytes: number): void {
  const rt = getRuntime();
  rt.requestCount += 1;
  rt.exportCount += 1;
  appendLog(
    "info",
    "model.export",
    `Exported "${modelName}" as ${format} (${bytes} bytes)`
  );
}

export function recordWarningEvent(event: string, detail: string): void {
  const rt = getRuntime();
  rt.requestCount += 1;
  appendLog("warn", event, detail);
}

export function resetRuntimeForTests(): void {
  globalForRuntime.__xllamaRuntime = undefined;
}
