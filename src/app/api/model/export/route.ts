import { createHash } from "crypto";
import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import {
  generateXllamaToml,
  packQuantizedBinary,
  validateTrainedModel,
} from "@/lib/ml-engine";
import { checkRateLimit, extractClientIp, rateLimitHeaders } from "@/lib/rate-limit";
import {
  getRegisteredModel,
  getServerSnapshot,
  recordExportEvent,
  recordWarningEvent,
  registerTrainedModel,
  startServerRuntime,
} from "@/lib/runtime";
import { exportRequestSchema } from "@/lib/schemas";

export async function POST(request: Request) {
  const log = createRequestLogger("POST /api/model/export");
  const rate = checkRateLimit(`export:${extractClientIp(request)}`);
  if (!rate.allowed) {
    return NextResponse.json(
      { error: "Rate limit exceeded on export route." },
      { status: 429, headers: rateLimitHeaders(rate) }
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Invalid JSON payload." },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const parsed = exportRequestSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: "Invalid export request.", details: parsed.error.flatten().fieldErrors },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const currentServer = getServerSnapshot();
  if (currentServer.status !== "running") {
    if (parsed.data.serverRunning) {
      await startServerRuntime({
        profileId: parsed.data.profileId,
        port: parsed.data.port,
        contextLength: parsed.data.contextLength,
        quantization: parsed.data.quantization,
      });
    } else {
      return NextResponse.json(
        { error: "Server is stopped. Start the server before exporting a trained model." },
        { status: 409, headers: rateLimitHeaders(rate) }
      );
    }
  }

  const model = parsed.data.model ?? getRegisteredModel(parsed.data.modelId);

  if (!model) {
    recordWarningEvent("export.blocked", "Export requested with no trained model loaded.");
    return NextResponse.json(
      { error: "No trained model is available to export. Train or upload a model first." },
      { status: 404, headers: rateLimitHeaders(rate) }
    );
  }

  const validation = validateTrainedModel(model);
  if (!validation.valid) {
    recordWarningEvent("export.invalid", validation.errors.join(" "));
    return NextResponse.json(
      { error: "Export blocked: model failed integrity validation.", validation },
      { status: 422, headers: rateLimitHeaders(rate) }
    );
  }

  if (parsed.data.model && !getRegisteredModel(model.modelId)) {
    registerTrainedModel(model);
  }

  const slug =
    model.name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "") || "xllama-model";

  let filename: string;
  let mimeType: string;
  let encoding: "utf-8" | "base64";
  let content: string;
  let sizeBytes: number;
  let payloadSha256: string;

  if (parsed.data.format === "xllm-json") {
    filename = `${slug}.xllm.json`;
    mimeType = "application/json";
    encoding = "utf-8";
    content = JSON.stringify(model, null, 2);
    const buf = Buffer.from(content, "utf-8");
    sizeBytes = buf.byteLength;
    payloadSha256 = createHash("sha256").update(buf).digest("hex");
  } else if (parsed.data.format === "q8-bin") {
    filename = `${slug}.q8.bin`;
    mimeType = "application/octet-stream";
    encoding = "base64";
    const packed = packQuantizedBinary(model);
    const buf = Buffer.from(packed);
    content = buf.toString("base64");
    sizeBytes = buf.byteLength;
    payloadSha256 = createHash("sha256").update(buf).digest("hex");
  } else {
    filename = `${slug}.xllama.toml`;
    mimeType = "application/toml";
    encoding = "utf-8";
    content = generateXllamaToml({
      model,
      profileId: parsed.data.profileId,
      port: parsed.data.port,
      contextLength: parsed.data.contextLength,
      quantization: parsed.data.quantization,
    });
    const buf = Buffer.from(content, "utf-8");
    sizeBytes = buf.byteLength;
    payloadSha256 = createHash("sha256").update(buf).digest("hex");
  }

  recordExportEvent(model.name, parsed.data.format, sizeBytes);
  log.info({ modelId: model.modelId, format: parsed.data.format, sizeBytes }, "Model exported");

  return NextResponse.json(
    {
      export: {
        filename,
        mimeType,
        encoding,
        format: parsed.data.format,
        sizeBytes,
        payloadSha256,
        modelChecksumSha256: model.checksumSha256,
        exportedAt: new Date().toISOString(),
        content,
      },
      validation,
      server: getServerSnapshot(),
    },
    {
      status: 200,
      headers: {
        ...rateLimitHeaders(rate),
        "X-Model-Checksum": model.checksumSha256,
        "X-Export-Format": parsed.data.format,
      },
    }
  );
}
