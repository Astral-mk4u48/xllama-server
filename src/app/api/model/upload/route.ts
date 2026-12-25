import { NextResponse } from "next/server";
import { buildSampleGgufHeader, parseGgufBuffer } from "@/lib/gguf";
import type { HardwareProfileId } from "@/lib/hardware";
import { createRequestLogger } from "@/lib/logger";
import {
  parseCsvOrJsonlDataset,
  unpackQuantizedBinary,
  validateTrainedModel,
} from "@/lib/ml-engine";
import { checkRateLimit, extractClientIp, rateLimitHeaders } from "@/lib/rate-limit";
import {
  getServerSnapshot,
  recordWarningEvent,
  registerGgufInspection,
  registerTrainedModel,
} from "@/lib/runtime";
import { datasetSchema, hardwareProfileSchema, trainedModelArtifactSchema } from "@/lib/schemas";

const MAX_UPLOAD_BYTES = 4 * 1024 * 1024; // 4 MB cap for web API upload safety

export async function POST(request: Request) {
  const log = createRequestLogger("POST /api/model/upload");
  const rate = checkRateLimit(`upload:${extractClientIp(request)}`);
  if (!rate.allowed) {
    return NextResponse.json(
      { error: "Rate limit exceeded on upload route." },
      { status: 429, headers: rateLimitHeaders(rate) }
    );
  }

  const contentType = request.headers.get("content-type") ?? "";

  try {
    // Support JSON sample GGUF header inspection trigger without requiring a local binary file.
    if (contentType.includes("application/json")) {
      const body = (await request.json()) as {
        action?: string;
        profileId?: string;
        simulatedSizeGb?: number;
        name?: string;
        contextLength?: number;
      };

      if (body.action === "inspect-sample-gguf") {
        const profileParsed = hardwareProfileSchema.safeParse(body.profileId ?? "xbox-series-x");
        const profileId: HardwareProfileId = profileParsed.success
          ? profileParsed.data
          : "xbox-series-x";
        const simulatedBytes = Math.round((body.simulatedSizeGb ?? 2.02) * 1024 ** 3);
        const rawHeader = buildSampleGgufHeader({
          name: body.name ?? "Llama-3.2-3B-Instruct-Q4_K_M",
          contextLength: body.contextLength ?? 8192,
        });
        const gguf = parseGgufBuffer(rawHeader, simulatedBytes, profileId);
        const server = registerGgufInspection(gguf);
        return NextResponse.json(
          { kind: "gguf", gguf, server },
          { status: 200, headers: rateLimitHeaders(rate) }
        );
      }

      return NextResponse.json(
        { error: "Unsupported JSON action. Upload a file via multipart/form-data." },
        { status: 400, headers: rateLimitHeaders(rate) }
      );
    }

    if (!contentType.includes("multipart/form-data")) {
      return NextResponse.json(
        { error: "Expected multipart/form-data file upload or application/json request." },
        { status: 415, headers: rateLimitHeaders(rate) }
      );
    }

    const formData = await request.formData();
    const file = formData.get("file");
    const rawProfile = String(formData.get("profileId") ?? "xbox-series-x");
    const profileParsed = hardwareProfileSchema.safeParse(rawProfile);
    const profileId: HardwareProfileId = profileParsed.success
      ? profileParsed.data
      : "xbox-series-x";

    if (!(file instanceof File)) {
      return NextResponse.json(
        { error: "Missing 'file' field in multipart upload." },
        { status: 400, headers: rateLimitHeaders(rate) }
      );
    }

    if (file.size === 0) {
      return NextResponse.json(
        { error: "Uploaded file is empty (0 bytes)." },
        { status: 400, headers: rateLimitHeaders(rate) }
      );
    }

    if (file.size > MAX_UPLOAD_BYTES && !file.name.toLowerCase().endsWith(".gguf")) {
      return NextResponse.json(
        { error: `File exceeds the 4 MB upload limit (${(file.size / (1024 * 1024)).toFixed(2)} MB).` },
        { status: 413, headers: rateLimitHeaders(rate) }
      );
    }

    const lowerName = file.name.toLowerCase();

    if (lowerName.endsWith(".gguf")) {
      // Read only the first 128 KB header slice so multi-GB GGUF files inspect cleanly.
      const headerSlice = new Uint8Array(await file.slice(0, 131_072).arrayBuffer());
      const gguf = parseGgufBuffer(headerSlice, file.size, profileId);
      const server = registerGgufInspection(gguf);
      log.info({ filename: file.name, version: gguf.version, tensors: gguf.tensorCount }, "GGUF header parsed");
      return NextResponse.json(
        { kind: "gguf", gguf, server },
        { status: 200, headers: rateLimitHeaders(rate) }
      );
    }

    if (lowerName.endsWith(".q8.bin") || lowerName.endsWith(".bin")) {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const model = unpackQuantizedBinary(bytes);
      const validation = validateTrainedModel(model);
      if (!validation.valid) {
        recordWarningEvent("upload.rejected", validation.errors.join(" "));
        return NextResponse.json(
          { error: "Quantized binary failed integrity checks.", validation },
          { status: 422, headers: rateLimitHeaders(rate) }
        );
      }
      const server = registerTrainedModel(model);
      log.info({ modelId: model.modelId, filename: file.name }, "Loaded .q8.bin model");
      return NextResponse.json(
        { kind: "model", model, validation, server },
        { status: 200, headers: rateLimitHeaders(rate) }
      );
    }

    if (lowerName.endsWith(".json")) {
      const text = await file.text();
      let jsonPayload: unknown;
      try {
        jsonPayload = JSON.parse(text);
      } catch {
        return NextResponse.json(
          { error: "File is not valid JSON." },
          { status: 400, headers: rateLimitHeaders(rate) }
        );
      }

      const modelParsed = trainedModelArtifactSchema.safeParse(jsonPayload);
      if (modelParsed.success) {
        const validation = validateTrainedModel(modelParsed.data);
        if (!validation.valid) {
          recordWarningEvent("upload.rejected", validation.errors.join(" "));
          return NextResponse.json(
            {
              error: "Model artifact failed validation (possible weight tampering or checksum mismatch).",
              validation,
            },
            { status: 422, headers: rateLimitHeaders(rate) }
          );
        }
        const server = registerTrainedModel(modelParsed.data);
        return NextResponse.json(
          { kind: "model", model: modelParsed.data, validation, server },
          { status: 200, headers: rateLimitHeaders(rate) }
        );
      }

      const datasetParsed = datasetSchema.safeParse(jsonPayload);
      if (datasetParsed.success) {
        return NextResponse.json(
          { kind: "dataset", dataset: datasetParsed.data, server: getServerSnapshot() },
          { status: 200, headers: rateLimitHeaders(rate) }
        );
      }

      return NextResponse.json(
        {
          error:
            "JSON file matches neither xllama-model/1.0 artifact schema nor dataset schema.",
        },
        { status: 422, headers: rateLimitHeaders(rate) }
      );
    }

    if (lowerName.endsWith(".csv") || lowerName.endsWith(".jsonl") || lowerName.endsWith(".txt")) {
      const text = await file.text();
      const dataset = parseCsvOrJsonlDataset(text, file.name);
      return NextResponse.json(
        { kind: "dataset", dataset, server: getServerSnapshot() },
        { status: 200, headers: rateLimitHeaders(rate) }
      );
    }

    return NextResponse.json(
      {
        error:
          "Unsupported file format. Accepted formats: .xllm.json, .q8.bin, .gguf, .csv, and .jsonl.",
      },
      { status: 415, headers: rateLimitHeaders(rate) }
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : "Failed to parse uploaded file.";
    log.warn({ err: message }, "Upload parsing failed");
    return NextResponse.json(
      { error: message },
      { status: 422, headers: rateLimitHeaders(rate) }
    );
  }
}
