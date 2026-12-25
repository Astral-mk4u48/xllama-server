import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import { runInference, validateTrainedModel } from "@/lib/ml-engine";
import { checkRateLimit, extractClientIp, rateLimitHeaders } from "@/lib/rate-limit";
import {
  getRegisteredModel,
  getServerSnapshot,
  recordInferenceEvent,
  registerTrainedModel,
  startServerRuntime,
} from "@/lib/runtime";
import { inferRequestSchema } from "@/lib/schemas";

export async function POST(request: Request) {
  const log = createRequestLogger("POST /api/model/infer");
  const rate = checkRateLimit(`infer:${extractClientIp(request)}`);
  if (!rate.allowed) {
    return NextResponse.json(
      { error: "Rate limit exceeded on inference route." },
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

  const parsed = inferRequestSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: "Invalid inference request.", details: parsed.error.flatten().fieldErrors },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const currentServer = getServerSnapshot();
  if (currentServer.status !== "running") {
    if (parsed.data.serverRunning) {
      await startServerRuntime({
        profileId: currentServer.profileId,
        port: currentServer.port,
        contextLength: currentServer.contextLength,
        quantization: parsed.data.quantization ?? currentServer.quantization,
      });
    } else {
      return NextResponse.json(
        { error: "Server is stopped. Start the server before running inference." },
        { status: 409, headers: rateLimitHeaders(rate) }
      );
    }
  }

  const model = parsed.data.model ?? getRegisteredModel(parsed.data.modelId);
  if (parsed.data.model) {
    const check = validateTrainedModel(parsed.data.model);
    if (!check.valid) {
      return NextResponse.json(
        { error: "Attached model artifact failed validation.", validation: check },
        { status: 422, headers: rateLimitHeaders(rate) }
      );
    }
    if (!getRegisteredModel(parsed.data.model.modelId)) {
      registerTrainedModel(parsed.data.model);
    }
  }

  if (!model) {
    return NextResponse.json(
      { error: "No trained model loaded. Train a preset or upload a model artifact first." },
      { status: 404, headers: rateLimitHeaders(rate) }
    );
  }

  if (model.taskType === "text-classification" && (!parsed.data.text || !parsed.data.text.trim())) {
    return NextResponse.json(
      { error: "Enter input text to run text classification inference." },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  if (model.taskType === "image-recognition" && !parsed.data.pixels) {
    return NextResponse.json(
      { error: "Provide an 8x8 pixel array (64 values) for image recognition inference." },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const inference = runInference(
    model,
    { text: parsed.data.text, pixels: parsed.data.pixels },
    parsed.data.quantization
  );

  recordInferenceEvent(model.name, inference.predictedLabel, inference.latencyMs);
  log.info(
    { modelId: model.modelId, predicted: inference.predictedLabel, latencyMs: inference.latencyMs },
    "Inference executed"
  );

  return NextResponse.json(
    { inference, server: getServerSnapshot() },
    { status: 200, headers: rateLimitHeaders(rate) }
  );
}
