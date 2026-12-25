import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import { trainModel, validateTrainedModel } from "@/lib/ml-engine";
import { getPresetById } from "@/lib/presets";
import { checkRateLimit, extractClientIp, rateLimitHeaders } from "@/lib/rate-limit";
import {
  getServerSnapshot,
  registerTrainedModel,
  startServerRuntime,
} from "@/lib/runtime";
import { trainRequestSchema } from "@/lib/schemas";

export async function POST(request: Request) {
  const log = createRequestLogger("POST /api/model/train");
  const rate = checkRateLimit(`train:${extractClientIp(request)}`);
  if (!rate.allowed) {
    return NextResponse.json(
      { error: "Rate limit exceeded on training route." },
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

  const parsed = trainRequestSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: "Invalid training configuration.", details: parsed.error.flatten().fieldErrors },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const currentServer = getServerSnapshot();
  if (currentServer.status !== "running") {
    if (parsed.data.serverRunning) {
      // Recover transparently if a serverless instance cold-started after the user started the server.
      await startServerRuntime({
        profileId: currentServer.profileId,
        port: currentServer.port,
        contextLength: currentServer.contextLength,
        quantization: parsed.data.quantization,
      });
    } else {
      return NextResponse.json(
        { error: "Server is stopped. Click Start Server before training a model." },
        { status: 409, headers: rateLimitHeaders(rate) }
      );
    }
  }

  const dataset =
    parsed.data.dataset ??
    (parsed.data.presetId ? getPresetById(parsed.data.presetId) : undefined);

  if (!dataset) {
    return NextResponse.json(
      { error: "Provide a valid presetId or uploaded dataset before training." },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  try {
    const model = trainModel(dataset, {
      epochs: parsed.data.epochs,
      learningRate: parsed.data.learningRate,
      l2Lambda: parsed.data.l2Lambda,
      quantization: parsed.data.quantization,
      maxFeatures: parsed.data.maxFeatures,
    });
    const validation = validateTrainedModel(model);
    const server = registerTrainedModel(model);

    log.info(
      {
        modelId: model.modelId,
        taskType: model.taskType,
        valAccuracy: model.metrics.valAccuracy,
        durationMs: model.metrics.durationMs,
      },
      "Model training finished"
    );

    return NextResponse.json(
      { model, validation, server },
      { status: 200, headers: rateLimitHeaders(rate) }
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : "Training failed.";
    log.error({ err: message }, "Training run failed");
    return NextResponse.json(
      { error: message },
      { status: 422, headers: rateLimitHeaders(rate) }
    );
  }
}
