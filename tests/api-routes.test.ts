import { beforeEach, describe, expect, it } from "vitest";
import { GET as healthzGet } from "@/app/api/healthz/route";
import { POST as exportPost } from "@/app/api/model/export/route";
import { POST as inferPost } from "@/app/api/model/infer/route";
import { POST as trainPost } from "@/app/api/model/train/route";
import { POST as uploadPost } from "@/app/api/model/upload/route";
import { POST as startPost } from "@/app/api/server/start/route";
import { POST as stopPost } from "@/app/api/server/stop/route";
import { resetRuntimeForTests } from "@/lib/runtime";

describe("xllama-server API integration pipeline", () => {
  beforeEach(() => {
    resetRuntimeForTests();
  });

  it("serves /api/healthz with 200 ok status", async () => {
    const res = await healthzGet();
    expect(res.status).toBe(200);
    const body = (await res.json()) as { status: string; service: string };
    expect(body.status).toBe("ok");
    expect(body.service).toBe("xllama-server");
  });

  it("blocks training when server is stopped and succeeds after Start Server", async () => {
    const blockedRes = await trainPost(
      new Request("http://localhost/api/model/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ presetId: "xbox-telemetry-triage", epochs: 20 }),
      })
    );
    expect(blockedRes.status).toBe(409);

    const startRes = await startPost(
      new Request("http://localhost/api/server/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          profileId: "xbox-series-x",
          port: 11434,
          contextLength: 4096,
          quantization: "int8",
        }),
      })
    );
    expect(startRes.status).toBe(200);
    const startData = (await startRes.json()) as { server: { status: string; serverId: string } };
    expect(startData.server.status).toBe("running");
    expect(startData.server.serverId).toMatch(/^xllama-/);

    const trainRes = await trainPost(
      new Request("http://localhost/api/model/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          presetId: "xbox-telemetry-triage",
          epochs: 35,
          learningRate: 1.4,
          quantization: "int8",
        }),
      })
    );
    expect(trainRes.status).toBe(200);
    const trainData = (await trainRes.json()) as {
      model: { modelId: string; checksumSha256: string };
      validation: { valid: boolean };
    };
    expect(trainData.validation.valid).toBe(true);

    const inferRes = await inferPost(
      new Request("http://localhost/api/model/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          modelId: trainData.model.modelId,
          text: "hlsl compute shader matmul_q4_k failed to compile invalid register binding",
        }),
      })
    );
    expect(inferRes.status).toBe(200);
    const inferData = (await inferRes.json()) as { inference: { predictedLabel: string } };
    expect(inferData.inference.predictedLabel).toBe("shader-pipeline");

    // Export in all three formats and verify integrity headers
    for (const format of ["xllm-json", "q8-bin", "xllama-toml"] as const) {
      const exportRes = await exportPost(
        new Request("http://localhost/api/model/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            modelId: trainData.model.modelId,
            format,
            profileId: "xbox-series-x",
          }),
        })
      );
      expect(exportRes.status).toBe(200);
      expect(exportRes.headers.get("X-Model-Checksum")).toBe(trainData.model.checksumSha256);
      const exportData = (await exportRes.json()) as {
        export: { filename: string; sizeBytes: number; payloadSha256: string };
      };
      expect(exportData.export.sizeBytes).toBeGreaterThan(0);
      expect(exportData.export.payloadSha256).toHaveLength(64);
    }

    const stopRes = await stopPost();
    expect(stopRes.status).toBe(200);
    const stopData = (await stopRes.json()) as { server: { status: string } };
    expect(stopData.server.status).toBe("stopped");
  });

  it("enforces export edge cases: missing model (404) and tampered checksum (422)", async () => {
    await startPost(
      new Request("http://localhost/api/server/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profileId: "xbox-series-s", port: 11434 }),
      })
    );

    const missingRes = await exportPost(
      new Request("http://localhost/api/model/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: "xllm-json" }),
      })
    );
    expect(missingRes.status).toBe(404);

    const trainRes = await trainPost(
      new Request("http://localhost/api/model/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ presetId: "local-prompt-router", epochs: 25 }),
      })
    );
    const { model } = (await trainRes.json()) as { model: Record<string, unknown> };

    const tamperedRes = await exportPost(
      new Request("http://localhost/api/model/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: { ...model, checksumSha256: "a".repeat(64) },
          format: "xllm-json",
        }),
      })
    );
    expect(tamperedRes.status).toBe(422);
  });

  it("handles sample GGUF header inspection via /api/model/upload", async () => {
    const res = await uploadPost(
      new Request("http://localhost/api/model/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "inspect-sample-gguf",
          profileId: "xbox-series-x",
          simulatedSizeGb: 2.02,
        }),
      })
    );
    expect(res.status).toBe(200);
    const data = (await res.json()) as { kind: string; gguf: { magic: string; version: number } };
    expect(data.kind).toBe("gguf");
    expect(data.gguf.magic).toBe("GGUF");
    expect(data.gguf.version).toBe(3);
  });
});
