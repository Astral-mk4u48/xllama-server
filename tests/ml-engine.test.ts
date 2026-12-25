import { describe, expect, it } from "vitest";
import { buildSampleGgufHeader, parseGgufBuffer } from "@/lib/gguf";
import { estimateMemoryBudget } from "@/lib/hardware";
import {
  generateXllamaToml,
  packQuantizedBinary,
  parseCsvOrJsonlDataset,
  runInference,
  trainModel,
  unpackQuantizedBinary,
  validateTrainedModel,
} from "@/lib/ml-engine";
import { STARTER_PRESETS } from "@/lib/presets";

describe("ML engine, quantization, and GGUF parser", () => {
  it("trains the text classification preset and reaches high validation accuracy", () => {
    const preset = STARTER_PRESETS[0]!;
    const model = trainModel(preset, {
      epochs: 60,
      learningRate: 1.4,
      l2Lambda: 0.002,
      quantization: "int8",
    });

    expect(model.classes).toHaveLength(4);
    expect(model.metrics.valAccuracy).toBeGreaterThanOrEqual(0.75);
    expect(model.quantized.compressionRatio).toBeGreaterThan(2.5);

    const validation = validateTrainedModel(model);
    expect(validation.valid).toBe(true);
    expect(validation.checksumMatches).toBe(true);

    const prediction = runInference(model, {
      text: "dx12 allocator failed out of device memory during kv cache allocation",
    });
    expect(prediction.predictedLabel).toBe("vram-oom");
    expect(prediction.confidence).toBeGreaterThan(0.4);
    expect(prediction.topFeatures.length).toBeGreaterThan(0);
  });

  it("trains the 8x8 image recognition preset and classifies a ring bitmap", () => {
    const visionPreset = STARTER_PRESETS[2]!;
    const model = trainModel(visionPreset, {
      epochs: 70,
      learningRate: 0.9,
      l2Lambda: 0.002,
      quantization: "int8",
    });

    expect(model.taskType).toBe("image-recognition");
    expect(model.featureDim).toBe(64);
    expect(model.metrics.valAccuracy).toBeGreaterThanOrEqual(0.8);

    const inference = runInference(model, {
      pixels: visionPreset.sampleInputPixels,
    });
    expect(inference.predictedLabel).toBe("hollow-ring");
  });

  it("round-trips a trained model cleanly through .q8.bin binary packing", () => {
    const preset = STARTER_PRESETS[1]!;
    const model = trainModel(preset, {
      epochs: 50,
      learningRate: 1.3,
      l2Lambda: 0.002,
      quantization: "int8",
    });

    const binary = packQuantizedBinary(model);
    expect(binary[0]).toBe(0x58); // X
    expect(binary[1]).toBe(0x4c); // L
    expect(binary[2]).toBe(0x4c); // L
    expect(binary[3]).toBe(0x4d); // M

    const unpacked = unpackQuantizedBinary(binary);
    expect(unpacked.modelId).toBe(model.modelId);
    expect(unpacked.classes).toEqual(model.classes);
    expect(unpacked.featureDim).toBe(model.featureDim);
    expect(validateTrainedModel(unpacked).valid).toBe(true);

    const origPred = runInference(model, { text: "write postgres sql query joining invoices" }, "int8");
    const unpackedPred = runInference(
      unpacked,
      { text: "write postgres sql query joining invoices" },
      "int8"
    );
    expect(unpackedPred.predictedLabel).toBe(origPred.predictedLabel);
  });

  it("detects corrupted checksums during validation", () => {
    const preset = STARTER_PRESETS[0]!;
    const model = trainModel(preset, {
      epochs: 20,
      learningRate: 1.0,
      l2Lambda: 0.002,
      quantization: "int8",
    });

    const tampered = { ...model, checksumSha256: "f".repeat(64) };
    const report = validateTrainedModel(tampered);
    expect(report.valid).toBe(false);
    expect(report.checksumMatches).toBe(false);
    expect(report.errors.some((e) => e.includes("checksum"))).toBe(true);
  });

  it("parses CSV and JSONL custom datasets and generates valid TOML config", () => {
    const csv = [
      "text,label",
      "gpu memory allocation failed,oom",
      "tensor buffer out of ram,oom",
      "tcp port closed connection reset,net",
      "socket timeout waiting for client,net",
    ].join("\n");

    const dataset = parseCsvOrJsonlDataset(csv, "custom.csv");
    expect(dataset.textSamples).toHaveLength(4);

    const model = trainModel(dataset, {
      epochs: 20,
      learningRate: 1.0,
      l2Lambda: 0.001,
      quantization: "int8",
    });
    const toml = generateXllamaToml({
      model,
      profileId: "xbox-series-x",
      port: 11434,
      contextLength: 4096,
      quantization: "int8",
    });
    expect(toml).toContain('profile = "xbox-series-x"');
    expect(toml).toContain(`sha256 = "${model.checksumSha256}"`);
  });

  it("parses binary GGUF v3 headers and evaluates Series X vs Series S fit", () => {
    const header = buildSampleGgufHeader({
      name: "Llama-3.2-3B-Instruct-Q4_K_M",
      architecture: "llama",
      contextLength: 8192,
      tensorCount: 254,
    });

    const seriesX = parseGgufBuffer(header, Math.round(9.5 * 1024 ** 3), "xbox-series-x");
    expect(seriesX.version).toBe(3);
    expect(seriesX.architecture).toBe("llama");
    expect(seriesX.consoleCompatibility.fitsMemory).toBe(true);
    expect(seriesX.consoleCompatibility.busTier).toBe("shared-pool");

    const seriesS = parseGgufBuffer(header, Math.round(9.5 * 1024 ** 3), "xbox-series-s");
    expect(seriesS.consoleCompatibility.fitsMemory).toBe(false);
    expect(seriesS.consoleCompatibility.busTier).toBe("exceeds-limit");

    const budget = estimateMemoryBudget({
      profileId: "xbox-series-x",
      weightsBytes: 256_000,
      contextLength: 4096,
      quantization: "int8",
    });
    expect(budget.status).toBe("optimal");
  });
});
