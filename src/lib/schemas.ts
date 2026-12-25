import { z } from "zod";

export const hardwareProfileSchema = z.enum([
  "xbox-series-x",
  "xbox-series-s",
  "local-workstation",
]);

export const quantizationSchema = z.enum(["fp32", "int8", "q4_k_m"]);

export const startServerSchema = z.object({
  profileId: hardwareProfileSchema.default("xbox-series-x"),
  port: z.number().int().min(1024).max(65535).default(11434),
  contextLength: z.number().int().min(512).max(32768).default(4096),
  quantization: quantizationSchema.default("int8"),
});

export const textSampleSchema = z.object({
  text: z.string().min(1).max(2000),
  label: z.string().min(1).max(64),
});

export const imageSampleSchema = z.object({
  pixels: z.array(z.number().min(0).max(255)).length(64),
  label: z.string().min(1).max(64),
  caption: z.string().max(120).optional(),
});

export const datasetSchema = z.object({
  id: z.string().min(1).max(80),
  name: z.string().min(1).max(120),
  description: z.string().max(500).default(""),
  taskType: z.enum(["text-classification", "image-recognition"]),
  textSamples: z.array(textSampleSchema).min(4).max(500).optional(),
  imageSamples: z.array(imageSampleSchema).min(4).max(500).optional(),
});

export const trainRequestSchema = z.object({
  presetId: z.string().min(1).max(80).optional(),
  dataset: datasetSchema.optional(),
  epochs: z.number().int().min(5).max(200).default(60),
  learningRate: z.number().min(0.01).max(5).default(1.2),
  l2Lambda: z.number().min(0).max(0.5).default(0.002),
  quantization: quantizationSchema.default("int8"),
  maxFeatures: z.number().int().min(16).max(512).default(256),
  serverRunning: z.boolean().optional(),
});

export const trainedModelArtifactSchema = z.object({
  schemaVersion: z.literal("xllama-model/1.0"),
  modelId: z.string().min(1),
  name: z.string().min(1),
  taskType: z.enum(["text-classification", "image-recognition"]),
  trainedAt: z.string(),
  classes: z.array(z.string().min(1)).min(2),
  featureDim: z.number().int().positive(),
  vocabulary: z.array(z.string()),
  idf: z.array(z.number()),
  weights: z.array(z.array(z.number())),
  biases: z.array(z.number()),
  quantized: z.object({
    scales: z.array(z.number()),
    data: z.array(z.number().int().min(-128).max(127)),
    rmse: z.number().min(0),
    fp32Bytes: z.number().int().nonnegative(),
    int8Bytes: z.number().int().nonnegative(),
    compressionRatio: z.number().positive(),
  }),
  hyperparameters: z.object({
    epochs: z.number().int(),
    learningRate: z.number(),
    l2Lambda: z.number(),
    quantization: quantizationSchema,
    maxFeatures: z.number().int().optional(),
  }),
  metrics: z.object({
    sampleCount: z.number().int(),
    trainCount: z.number().int(),
    valCount: z.number().int(),
    finalLoss: z.number(),
    trainAccuracy: z.number(),
    valAccuracy: z.number(),
    durationMs: z.number(),
    epochHistory: z.array(
      z.object({
        epoch: z.number().int(),
        trainLoss: z.number(),
        trainAccuracy: z.number(),
        valAccuracy: z.number(),
      })
    ),
    confusionMatrix: z.array(z.array(z.number().int())),
  }),
  checksumSha256: z.string().length(64),
});

export const inferRequestSchema = z.object({
  modelId: z.string().min(1).optional(),
  model: trainedModelArtifactSchema.optional(),
  text: z.string().max(4000).optional(),
  pixels: z.array(z.number().min(0).max(255)).length(64).optional(),
  quantization: quantizationSchema.optional(),
  serverRunning: z.boolean().optional(),
});

export const exportRequestSchema = z.object({
  modelId: z.string().min(1).optional(),
  model: trainedModelArtifactSchema.optional(),
  format: z.enum(["xllm-json", "q8-bin", "xllama-toml"]),
  profileId: hardwareProfileSchema.default("xbox-series-x"),
  port: z.number().int().min(1024).max(65535).default(11434),
  contextLength: z.number().int().min(512).max(32768).default(4096),
  quantization: quantizationSchema.default("int8"),
  serverRunning: z.boolean().optional(),
});
