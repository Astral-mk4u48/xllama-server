import { createHash } from "crypto";
import { HARDWARE_PROFILES, type HardwareProfileId, type QuantizationMode } from "./hardware";

export type ModelTaskType = "text-classification" | "image-recognition";

export interface TextSample {
  text: string;
  label: string;
}

export interface ImageSample {
  pixels: number[]; // 64 normalized floats [0..1] for 8x8 grayscale matrix
  label: string;
  caption?: string;
}

export interface DatasetBundle {
  id: string;
  name: string;
  description: string;
  taskType: ModelTaskType;
  textSamples?: TextSample[];
  imageSamples?: ImageSample[];
}

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  trainAccuracy: number;
  valAccuracy: number;
}

export interface TrainingConfig {
  epochs: number;
  learningRate: number;
  l2Lambda: number;
  quantization: QuantizationMode;
  maxFeatures?: number;
}

export interface QuantizedWeights {
  scales: number[];
  data: number[]; // Row-major Int8 values (-127..127), shape [classes.length, featureDim]
  rmse: number;
  fp32Bytes: number;
  int8Bytes: number;
  compressionRatio: number;
}

export interface TrainedModelArtifact {
  schemaVersion: "xllama-model/1.0";
  modelId: string;
  name: string;
  taskType: ModelTaskType;
  trainedAt: string;
  classes: string[];
  featureDim: number;
  vocabulary: string[];
  idf: number[];
  weights: number[][]; // [numClasses][featureDim]
  biases: number[]; // [numClasses]
  quantized: QuantizedWeights;
  hyperparameters: TrainingConfig;
  metrics: {
    sampleCount: number;
    trainCount: number;
    valCount: number;
    finalLoss: number;
    trainAccuracy: number;
    valAccuracy: number;
    durationMs: number;
    epochHistory: EpochMetric[];
    confusionMatrix: number[][];
  };
  checksumSha256: string;
}

export interface InferenceResult {
  predictedLabel: string;
  confidence: number;
  latencyMs: number;
  quantizationApplied: QuantizationMode;
  probabilities: Array<{ label: string; probability: number }>;
  topFeatures: Array<{ feature: string; weight: number; contribution: number }>;
}

export interface ModelValidationReport {
  valid: boolean;
  errors: string[];
  warnings: string[];
  checksumMatches: boolean;
  parameterCount: number;
  fp32Bytes: number;
  int8Bytes: number;
  quantizationRmse: number;
}

const STOPWORDS = new Set([
  "a",
  "an",
  "the",
  "is",
  "are",
  "was",
  "were",
  "to",
  "of",
  "in",
  "on",
  "for",
  "at",
  "by",
  "with",
  "from",
  "as",
  "it",
  "this",
  "that",
  "be",
  "or",
  "and",
]);

export function tokenizeText(raw: string): string[] {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9_./:-]+/g, " ")
    .trim();
  if (!cleaned) return [];

  const unigrams = cleaned
    .split(/\s+/)
    .filter((tok) => tok.length >= 2 && !STOPWORDS.has(tok));

  const tokens: string[] = [...unigrams];
  for (let i = 0; i < unigrams.length - 1; i += 1) {
    const a = unigrams[i];
    const b = unigrams[i + 1];
    if (a && b) {
      tokens.push(`${a}_${b}`);
    }
  }
  return tokens;
}

function buildVocabularyAndIdf(
  texts: string[],
  maxFeatures: number
): { vocabulary: string[]; idf: number[] } {
  const docFreq = new Map<string, number>();
  const totalFreq = new Map<string, number>();

  for (const text of texts) {
    const tokens = tokenizeText(text);
    const seen = new Set<string>();
    for (const token of tokens) {
      totalFreq.set(token, (totalFreq.get(token) ?? 0) + 1);
      if (!seen.has(token)) {
        seen.add(token);
        docFreq.set(token, (docFreq.get(token) ?? 0) + 1);
      }
    }
  }

  const ranked = Array.from(docFreq.entries())
    .sort((a, b) => {
      const freqDiff = (totalFreq.get(b[0]) ?? 0) - (totalFreq.get(a[0]) ?? 0);
      if (freqDiff !== 0) return freqDiff;
      return a[0].localeCompare(b[0]);
    })
    .slice(0, maxFeatures);

  const nDocs = Math.max(1, texts.length);
  const vocabulary = ranked.map(([term]) => term);
  const idf = ranked.map(([, df]) => Number((Math.log((1 + nDocs) / (1 + df)) + 1).toFixed(5)));

  return { vocabulary, idf };
}

export function vectorizeText(text: string, vocabulary: string[], idf: number[]): number[] {
  const dim = vocabulary.length;
  const vec = new Array<number>(dim).fill(0);
  if (dim === 0) return vec;

  const vocabIndex = new Map<string, number>();
  for (let i = 0; i < dim; i += 1) {
    const term = vocabulary[i];
    if (term !== undefined) {
      vocabIndex.set(term, i);
    }
  }

  const tokens = tokenizeText(text);
  if (tokens.length === 0) return vec;

  const counts = new Map<number, number>();
  for (const tok of tokens) {
    const idx = vocabIndex.get(tok);
    if (idx !== undefined) {
      counts.set(idx, (counts.get(idx) ?? 0) + 1);
    }
  }

  let normSq = 0;
  for (const [idx, count] of counts.entries()) {
    const idfVal = idf[idx] ?? 1;
    const tfIdf = (count / tokens.length) * idfVal;
    vec[idx] = tfIdf;
    normSq += tfIdf * tfIdf;
  }

  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (let i = 0; i < dim; i += 1) {
      vec[i] = (vec[i] ?? 0) / norm;
    }
  }

  return vec;
}

export function normalizeImagePixels(pixels: number[]): number[] {
  const out = new Array<number>(64).fill(0);
  for (let i = 0; i < 64; i += 1) {
    const raw = pixels[i] ?? 0;
    const clamped = Number.isFinite(raw) ? Math.max(0, Math.min(1, raw > 1 ? raw / 255 : raw)) : 0;
    out[i] = Number(clamped.toFixed(4));
  }
  return out;
}

function softmax(logits: number[]): number[] {
  if (logits.length === 0) return [];
  let maxLogit = -Infinity;
  for (const l of logits) {
    if (l > maxLogit) maxLogit = l;
  }
  const exps = logits.map((l) => Math.exp(l - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0) || 1;
  return exps.map((v) => v / sum);
}

function deterministicShuffleIndices(length: number, seed = 42): number[] {
  const arr = Array.from({ length }, (_, idx) => idx);
  let state = seed >>> 0;
  for (let i = arr.length - 1; i > 0; i -= 1) {
    state = (1664525 * state + 1013904223) >>> 0;
    const j = state % (i + 1);
    const tmp = arr[i]!;
    arr[i] = arr[j]!;
    arr[j] = tmp;
  }
  return arr;
}

export function quantizeWeightsInt8(weights: number[][]): QuantizedWeights {
  const numClasses = weights.length;
  const featureDim = weights[0]?.length ?? 0;
  const scales: number[] = [];
  const data: number[] = [];
  let sqErrSum = 0;
  let totalWeights = 0;

  for (let c = 0; c < numClasses; c += 1) {
    const row = weights[c] ?? [];
    let maxAbs = 0;
    for (let j = 0; j < featureDim; j += 1) {
      const absVal = Math.abs(row[j] ?? 0);
      if (absVal > maxAbs) maxAbs = absVal;
    }
    const scale = maxAbs > 0 ? maxAbs / 127 : 1 / 127;
    scales.push(Number(scale.toFixed(8)));

    for (let j = 0; j < featureDim; j += 1) {
      const original = row[j] ?? 0;
      const q = Math.max(-127, Math.min(127, Math.round(original / scale)));
      data.push(q);
      const deq = q * scale;
      const diff = original - deq;
      sqErrSum += diff * diff;
      totalWeights += 1;
    }
  }

  const rmse = totalWeights > 0 ? Number(Math.sqrt(sqErrSum / totalWeights).toFixed(6)) : 0;
  const fp32Bytes = totalWeights * 4;
  const int8Bytes = totalWeights + numClasses * 4;
  const compressionRatio = int8Bytes > 0 ? Number((fp32Bytes / int8Bytes).toFixed(2)) : 1;

  return {
    scales,
    data,
    rmse,
    fp32Bytes,
    int8Bytes,
    compressionRatio,
  };
}

export function dequantizeWeightsInt8(
  quantized: QuantizedWeights,
  numClasses: number,
  featureDim: number
): number[][] {
  const weights: number[][] = [];
  for (let c = 0; c < numClasses; c += 1) {
    const scale = quantized.scales[c] ?? 1;
    const row: number[] = [];
    for (let j = 0; j < featureDim; j += 1) {
      const q = quantized.data[c * featureDim + j] ?? 0;
      row.push(Number((q * scale).toFixed(6)));
    }
    weights.push(row);
  }
  return weights;
}

export function computeModelChecksum(
  payload: Omit<TrainedModelArtifact, "checksumSha256">
): string {
  const canonical = JSON.stringify({
    schemaVersion: payload.schemaVersion,
    modelId: payload.modelId,
    taskType: payload.taskType,
    classes: payload.classes,
    featureDim: payload.featureDim,
    vocabulary: payload.vocabulary,
    weights: payload.weights,
    biases: payload.biases,
    quantized: payload.quantized,
  });
  return createHash("sha256").update(canonical).digest("hex");
}

export function trainModel(
  dataset: DatasetBundle,
  config: TrainingConfig
): TrainedModelArtifact {
  const startedAt = performance.now();
  const maxFeatures = Math.max(16, Math.min(512, config.maxFeatures ?? 256));

  let features: number[][] = [];
  let labels: string[] = [];
  let vocabulary: string[] = [];
  let idf: number[] = [];

  if (dataset.taskType === "text-classification") {
    const samples = dataset.textSamples ?? [];
    if (samples.length < 4) {
      throw new Error("Text training requires at least 4 labeled samples.");
    }
    const built = buildVocabularyAndIdf(
      samples.map((s) => s.text),
      maxFeatures
    );
    vocabulary = built.vocabulary;
    idf = built.idf;
    if (vocabulary.length === 0) {
      throw new Error("No valid tokens were extracted from the training samples.");
    }
    features = samples.map((s) => vectorizeText(s.text, vocabulary, idf));
    labels = samples.map((s) => s.label.trim());
  } else {
    const samples = dataset.imageSamples ?? [];
    if (samples.length < 4) {
      throw new Error("Image recognition training requires at least 4 labeled 8x8 samples.");
    }
    vocabulary = Array.from({ length: 64 }, (_, idx) => `px_${Math.floor(idx / 8)}_${idx % 8}`);
    idf = new Array<number>(64).fill(1);
    features = samples.map((s) => normalizeImagePixels(s.pixels));
    labels = samples.map((s) => s.label.trim());
  }

  const classes = Array.from(new Set(labels)).sort();
  if (classes.length < 2) {
    throw new Error("Training requires at least 2 distinct target classes.");
  }

  const classToIndex = new Map<string, number>();
  classes.forEach((label, idx) => classToIndex.set(label, idx));

  const yAll = labels.map((l) => classToIndex.get(l) ?? 0);
  const featureDim = features[0]?.length ?? 0;
  const numClasses = classes.length;

  // Stratified 80/20 split so every class is represented in both train and validation.
  const trainIdx: number[] = [];
  const valIdx: number[] = [];
  const byClass = new Map<number, number[]>();
  yAll.forEach((cls, idx) => {
    const list = byClass.get(cls) ?? [];
    list.push(idx);
    byClass.set(cls, list);
  });

  for (const [, indices] of byClass.entries()) {
    const shuffled = deterministicShuffleIndices(indices.length, 1337).map((pos) => indices[pos]!);
    const valCountForClass = shuffled.length >= 4 ? Math.max(1, Math.floor(shuffled.length * 0.2)) : 1;
    shuffled.forEach((sampleIdx, pos) => {
      if (pos < valCountForClass && shuffled.length > 1) {
        valIdx.push(sampleIdx);
      } else {
        trainIdx.push(sampleIdx);
      }
    });
  }

  const weights: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(featureDim).fill(0)
  );
  const biases = new Array<number>(numClasses).fill(0);

  const epochs = Math.max(5, Math.min(200, Math.round(config.epochs)));
  const lr = Math.max(0.01, Math.min(5, config.learningRate));
  const l2 = Math.max(0, Math.min(0.5, config.l2Lambda));

  const epochHistory: EpochMetric[] = [];

  const predictRow = (x: number[]): { probs: number[]; pred: number } => {
    const logits = new Array<number>(numClasses).fill(0);
    for (let c = 0; c < numClasses; c += 1) {
      const wRow = weights[c]!;
      let sum = biases[c] ?? 0;
      for (let j = 0; j < featureDim; j += 1) {
        sum += (wRow[j] ?? 0) * (x[j] ?? 0);
      }
      logits[c] = sum;
    }
    const probs = softmax(logits);
    let bestClass = 0;
    let bestProb = -1;
    for (let c = 0; c < numClasses; c += 1) {
      const p = probs[c] ?? 0;
      if (p > bestProb) {
        bestProb = p;
        bestClass = c;
      }
    }
    return { probs, pred: bestClass };
  };

  for (let epoch = 1; epoch <= epochs; epoch += 1) {
    const gradW: number[][] = Array.from({ length: numClasses }, () =>
      new Array<number>(featureDim).fill(0)
    );
    const gradB = new Array<number>(numClasses).fill(0);

    let totalLoss = 0;
    let trainCorrect = 0;

    for (const idx of trainIdx) {
      const x = features[idx]!;
      const target = yAll[idx]!;
      const { probs, pred } = predictRow(x);

      if (pred === target) trainCorrect += 1;
      const targetProb = Math.max(1e-9, probs[target] ?? 1e-9);
      totalLoss -= Math.log(targetProb);

      for (let c = 0; c < numClasses; c += 1) {
        const diff = (probs[c] ?? 0) - (c === target ? 1 : 0);
        gradB[c] = (gradB[c] ?? 0) + diff;
        const gRow = gradW[c]!;
        for (let j = 0; j < featureDim; j += 1) {
          const xj = x[j] ?? 0;
          if (xj !== 0) {
            gRow[j] = (gRow[j] ?? 0) + diff * xj;
          }
        }
      }
    }

    const nTrain = Math.max(1, trainIdx.length);
    let regLoss = 0;

    for (let c = 0; c < numClasses; c += 1) {
      const wRow = weights[c]!;
      const gRow = gradW[c]!;
      biases[c] = (biases[c] ?? 0) - lr * ((gradB[c] ?? 0) / nTrain);
      for (let j = 0; j < featureDim; j += 1) {
        const w = wRow[j] ?? 0;
        regLoss += 0.5 * l2 * w * w;
        const grad = (gRow[j] ?? 0) / nTrain + l2 * w;
        wRow[j] = w - lr * grad;
      }
    }

    let valCorrect = 0;
    for (const idx of valIdx) {
      const { pred } = predictRow(features[idx]!);
      if (pred === yAll[idx]) valCorrect += 1;
    }

    const avgLoss = Number((totalLoss / nTrain + regLoss).toFixed(4));
    const trainAcc = Number((trainCorrect / nTrain).toFixed(4));
    const valAcc =
      valIdx.length > 0 ? Number((valCorrect / valIdx.length).toFixed(4)) : trainAcc;

    // Record compact history (every step if <= 25 epochs, else sampled including first and last).
    const stride = epochs > 25 ? Math.ceil(epochs / 25) : 1;
    if (epoch === 1 || epoch === epochs || epoch % stride === 0) {
      epochHistory.push({
        epoch,
        trainLoss: avgLoss,
        trainAccuracy: trainAcc,
        valAccuracy: valAcc,
      });
    }
  }

  const roundedWeights = weights.map((row) => row.map((v) => Number(v.toFixed(6))));
  const roundedBiases = biases.map((v) => Number(v.toFixed(6)));

  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numClasses).fill(0)
  );
  const evalIndices = valIdx.length > 0 ? valIdx : trainIdx;
  for (const idx of evalIndices) {
    const actual = yAll[idx]!;
    const { pred } = predictRow(features[idx]!);
    confusionMatrix[actual]![pred] = (confusionMatrix[actual]![pred] ?? 0) + 1;
  }

  const quantized = quantizeWeightsInt8(roundedWeights);
  const lastEpoch = epochHistory[epochHistory.length - 1];
  const durationMs = Number((performance.now() - startedAt).toFixed(2));

  const baseArtifact: Omit<TrainedModelArtifact, "checksumSha256"> = {
    schemaVersion: "xllama-model/1.0",
    modelId: `xllm_${crypto.randomUUID().slice(0, 8)}`,
    name: dataset.name,
    taskType: dataset.taskType,
    trainedAt: new Date().toISOString(),
    classes,
    featureDim,
    vocabulary,
    idf,
    weights: roundedWeights,
    biases: roundedBiases,
    quantized,
    hyperparameters: {
      epochs,
      learningRate: lr,
      l2Lambda: l2,
      quantization: config.quantization,
      maxFeatures,
    },
    metrics: {
      sampleCount: features.length,
      trainCount: trainIdx.length,
      valCount: valIdx.length,
      finalLoss: lastEpoch?.trainLoss ?? 0,
      trainAccuracy: lastEpoch?.trainAccuracy ?? 0,
      valAccuracy: lastEpoch?.valAccuracy ?? 0,
      durationMs,
      epochHistory,
      confusionMatrix,
    },
  };

  const checksumSha256 = computeModelChecksum(baseArtifact);
  return {
    ...baseArtifact,
    checksumSha256,
  };
}

export function runInference(
  model: TrainedModelArtifact,
  input: { text?: string; pixels?: number[] },
  quantizationOverride?: QuantizationMode
): InferenceResult {
  const startedAt = performance.now();
  const quantization = quantizationOverride ?? model.hyperparameters.quantization;

  const featureVec =
    model.taskType === "text-classification"
      ? vectorizeText(input.text ?? "", model.vocabulary, model.idf)
      : normalizeImagePixels(input.pixels ?? []);

  const activeWeights =
    quantization === "fp32"
      ? model.weights
      : dequantizeWeightsInt8(model.quantized, model.classes.length, model.featureDim);

  const logits = model.classes.map((_, c) => {
    const wRow = activeWeights[c] ?? [];
    let score = model.biases[c] ?? 0;
    for (let j = 0; j < model.featureDim; j += 1) {
      score += (wRow[j] ?? 0) * (featureVec[j] ?? 0);
    }
    return score;
  });

  const probs = softmax(logits);
  const ranked = model.classes
    .map((label, idx) => ({
      label,
      idx,
      probability: Number((probs[idx] ?? 0).toFixed(4)),
    }))
    .sort((a, b) => b.probability - a.probability);

  const winner = ranked[0] ?? { label: model.classes[0] ?? "unknown", idx: 0, probability: 0 };
  const winnerRow = activeWeights[winner.idx] ?? [];

  const contributions: Array<{ feature: string; weight: number; contribution: number }> = [];
  for (let j = 0; j < model.featureDim; j += 1) {
    const xj = featureVec[j] ?? 0;
    if (xj !== 0) {
      const w = winnerRow[j] ?? 0;
      contributions.push({
        feature: model.vocabulary[j] ?? `f_${j}`,
        weight: Number(w.toFixed(4)),
        contribution: Number((w * xj).toFixed(4)),
      });
    }
  }

  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

  return {
    predictedLabel: winner.label,
    confidence: winner.probability,
    latencyMs: Number((performance.now() - startedAt).toFixed(2)),
    quantizationApplied: quantization,
    probabilities: ranked.map(({ label, probability }) => ({ label, probability })),
    topFeatures: contributions.slice(0, 8),
  };
}

export function validateTrainedModel(model: TrainedModelArtifact): ModelValidationReport {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (model.schemaVersion !== "xllama-model/1.0") {
    errors.push(`Unsupported schemaVersion "${String(model.schemaVersion)}".`);
  }
  if (!Array.isArray(model.classes) || model.classes.length < 2) {
    errors.push("Model must define at least 2 target classes.");
  }
  if (!Number.isInteger(model.featureDim) || model.featureDim <= 0) {
    errors.push("Model featureDim must be a positive integer.");
  }
  if (model.weights.length !== model.classes.length) {
    errors.push(
      `Weight matrix row count (${model.weights.length}) does not match class count (${model.classes.length}).`
    );
  }
  if (model.biases.length !== model.classes.length) {
    errors.push(
      `Bias vector length (${model.biases.length}) does not match class count (${model.classes.length}).`
    );
  }

  let hasNonFinite = false;
  let badRowDim = false;
  for (const row of model.weights) {
    if (row.length !== model.featureDim) {
      badRowDim = true;
    }
    for (const val of row) {
      if (!Number.isFinite(val)) {
        hasNonFinite = true;
      }
    }
  }
  for (const b of model.biases) {
    if (!Number.isFinite(b)) hasNonFinite = true;
  }

  if (badRowDim) {
    errors.push("One or more weight rows do not match declared featureDim.");
  }
  if (hasNonFinite) {
    errors.push("Detected NaN or Infinity values inside model weights or biases.");
  }

  const expectedQuantLength = model.classes.length * model.featureDim;
  if (model.quantized.data.length !== expectedQuantLength) {
    errors.push(
      `Quantized Int8 buffer length (${model.quantized.data.length}) does not match expected ${expectedQuantLength}.`
    );
  }

  const { checksumSha256, ...rest } = model;
  const expectedChecksum = computeModelChecksum(rest);
  const checksumMatches = checksumSha256 === expectedChecksum;
  if (!checksumMatches) {
    errors.push("SHA-256 model integrity checksum mismatch.");
  }

  if (model.metrics.valAccuracy < 0.5) {
    warnings.push(
      `Validation accuracy is ${(model.metrics.valAccuracy * 100).toFixed(1)}%. Consider adding samples or training for more epochs.`
    );
  }
  if (model.quantized.rmse > 0.05) {
    warnings.push(
      `Int8 quantization RMSE (${model.quantized.rmse}) is elevated; verify inference accuracy against FP32.`
    );
  }

  const parameterCount = model.classes.length * model.featureDim + model.classes.length;
  return {
    valid: errors.length === 0,
    errors,
    warnings,
    checksumMatches,
    parameterCount,
    fp32Bytes: model.quantized.fp32Bytes,
    int8Bytes: model.quantized.int8Bytes,
    quantizationRmse: model.quantized.rmse,
  };
}

const Q8_MAGIC = [0x58, 0x4c, 0x4c, 0x4d]; // "XLLM"

export function packQuantizedBinary(model: TrainedModelArtifact): Uint8Array {
  const headerMeta = {
    schemaVersion: model.schemaVersion,
    modelId: model.modelId,
    name: model.name,
    taskType: model.taskType,
    trainedAt: model.trainedAt,
    classes: model.classes,
    featureDim: model.featureDim,
    vocabulary: model.vocabulary,
    idf: model.idf,
    biases: model.biases,
    scales: model.quantized.scales,
    rmse: model.quantized.rmse,
    hyperparameters: model.hyperparameters,
    metrics: model.metrics,
  };

  const metaBytes = new TextEncoder().encode(JSON.stringify(headerMeta));
  const weightBytes = new Int8Array(model.quantized.data);
  const totalBytes = 4 + 2 + 4 + metaBytes.byteLength + weightBytes.byteLength;

  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer);

  out[0] = Q8_MAGIC[0]!;
  out[1] = Q8_MAGIC[1]!;
  out[2] = Q8_MAGIC[2]!;
  out[3] = Q8_MAGIC[3]!;
  view.setUint16(4, 1, true); // Binary format v1
  view.setUint32(6, metaBytes.byteLength, true);
  out.set(metaBytes, 10);
  out.set(new Uint8Array(weightBytes.buffer, weightBytes.byteOffset, weightBytes.byteLength), 10 + metaBytes.byteLength);

  return out;
}

export function unpackQuantizedBinary(buffer: Uint8Array): TrainedModelArtifact {
  if (buffer.byteLength < 14) {
    throw new Error("Binary file is too short to be a valid .q8.bin xllama weight pack.");
  }
  if (
    buffer[0] !== Q8_MAGIC[0] ||
    buffer[1] !== Q8_MAGIC[1] ||
    buffer[2] !== Q8_MAGIC[2] ||
    buffer[3] !== Q8_MAGIC[3]
  ) {
    throw new Error("Invalid .q8.bin header magic. Expected ASCII 'XLLM'.");
  }

  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const version = view.getUint16(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported .q8.bin format version ${version}.`);
  }

  const metaLen = view.getUint32(6, true);
  if (10 + metaLen > buffer.byteLength) {
    throw new Error("Corrupted .q8.bin file: metadata length exceeds file bounds.");
  }

  const metaStr = new TextDecoder("utf-8").decode(buffer.subarray(10, 10 + metaLen));
  const meta = JSON.parse(metaStr) as {
    schemaVersion: "xllama-model/1.0";
    modelId: string;
    name: string;
    taskType: ModelTaskType;
    trainedAt: string;
    classes: string[];
    featureDim: number;
    vocabulary: string[];
    idf: number[];
    biases: number[];
    scales: number[];
    rmse: number;
    hyperparameters: TrainingConfig;
    metrics: TrainedModelArtifact["metrics"];
  };

  const expectedWeightBytes = meta.classes.length * meta.featureDim;
  const weightSlice = buffer.subarray(10 + metaLen);
  if (weightSlice.byteLength !== expectedWeightBytes) {
    throw new Error(
      `Weight payload mismatch: expected ${expectedWeightBytes} Int8 bytes, found ${weightSlice.byteLength}.`
    );
  }

  const int8View = new Int8Array(weightSlice.buffer, weightSlice.byteOffset, weightSlice.byteLength);
  const quantizedData = Array.from(int8View);
  const fp32Bytes = expectedWeightBytes * 4;
  const int8Bytes = expectedWeightBytes + meta.classes.length * 4;

  const quantized: QuantizedWeights = {
    scales: meta.scales,
    data: quantizedData,
    rmse: meta.rmse,
    fp32Bytes,
    int8Bytes,
    compressionRatio: int8Bytes > 0 ? Number((fp32Bytes / int8Bytes).toFixed(2)) : 1,
  };

  const weights = dequantizeWeightsInt8(quantized, meta.classes.length, meta.featureDim);

  const baseArtifact: Omit<TrainedModelArtifact, "checksumSha256"> = {
    schemaVersion: "xllama-model/1.0",
    modelId: meta.modelId,
    name: meta.name,
    taskType: meta.taskType,
    trainedAt: meta.trainedAt,
    classes: meta.classes,
    featureDim: meta.featureDim,
    vocabulary: meta.vocabulary,
    idf: meta.idf,
    weights,
    biases: meta.biases,
    quantized,
    hyperparameters: meta.hyperparameters,
    metrics: meta.metrics,
  };

  return {
    ...baseArtifact,
    checksumSha256: computeModelChecksum(baseArtifact),
  };
}

export function parseCsvOrJsonlDataset(
  content: string,
  filename: string
): DatasetBundle {
  const trimmed = content.trim();
  if (!trimmed) {
    throw new Error("Uploaded dataset file is empty.");
  }

  const textSamples: TextSample[] = [];

  if (filename.toLowerCase().endsWith(".jsonl") || trimmed.startsWith("{")) {
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    for (const line of lines) {
      const parsed = JSON.parse(line) as { text?: unknown; label?: unknown };
      if (typeof parsed.text === "string" && typeof parsed.label === "string") {
        textSamples.push({ text: parsed.text.trim(), label: parsed.label.trim() });
      }
    }
  } else {
    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const startIdx =
      lines[0]?.toLowerCase().includes("text") && lines[0]?.toLowerCase().includes("label") ? 1 : 0;

    for (let i = startIdx; i < lines.length; i += 1) {
      const line = lines[i]!;
      const lastComma = line.lastIndexOf(",");
      if (lastComma <= 0) continue;
      const rawText = line.slice(0, lastComma).trim().replace(/^"|"$/g, "");
      const rawLabel = line.slice(lastComma + 1).trim().replace(/^"|"$/g, "");
      if (rawText && rawLabel) {
        textSamples.push({ text: rawText, label: rawLabel });
      }
    }
  }

  if (textSamples.length < 4) {
    throw new Error(
      "Dataset must contain at least 4 valid 'text,label' CSV rows or JSONL objects."
    );
  }

  return {
    id: `upload-${crypto.randomUUID().slice(0, 6)}`,
    name: filename.replace(/\.[^.]+$/, ""),
    description: `Uploaded custom text dataset (${textSamples.length} rows).`,
    taskType: "text-classification",
    textSamples,
  };
}

export function generateXllamaToml(params: {
  model: TrainedModelArtifact;
  profileId: HardwareProfileId;
  port: number;
  contextLength: number;
  quantization: QuantizationMode;
}): string {
  const profile = HARDWARE_PROFILES[params.profileId];
  const slug = params.model.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  return [
    "# xllama-server deployment configuration",
    `# Generated: ${new Date().toISOString()}`,
    `# Target Hardware: ${profile.label}`,
    "",
    "[server]",
    `host = "0.0.0.0"`,
    `port = ${params.port}`,
    `threads = ${profile.defaultThreads}`,
    `context_length = ${params.contextLength}`,
    `cors_origins = ["http://localhost:3000"]`,
    "",
    "[hardware]",
    `profile = "${profile.id}"`,
    `usable_memory_gb = ${profile.usableMemoryGb}`,
    `optimal_bus_gb = ${profile.optimalBusMemoryGb}`,
    `gpu_backend = "${params.profileId.startsWith("xbox") ? "dx12-compute" : "vulkan"}"`,
    "",
    "[model]",
    `id = "${params.model.modelId}"`,
    `name = "${params.model.name}"`,
    `task_type = "${params.model.taskType}"`,
    `artifact_file = "${slug || "model"}.q8.bin"`,
    `quantization = "${params.quantization}"`,
    `classes = [${params.model.classes.map((c) => `"${c}"`).join(", ")}]`,
    `feature_dim = ${params.model.featureDim}`,
    `val_accuracy = ${params.model.metrics.valAccuracy}`,
    `sha256 = "${params.model.checksumSha256}"`,
    "",
    "[launch]",
    `command = "xllama-server --config xllama.toml --model ${slug || "model"}.q8.bin --port ${params.port} --threads ${profile.defaultThreads}"`,
    "",
  ].join("\n");
}
