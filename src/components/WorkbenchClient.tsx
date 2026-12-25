"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  IconAlertTriangle,
  IconCheck,
  IconCopy,
  IconCpu,
  IconDownload,
  IconFileCode,
  IconKeyboard,
  IconLoader2,
  IconPlayerPlay,
  IconPlayerStop,
  IconServer,
  IconShieldCheck,
  IconTerminal2,
  IconUpload,
} from "@tabler/icons-react";
import type { GgufMetadataSummary } from "@/lib/gguf";
import {
  estimateMemoryBudget,
  type HardwareProfile,
  type HardwareProfileId,
  type QuantizationMode,
} from "@/lib/hardware";
import type {
  DatasetBundle,
  InferenceResult,
  ModelValidationReport,
  TrainedModelArtifact,
} from "@/lib/ml-engine";
import type { ServerStateSnapshot } from "@/lib/runtime";
import { BrandMark } from "./BrandMark";
import { LossCurveChart } from "./LossCurveChart";
import { PixelCanvas } from "./PixelCanvas";
import { ShortcutModal } from "./ShortcutModal";

export interface PresetSummary {
  id: string;
  shortTitle: string;
  name: string;
  description: string;
  taskType: "text-classification" | "image-recognition";
  sampleCount: number;
  defaultEpochs: number;
  defaultLearningRate: number;
  sampleInputText?: string;
  sampleInputPixels?: number[];
  previewRows: Array<{ input: string; label: string }>;
}

interface ExportArtifactReceipt {
  filename: string;
  mimeType: string;
  encoding: "utf-8" | "base64";
  format: "xllm-json" | "q8-bin" | "xllama-toml";
  sizeBytes: number;
  payloadSha256: string;
  modelChecksumSha256: string;
  exportedAt: string;
  content: string;
}

interface WorkbenchClientProps {
  initialServer: ServerStateSnapshot;
  hardwareProfiles: HardwareProfile[];
  presets: PresetSummary[];
}

type ActiveTab = "upload" | "train" | "infer" | "export";

function triggerBrowserDownload(receipt: ExportArtifactReceipt) {
  let blob: Blob;
  if (receipt.encoding === "base64") {
    const binary = atob(receipt.content);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    blob = new Blob([bytes], { type: receipt.mimeType });
  } else {
    blob = new Blob([receipt.content], { type: receipt.mimeType });
  }

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = receipt.filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

export function WorkbenchClient({
  initialServer,
  hardwareProfiles,
  presets,
}: WorkbenchClientProps) {
  const [server, setServer] = useState<ServerStateSnapshot>(initialServer);
  const [profileId, setProfileId] = useState<HardwareProfileId>(initialServer.profileId);
  const [quantization, setQuantization] = useState<QuantizationMode>(initialServer.quantization);
  const [port, setPort] = useState<number>(initialServer.port);
  const [contextLength, setContextLength] = useState<number>(initialServer.contextLength);

  const [activeTab, setActiveTab] = useState<ActiveTab>("upload");
  const [selectedPresetId, setSelectedPresetId] = useState<string>(
    presets[0]?.id ?? "xbox-telemetry-triage"
  );
  const [uploadedDataset, setUploadedDataset] = useState<DatasetBundle | null>(null);
  const [trainedModel, setTrainedModel] = useState<TrainedModelArtifact | null>(null);
  const [modelValidation, setModelValidation] = useState<ModelValidationReport | null>(null);
  const [ggufSummary, setGgufSummary] = useState<GgufMetadataSummary | null>(
    initialServer.ggufInspection
  );

  // Training controls
  const [epochs, setEpochs] = useState<number>(presets[0]?.defaultEpochs ?? 60);
  const [learningRate, setLearningRate] = useState<number>(presets[0]?.defaultLearningRate ?? 1.4);
  const [l2Lambda, setL2Lambda] = useState<number>(0.002);

  // Inference controls
  const [inferText, setInferText] = useState<string>(presets[0]?.sampleInputText ?? "");
  const [inferPixels, setInferPixels] = useState<number[]>(
    presets[2]?.sampleInputPixels ?? new Array<number>(64).fill(0)
  );
  const [inferResult, setInferResult] = useState<InferenceResult | null>(null);
  const [inferHistory, setInferHistory] = useState<
    Array<{ timestamp: string; model: string; inputPreview: string; result: InferenceResult }>
  >([]);

  // Export controls
  const [exportFormat, setExportFormat] = useState<"xllm-json" | "q8-bin" | "xllama-toml">(
    "xllm-json"
  );
  const [exportReceipt, setExportReceipt] = useState<ExportArtifactReceipt | null>(null);
  const [tamperCheckNotice, setTamperCheckNotice] = useState<string | null>(null);

  // UI feedback states
  const [busyAction, setBusyAction] = useState<
    null | "server" | "upload" | "train" | "infer" | "export" | "gguf"
  >(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activePreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) ?? presets[0],
    [presets, selectedPresetId]
  );

  const activeProfile = useMemo(
    () => hardwareProfiles.find((p) => p.id === profileId) ?? hardwareProfiles[0]!,
    [hardwareProfiles, profileId]
  );

  const liveMemoryBudget = useMemo(() => {
    const weightsBytes = trainedModel
      ? quantization === "fp32"
        ? trainedModel.quantized.fp32Bytes
        : trainedModel.quantized.int8Bytes
      : 0;
    return estimateMemoryBudget({
      profileId,
      weightsBytes,
      contextLength,
      quantization,
      externalGgufBytes: ggufSummary?.fileSizeBytes,
    });
  }, [profileId, trainedModel, quantization, contextLength, ggufSummary]);

  const isRunning = server.status === "running";

  const copyToClipboard = useCallback(async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((current) => (current === key ? null : current));
      }, 1800);
    } catch {
      setErrorBanner("Clipboard write was blocked by browser permissions.");
    }
  }, []);

  const selectPreset = useCallback(
    (presetId: string) => {
      const target = presets.find((p) => p.id === presetId);
      if (!target) return;
      setSelectedPresetId(target.id);
      setUploadedDataset(null);
      setEpochs(target.defaultEpochs);
      setLearningRate(target.defaultLearningRate);
      if (target.sampleInputText) {
        setInferText(target.sampleInputText);
      }
      if (target.sampleInputPixels) {
        setInferPixels(target.sampleInputPixels);
      }
      setErrorBanner(null);
      setStatusBanner(`Selected preset "${target.shortTitle}" (${target.sampleCount} samples).`);
    },
    [presets]
  );

  const handleToggleServer = useCallback(async () => {
    setBusyAction("server");
    setErrorBanner(null);
    setStatusBanner(null);

    try {
      if (isRunning) {
        const res = await fetch("/api/server/stop", { method: "POST" });
        const data = (await res.json()) as { server?: ServerStateSnapshot; error?: string };
        if (!res.ok || !data.server) {
          throw new Error(data.error ?? "Failed to stop server.");
        }
        setServer(data.server);
        setStatusBanner("Local AI server stopped cleanly.");
      } else {
        const res = await fetch("/api/server/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ profileId, port, contextLength, quantization }),
        });
        const data = (await res.json()) as { server?: ServerStateSnapshot; error?: string };
        if (!res.ok || !data.server) {
          throw new Error(data.error ?? "Failed to start server.");
        }
        setServer(data.server);
        setStatusBanner(
          `Server ${data.server.serverId} running on port ${data.server.port} (${activeProfile.shortLabel}, ${quantization.toUpperCase()}).`
        );
      }
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Server toggle failed.");
    } finally {
      setBusyAction(null);
    }
  }, [isRunning, profileId, port, contextLength, quantization, activeProfile.shortLabel]);

  const handleFileUpload = useCallback(
    async (file: File) => {
      setBusyAction("upload");
      setErrorBanner(null);
      setStatusBanner(null);

      try {
        const formData = new FormData();
        formData.append("file", file);
        formData.append("profileId", profileId);

        const res = await fetch("/api/model/upload", {
          method: "POST",
          body: formData,
        });
        const data = (await res.json()) as {
          kind?: "model" | "dataset" | "gguf";
          model?: TrainedModelArtifact;
          validation?: ModelValidationReport;
          dataset?: DatasetBundle;
          gguf?: GgufMetadataSummary;
          server?: ServerStateSnapshot;
          error?: string;
        };

        if (!res.ok) {
          throw new Error(data.error ?? "Uploaded file could not be processed.");
        }

        if (data.server) setServer(data.server);

        if (data.kind === "model" && data.model) {
          setTrainedModel(data.model);
          setModelValidation(data.validation ?? null);
          setExportReceipt(null);
          setInferResult(null);
          setActiveTab("infer");
          setStatusBanner(
            `Loaded verified model "${data.model.name}" (${data.model.classes.length} classes). Ready for inference or export.`
          );
        } else if (data.kind === "dataset" && data.dataset) {
          setUploadedDataset(data.dataset);
          setActiveTab("train");
          const rowCount =
            data.dataset.textSamples?.length ?? data.dataset.imageSamples?.length ?? 0;
          setStatusBanner(`Parsed dataset "${data.dataset.name}" (${rowCount} rows). Ready to train.`);
        } else if (data.kind === "gguf" && data.gguf) {
          setGgufSummary(data.gguf);
          setStatusBanner(
            `Parsed GGUF v${data.gguf.version} header "${data.gguf.modelName}" (${data.gguf.tensorCount} tensors).`
          );
        }
      } catch (error) {
        setErrorBanner(error instanceof Error ? error.message : "Upload failed.");
      } finally {
        setBusyAction(null);
        if (fileInputRef.current) fileInputRef.current.value = "";
      }
    },
    [profileId]
  );

  const handleInspectSampleGguf = useCallback(async () => {
    setBusyAction("gguf");
    setErrorBanner(null);
    setStatusBanner(null);

    try {
      const res = await fetch("/api/model/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "inspect-sample-gguf",
          profileId,
          simulatedSizeGb: 2.02,
          name: "Llama-3.2-3B-Instruct-Q4_K_M",
          contextLength,
        }),
      });
      const data = (await res.json()) as {
        gguf?: GgufMetadataSummary;
        server?: ServerStateSnapshot;
        error?: string;
      };
      if (!res.ok || !data.gguf) {
        throw new Error(data.error ?? "GGUF header inspection failed.");
      }
      setGgufSummary(data.gguf);
      if (data.server) setServer(data.server);
      setStatusBanner(
        `Parsed binary GGUF v${data.gguf.version} header (${data.gguf.tensorCount} tensors, ~${data.gguf.consoleCompatibility.estimatedTokensPerSec} tok/s on ${activeProfile.shortLabel}).`
      );
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "GGUF inspection failed.");
    } finally {
      setBusyAction(null);
    }
  }, [profileId, contextLength, activeProfile.shortLabel]);

  const handleTrainModel = useCallback(async () => {
    setBusyAction("train");
    setErrorBanner(null);
    setStatusBanner(null);
    setTamperCheckNotice(null);

    try {
      const res = await fetch("/api/model/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          presetId: uploadedDataset ? undefined : selectedPresetId,
          dataset: uploadedDataset ?? undefined,
          epochs,
          learningRate,
          l2Lambda,
          quantization,
          maxFeatures: 256,
          serverRunning: isRunning,
        }),
      });

      const data = (await res.json()) as {
        model?: TrainedModelArtifact;
        validation?: ModelValidationReport;
        server?: ServerStateSnapshot;
        error?: string;
      };

      if (!res.ok || !data.model) {
        throw new Error(data.error ?? "Model training failed.");
      }

      setTrainedModel(data.model);
      setModelValidation(data.validation ?? null);
      if (data.server) setServer(data.server);
      setExportReceipt(null);
      setInferResult(null);
      setActiveTab("train");
      setStatusBanner(
        `Trained "${data.model.name}" in ${data.model.metrics.durationMs} ms (Val accuracy ${(data.model.metrics.valAccuracy * 100).toFixed(1)}%, Int8 compression ${data.model.quantized.compressionRatio}x).`
      );
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Training failed.");
    } finally {
      setBusyAction(null);
    }
  }, [
    uploadedDataset,
    selectedPresetId,
    epochs,
    learningRate,
    l2Lambda,
    quantization,
    isRunning,
  ]);

  const handleRunInference = useCallback(async () => {
    if (!trainedModel) {
      setErrorBanner("Train a preset or upload a model artifact before running inference.");
      return;
    }

    setBusyAction("infer");
    setErrorBanner(null);
    setStatusBanner(null);

    try {
      const payload =
        trainedModel.taskType === "text-classification"
          ? {
              modelId: trainedModel.modelId,
              model: trainedModel,
              text: inferText,
              quantization,
              serverRunning: isRunning,
            }
          : {
              modelId: trainedModel.modelId,
              model: trainedModel,
              pixels: inferPixels,
              quantization,
              serverRunning: isRunning,
            };

      const res = await fetch("/api/model/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = (await res.json()) as {
        inference?: InferenceResult;
        server?: ServerStateSnapshot;
        error?: string;
      };

      if (!res.ok || !data.inference) {
        throw new Error(data.error ?? "Inference request failed.");
      }

      setInferResult(data.inference);
      if (data.server) setServer(data.server);
      setInferHistory((prev) => [
        {
          timestamp: new Date().toISOString(),
          model: trainedModel.name,
          inputPreview:
            trainedModel.taskType === "text-classification"
              ? inferText.slice(0, 80)
              : `8x8 bitmap (${inferPixels.filter((p) => p > 0.5).length} active px)`,
          result: data.inference!,
        },
        ...prev.slice(0, 19),
      ]);
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Inference failed.");
    } finally {
      setBusyAction(null);
    }
  }, [trainedModel, inferText, inferPixels, quantization, isRunning]);

  const handleExportModel = useCallback(
    async (formatOverride?: "xllm-json" | "q8-bin" | "xllama-toml") => {
      const targetFormat = formatOverride ?? exportFormat;
      setBusyAction("export");
      setErrorBanner(null);
      setStatusBanner(null);
      setTamperCheckNotice(null);

      try {
        const res = await fetch("/api/model/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            modelId: trainedModel?.modelId,
            model: trainedModel ?? undefined,
            format: targetFormat,
            profileId,
            port,
            contextLength,
            quantization,
            serverRunning: isRunning,
          }),
        });

        const data = (await res.json()) as {
          export?: ExportArtifactReceipt;
          validation?: ModelValidationReport;
          server?: ServerStateSnapshot;
          error?: string;
        };

        if (!res.ok || !data.export) {
          throw new Error(data.error ?? "Export validation failed.");
        }

        setExportReceipt(data.export);
        if (data.validation) setModelValidation(data.validation);
        if (data.server) setServer(data.server);
        setActiveTab("export");
        triggerBrowserDownload(data.export);
        setStatusBanner(
          `Exported "${data.export.filename}" (${formatBytes(data.export.sizeBytes)}, SHA-256 verified).`
        );
      } catch (error) {
        setErrorBanner(error instanceof Error ? error.message : "Model export failed.");
      } finally {
        setBusyAction(null);
      }
    },
    [exportFormat, trainedModel, profileId, port, contextLength, quantization, isRunning]
  );

  const handleVerifyTamperGuard = useCallback(async () => {
    if (!trainedModel) return;
    setBusyAction("export");
    setErrorBanner(null);
    setTamperCheckNotice(null);

    try {
      const mutatedModel: TrainedModelArtifact = {
        ...trainedModel,
        checksumSha256: "0".repeat(64),
      };

      const res = await fetch("/api/model/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: mutatedModel,
          format: "xllm-json",
          profileId,
          port,
          contextLength,
          quantization,
          serverRunning: isRunning,
        }),
      });
      const data = (await res.json()) as { error?: string; validation?: ModelValidationReport };
      if (res.status === 422) {
        setTamperCheckNotice(
          `Integrity guard verified (HTTP 422): ${data.validation?.errors[0] ?? data.error}`
        );
      } else {
        setErrorBanner("Expected HTTP 422 from integrity guard check.");
      }
    } catch (error) {
      setErrorBanner(error instanceof Error ? error.message : "Integrity check failed.");
    } finally {
      setBusyAction(null);
    }
  }, [trainedModel, profileId, port, contextLength, quantization, isRunning]);

  const handleDownloadInferenceHistory = useCallback(() => {
    if (inferHistory.length === 0) return;
    const payload = JSON.stringify(
      { exportedAt: new Date().toISOString(), records: inferHistory },
      null,
      2
    );
    const blob = new Blob([payload], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "xllama-inference-results.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }, [inferHistory]);

  // Global keyboard shortcuts (paused automatically inside inputs/textareas/selects).
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const isEditing =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable);

      if (event.key === "Escape") {
        setShortcutsOpen(false);
        setErrorBanner(null);
        return;
      }

      if (isEditing || event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.key === "?") {
        event.preventDefault();
        setShortcutsOpen((prev) => !prev);
      } else if (event.key.toLowerCase() === "s") {
        event.preventDefault();
        void handleToggleServer();
      } else if (event.key.toLowerCase() === "t") {
        event.preventDefault();
        setActiveTab("train");
        void handleTrainModel();
      } else if (event.key.toLowerCase() === "e") {
        event.preventDefault();
        setActiveTab("export");
        void handleExportModel();
      } else if (event.key.toLowerCase() === "g") {
        event.preventDefault();
        setActiveTab("upload");
        void handleInspectSampleGguf();
      } else if (event.key === "1" && presets[0]) {
        event.preventDefault();
        selectPreset(presets[0].id);
      } else if (event.key === "2" && presets[1]) {
        event.preventDefault();
        selectPreset(presets[1].id);
      } else if (event.key === "3" && presets[2]) {
        event.preventDefault();
        selectPreset(presets[2].id);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleToggleServer,
    handleTrainModel,
    handleExportModel,
    handleInspectSampleGguf,
    selectPreset,
    presets,
  ]);

  const curlSnippet = useMemo(() => {
    const origin =
      typeof window !== "undefined" ? window.location.origin : "http://localhost:3000";
    if (trainedModel?.taskType === "image-recognition") {
      return `curl -X POST ${origin}/api/model/infer \\\n  -H "Content-Type: application/json" \\\n  -d '{"modelId":"${trainedModel.modelId}","pixels":[${inferPixels.slice(0, 8).join(",")},...],"quantization":"${quantization}"}'`;
    }
    const safeText = (inferText || "dx12 allocator out of memory").replace(/"/g, '\\"');
    return `curl -X POST ${origin}/api/model/infer \\\n  -H "Content-Type: application/json" \\\n  -d '{"modelId":"${trainedModel?.modelId ?? "xllm_active"}","text":"${safeText}","quantization":"${quantization}"}'`;
  }, [trainedModel, inferText, inferPixels, quantization]);

  const budgetRuntimePct = Math.min(
    100,
    (liveMemoryBudget.runtimeOverheadMb / liveMemoryBudget.usableMemoryMb) * 100
  );
  const budgetKvPct = Math.min(
    100 - budgetRuntimePct,
    (liveMemoryBudget.kvCacheMb / liveMemoryBudget.usableMemoryMb) * 100
  );
  const budgetWeightsPct = Math.min(
    100 - budgetRuntimePct - budgetKvPct,
    (liveMemoryBudget.weightsMb / liveMemoryBudget.usableMemoryMb) * 100
  );
  const optimalMarkerPct = Math.min(
    100,
    (liveMemoryBudget.optimalBusMb / liveMemoryBudget.usableMemoryMb) * 100
  );

  return (
    <div className="flex min-h-[100svh] flex-col bg-canvas text-ink">
      {/* Top Workbench Header */}
      <header className="border-b border-rule bg-surface">
        <div className="mx-auto flex w-full max-w-[1320px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <BrandMark />
            <div className="flex flex-col">
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-[-0.02em] text-ink sm:text-lg">
                  xllama-server
                </h1>
                <span
                  data-testid="server-status-badge"
                  className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-xs font-medium ${
                    isRunning
                      ? "border-accent/30 bg-accent-soft text-accent"
                      : "border-rule bg-well text-ink-muted"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      isRunning ? "bg-accent" : "bg-ink-muted"
                    }`}
                  />
                  {isRunning ? "Running" : "Stopped"}
                </span>
              </div>
              <p className="text-xs text-ink-muted">
                Local AI server workbench for Xbox Series X/S and edge hardware
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="header-hardware-profile">
              Target hardware profile
            </label>
            <select
              id="header-hardware-profile"
              value={profileId}
              onChange={(e) => setProfileId(e.target.value as HardwareProfileId)}
              className="min-h-[40px] rounded-md border border-rule bg-surface px-3 text-sm font-medium text-ink transition-colors duration-150 hover:border-rule-strong"
            >
              {hardwareProfiles.map((profile) => (
                <option key={profile.id} value={profile.id}>
                  {profile.label}
                </option>
              ))}
            </select>

            <label className="sr-only" htmlFor="header-quantization">
              Quantization precision
            </label>
            <select
              id="header-quantization"
              value={quantization}
              onChange={(e) => setQuantization(e.target.value as QuantizationMode)}
              className="min-h-[40px] rounded-md border border-rule bg-surface px-3 font-mono text-xs font-medium text-ink transition-colors duration-150 hover:border-rule-strong"
            >
              <option value="int8">INT8 (Q8_0)</option>
              <option value="fp32">FP32</option>
              <option value="q4_k_m">Q4_K_M</option>
            </select>

            <button
              type="button"
              onClick={() => setShortcutsOpen(true)}
              aria-label="Open keyboard shortcuts"
              title="Keyboard shortcuts (?)"
              className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-rule bg-surface text-ink-secondary transition-colors duration-150 hover:bg-well whitespace-nowrap"
            >
              <IconKeyboard size={18} stroke={1.5} />
            </button>

            <button
              type="button"
              onClick={handleToggleServer}
              disabled={busyAction === "server"}
              className={`inline-flex min-h-[40px] items-center gap-2 rounded-md px-4 text-sm font-semibold transition-colors duration-150 whitespace-nowrap ${
                isRunning
                  ? "border border-rule-strong bg-surface text-ink hover:bg-well"
                  : "bg-accent text-accent-ink hover:bg-accent-hover"
              } disabled:opacity-60`}
            >
              {busyAction === "server" ? (
                <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
              ) : isRunning ? (
                <IconPlayerStop size={16} stroke={1.5} />
              ) : (
                <IconPlayerPlay size={16} stroke={1.5} />
              )}
              {isRunning ? "Stop Server" : "Start Server"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Two-Column Workbench */}
      <main className="mx-auto grid w-full max-w-[1320px] flex-1 grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[minmax(0,1fr)_352px]">
        {/* Left Primary Workspace */}
        <section className="flex min-w-0 flex-col gap-6">
          {/* Focal Element: Hardware Memory Budget Bar */}
          <div className="rounded-xl border border-rule bg-surface p-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-center gap-2">
                <IconCpu size={18} stroke={1.5} className="text-ink-secondary" />
                <h2 className="text-sm font-semibold text-ink">
                  {activeProfile.label} Memory Budget
                </h2>
              </div>
              <div className="font-mono text-xs text-ink-secondary">
                {(liveMemoryBudget.totalAllocatedMb / 1024).toFixed(2)} GB /{" "}
                {activeProfile.usableMemoryGb.toFixed(1)} GB usable ({liveMemoryBudget.utilizationPct}%)
              </div>
            </div>

            <div className="relative mt-3 h-3 w-full overflow-hidden rounded-md bg-well">
              <div className="flex h-full w-full">
                <div
                  style={{ width: `${budgetRuntimePct}%` }}
                  className="h-full bg-ink-muted transition-all duration-200"
                  title={`Runtime overhead: ${liveMemoryBudget.runtimeOverheadMb} MB`}
                />
                <div
                  style={{ width: `${budgetKvPct}%` }}
                  className="h-full bg-ink transition-all duration-200"
                  title={`KV cache: ${liveMemoryBudget.kvCacheMb} MB`}
                />
                <div
                  style={{ width: `${budgetWeightsPct}%` }}
                  className={`h-full transition-all duration-200 ${
                    liveMemoryBudget.status === "exceeds-limit" ? "bg-danger" : "bg-accent"
                  }`}
                  title={`Model weights: ${liveMemoryBudget.weightsMb} MB`}
                />
              </div>
              {optimalMarkerPct < 99 && (
                <div
                  style={{ left: `${optimalMarkerPct}%` }}
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-ink"
                  title={`Fast GDDR6 bus ceiling (${activeProfile.optimalBusMemoryGb} GB)`}
                />
              )}
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-ink-muted">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono">
                <span>OS/Runtime: {liveMemoryBudget.runtimeOverheadMb} MB</span>
                <span>KV Cache ({contextLength}): {liveMemoryBudget.kvCacheMb} MB</span>
                <span>Weights: {liveMemoryBudget.weightsMb} MB</span>
              </div>
              <span
                className={`font-mono font-medium ${
                  liveMemoryBudget.status === "exceeds-limit"
                    ? "text-danger"
                    : liveMemoryBudget.status === "shared-pool"
                      ? "text-warn"
                      : "text-accent"
                }`}
              >
                {liveMemoryBudget.status === "optimal"
                  ? `Optimal bus (${liveMemoryBudget.estimatedBandwidthGbps} GB/s)`
                  : liveMemoryBudget.status === "shared-pool"
                    ? `Shared memory tier (${liveMemoryBudget.estimatedBandwidthGbps} GB/s)`
                    : "Exceeds Dev Mode memory ceiling"}
              </span>
            </div>
          </div>

          {/* Inline Error or Status Feedback */}
          {errorBanner && (
            <div
              role="alert"
              className="animate-shake flex items-start justify-between gap-3 rounded-lg border border-danger/30 bg-danger-soft px-4 py-3 text-sm text-danger"
            >
              <div className="flex items-start gap-2.5">
                <IconAlertTriangle size={18} stroke={1.5} className="mt-0.5 shrink-0" />
                <span>{errorBanner}</span>
              </div>
              <button
                type="button"
                onClick={() => setErrorBanner(null)}
                className="text-xs font-semibold underline whitespace-nowrap"
              >
                Dismiss
              </button>
            </div>
          )}

          {statusBanner && !errorBanner && (
            <div
              role="status"
              className="flex items-center justify-between gap-3 rounded-lg border border-accent/25 bg-accent-soft px-4 py-2.5 text-sm text-ink"
            >
              <div className="flex items-center gap-2">
                <IconCheck size={16} stroke={1.5} className="shrink-0 text-accent" />
                <span>{statusBanner}</span>
              </div>
              <button
                type="button"
                onClick={() => setStatusBanner(null)}
                className="text-xs font-medium text-ink-muted hover:text-ink whitespace-nowrap"
              >
                Close
              </button>
            </div>
          )}

          {/* Pipeline Navigation Tabs */}
          <div className="rounded-xl border border-rule bg-surface">
            <nav
              aria-label="Model pipeline stages"
              className="flex flex-wrap border-b border-rule px-2 pt-2"
            >
              {(
                [
                  { id: "upload", label: "Upload & Presets", ready: true },
                  { id: "train", label: "Train Model", ready: Boolean(trainedModel) },
                  { id: "infer", label: "Run Inference", ready: Boolean(inferResult) },
                  { id: "export", label: "Export Model", ready: Boolean(exportReceipt) },
                ] as const
              ).map((tab) => {
                const selected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => setActiveTab(tab.id)}
                    className={`relative inline-flex min-h-[40px] items-center gap-2 border-b-2 px-4 py-2 text-sm font-medium transition-colors duration-150 whitespace-nowrap ${
                      selected
                        ? "border-accent text-ink"
                        : "border-transparent text-ink-muted hover:text-ink"
                    }`}
                  >
                    <span>{tab.label}</span>
                    {tab.ready && tab.id !== "upload" && (
                      <IconCheck size={14} stroke={1.5} className="text-accent" />
                    )}
                  </button>
                );
              })}
            </nav>

            <div className="p-4 sm:p-6">
              {/* TAB 1: UPLOAD & PRESETS */}
              {activeTab === "upload" && (
                <div className="flex flex-col gap-6">
                  <div>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-ink">
                          Starter Presets (One-Click Training Corpora)
                        </h3>
                        <p className="mt-0.5 text-xs text-ink-muted">
                          Select a domain dataset to inspect samples and train directly on the server.
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setActiveTab("train")}
                        className="min-h-[40px] rounded-md border border-rule bg-surface px-3 text-sm font-medium text-ink transition-colors duration-150 hover:bg-well whitespace-nowrap"
                      >
                        Configure Training
                      </button>
                    </div>

                    <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {presets.map((preset, idx) => {
                        const isSelected = !uploadedDataset && selectedPresetId === preset.id;
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            onClick={() => selectPreset(preset.id)}
                            className={`flex flex-col items-start gap-2 rounded-lg border p-3.5 text-left transition-colors duration-150 ${
                              isSelected
                                ? "border-accent bg-accent-soft/50"
                                : "border-rule bg-surface hover:bg-well/60"
                            }`}
                          >
                            <div className="flex w-full items-center justify-between gap-2">
                              <span className="text-sm font-semibold text-ink">
                                {preset.shortTitle}
                              </span>
                              <kbd className="rounded-sm border border-rule bg-surface px-1.5 py-0.5 font-mono text-[11px] text-ink-muted">
                                {idx + 1}
                              </kbd>
                            </div>
                            <p className="text-xs leading-relaxed text-ink-secondary">
                              {preset.description}
                            </p>
                            <div className="mt-auto flex flex-wrap items-center gap-2 pt-1 font-mono text-[11px] text-ink-muted">
                              <span>
                                {preset.taskType === "text-classification" ? "Text" : "Vision 8x8"}
                              </span>
                              <span>/</span>
                              <span>{preset.sampleCount} samples</span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Active Dataset Preview */}
                  {activePreset && !uploadedDataset && (
                    <div className="rounded-lg border border-rule bg-well/50 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-ink">
                          Sample Preview: {activePreset.name}
                        </span>
                        <span className="font-mono text-xs text-ink-muted">
                          {activePreset.sampleCount} labeled records
                        </span>
                      </div>
                      <div className="mt-2.5 overflow-x-auto">
                        <table className="w-full text-left text-xs">
                          <thead>
                            <tr className="border-b border-rule text-ink-muted">
                              <th className="py-1.5 pr-4 font-medium">Sample Input</th>
                              <th className="py-1.5 font-medium">Label</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-rule/70">
                            {activePreset.previewRows.map((row, idx) => (
                              <tr key={idx}>
                                <td className="py-1.5 pr-4 font-mono text-[11px] text-ink-secondary">
                                  {row.input}
                                </td>
                                <td className="py-1.5 font-mono text-[11px] font-medium text-ink whitespace-nowrap">
                                  {row.label}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {uploadedDataset && (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-accent/30 bg-accent-soft px-4 py-3 text-sm">
                      <div>
                        <span className="font-semibold text-ink">
                          Active Uploaded Dataset: {uploadedDataset.name}
                        </span>
                        <p className="text-xs text-ink-secondary">{uploadedDataset.description}</p>
                      </div>
                      <button
                        type="button"
                        onClick={() => setUploadedDataset(null)}
                        className="min-h-[36px] rounded-md border border-rule bg-surface px-3 text-xs font-medium text-ink hover:bg-well whitespace-nowrap"
                      >
                        Use Preset Instead
                      </button>
                    </div>
                  )}

                  {/* File Upload & GGUF Binary Inspector */}
                  <div className="border-t border-rule pt-5">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div>
                        <h3 className="text-sm font-semibold text-ink">
                          Upload Model, Quantized Pack, GGUF Header, or Dataset
                        </h3>
                        <p className="mt-0.5 text-xs text-ink-muted">
                          Accepts .xllm.json, .q8.bin, .gguf (v2/v3 header slice), .csv, and .jsonl.
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={handleInspectSampleGguf}
                        disabled={busyAction === "gguf"}
                        className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-rule bg-surface px-3.5 text-sm font-medium text-ink transition-colors duration-150 hover:bg-well disabled:opacity-60 whitespace-nowrap"
                      >
                        {busyAction === "gguf" ? (
                          <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
                        ) : (
                          <IconFileCode size={16} stroke={1.5} />
                        )}
                        Inspect Sample GGUF
                      </button>
                    </div>

                    <div
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        const file = e.dataTransfer.files[0];
                        if (file) void handleFileUpload(file);
                      }}
                      className="mt-3 flex flex-col items-start justify-between gap-3 rounded-lg border border-dashed border-rule-strong bg-well/40 p-4 sm:flex-row sm:items-center"
                    >
                      <div className="flex items-center gap-3">
                        <IconUpload size={20} stroke={1.5} className="shrink-0 text-ink-secondary" />
                        <div className="text-xs text-ink-secondary">
                          <span className="font-medium text-ink">Drop a file here</span> or choose
                          from disk. Re-uploading an exported .q8.bin verifies binary round-trip
                          integrity.
                        </div>
                      </div>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".json,.bin,.gguf,.csv,.jsonl,.txt"
                        className="hidden"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (file) void handleFileUpload(file);
                        }}
                      />
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        disabled={busyAction === "upload"}
                        className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-rule-strong bg-surface px-4 text-sm font-medium text-ink transition-colors duration-150 hover:bg-well disabled:opacity-60 whitespace-nowrap"
                      >
                        {busyAction === "upload" ? (
                          <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
                        ) : (
                          <IconUpload size={16} stroke={1.5} />
                        )}
                        Upload File
                      </button>
                    </div>

                    {ggufSummary && (
                      <div className="mt-4 rounded-lg border border-rule bg-well/40 p-4">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-ink">
                            GGUF v{ggufSummary.version} Binary Inspection: {ggufSummary.modelName}
                          </span>
                          <span
                            className={`rounded-md px-2 py-0.5 font-mono text-xs font-medium ${
                              ggufSummary.consoleCompatibility.fitsMemory
                                ? "bg-accent-soft text-accent"
                                : "bg-danger-soft text-danger"
                            }`}
                          >
                            ~{ggufSummary.consoleCompatibility.estimatedTokensPerSec} tok/s
                          </span>
                        </div>
                        <div className="mt-2.5 grid grid-cols-2 gap-3 font-mono text-xs sm:grid-cols-4">
                          <div>
                            <div className="text-[11px] text-ink-muted">Architecture</div>
                            <div className="font-medium text-ink">{ggufSummary.architecture}</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-ink-muted">Tensors</div>
                            <div className="font-medium text-ink">{ggufSummary.tensorCount}</div>
                          </div>
                          <div>
                            <div className="text-[11px] text-ink-muted">Context</div>
                            <div className="font-medium text-ink">
                              {ggufSummary.contextLength ?? "n/a"}
                            </div>
                          </div>
                          <div>
                            <div className="text-[11px] text-ink-muted">Footprint</div>
                            <div className="font-medium text-ink">
                              {formatBytes(ggufSummary.fileSizeBytes)}
                            </div>
                          </div>
                        </div>
                        <p className="mt-2.5 text-xs text-ink-secondary">
                          {ggufSummary.consoleCompatibility.note}
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* TAB 2: TRAIN MODEL */}
              {activeTab === "train" && (
                <div className="flex flex-col gap-6">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-semibold text-ink">
                        Train Softmax Model ({uploadedDataset?.name ?? activePreset?.name})
                      </h3>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        Runs L2-regularized gradient descent with deterministic 80/20 stratified
                        validation and symmetric Int8 quantization.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {trainedModel && (
                        <button
                          type="button"
                          onClick={() => void handleExportModel()}
                          disabled={busyAction === "export"}
                          className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-rule-strong bg-surface px-3.5 text-sm font-medium text-ink transition-colors duration-150 hover:bg-well whitespace-nowrap"
                        >
                          <IconDownload size={16} stroke={1.5} />
                          Export Model
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={handleTrainModel}
                        disabled={busyAction === "train"}
                        className="inline-flex min-h-[40px] items-center gap-2 rounded-md bg-accent px-4 text-sm font-semibold text-accent-ink transition-colors duration-150 hover:bg-accent-hover disabled:opacity-60 whitespace-nowrap"
                      >
                        {busyAction === "train" ? (
                          <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
                        ) : (
                          <IconCpu size={16} stroke={1.5} />
                        )}
                        Train Model
                      </button>
                    </div>
                  </div>

                  {!isRunning && (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-warn/30 bg-warn-soft px-4 py-3 text-xs text-ink">
                      <span>
                        Server is currently stopped. Start the server before running a training job.
                      </span>
                      <button
                        type="button"
                        onClick={handleToggleServer}
                        className="min-h-[36px] rounded-md bg-accent px-3 text-xs font-semibold text-accent-ink hover:bg-accent-hover whitespace-nowrap"
                      >
                        Start Server
                      </button>
                    </div>
                  )}

                  {/* Hyperparameter Controls */}
                  <div className="grid grid-cols-1 gap-4 rounded-lg border border-rule bg-well/40 p-4 sm:grid-cols-3">
                    <div className="flex flex-col gap-1.5">
                      <label htmlFor="param-epochs" className="text-xs font-medium text-ink-secondary">
                        Epochs (5 to 200)
                      </label>
                      <input
                        id="param-epochs"
                        type="number"
                        min={5}
                        max={200}
                        value={epochs}
                        onChange={(e) => setEpochs(Number(e.target.value) || 60)}
                        className="min-h-[40px] rounded-md border border-rule bg-surface px-3 font-mono text-sm text-ink"
                      />
                    </div>
                    <div className="flex flex-col gap-1.5">
                      <label htmlFor="param-lr" className="text-xs font-medium text-ink-secondary">
                        Learning Rate
                      </label>
                      <input
                        id="param-lr"
                        type="number"
                        step={0.1}
                        min={0.05}
                        max={5}
                        value={learningRate}
                        onChange={(e) => setLearningRate(Number(e.target.value) || 1.2)}
                        className="min-h-[40px] rounded-md border border-rule bg-surface px-3 font-mono text-sm text-ink"
                      />
                    </div>
                    <div className="flex flex-col gap-1.5">
                      <label htmlFor="param-l2" className="text-xs font-medium text-ink-secondary">
                        L2 Regularization
                      </label>
                      <input
                        id="param-l2"
                        type="number"
                        step={0.001}
                        min={0}
                        max={0.5}
                        value={l2Lambda}
                        onChange={(e) => setL2Lambda(Number(e.target.value) || 0)}
                        className="min-h-[40px] rounded-md border border-rule bg-surface px-3 font-mono text-sm text-ink"
                      />
                    </div>
                  </div>

                  {/* Training Metrics Output */}
                  {trainedModel ? (
                    <div className="flex flex-col gap-4">
                      <div className="grid grid-cols-2 gap-3 rounded-lg border border-rule bg-well/40 p-4 font-mono sm:grid-cols-4">
                        <div>
                          <div className="text-[11px] text-ink-muted">Val Accuracy</div>
                          <div className="mt-0.5 text-base font-semibold text-accent">
                            {(trainedModel.metrics.valAccuracy * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-ink-muted">Final Loss</div>
                          <div className="mt-0.5 text-base font-semibold text-ink">
                            {trainedModel.metrics.finalLoss.toFixed(4)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-ink-muted">Int8 Compression</div>
                          <div className="mt-0.5 text-base font-semibold text-ink">
                            {trainedModel.quantized.compressionRatio}x
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-ink-muted">Quantization RMSE</div>
                          <div className="mt-0.5 text-base font-semibold text-ink">
                            {trainedModel.quantized.rmse}
                          </div>
                        </div>
                      </div>

                      <LossCurveChart history={trainedModel.metrics.epochHistory} />

                      {/* Confusion Matrix */}
                      <div className="rounded-lg border border-rule bg-surface p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-ink">
                            Validation Confusion Matrix ({trainedModel.metrics.valCount} held-out
                            samples)
                          </span>
                          <span className="font-mono text-[11px] text-ink-muted">
                            Rows = Actual, Columns = Predicted
                          </span>
                        </div>
                        <div className="mt-2.5 overflow-x-auto">
                          <table className="w-full border-collapse text-left font-mono text-xs">
                            <thead>
                              <tr className="border-b border-rule text-ink-muted">
                                <th className="py-1.5 pr-3">Actual</th>
                                {trainedModel.classes.map((cls) => (
                                  <th key={cls} className="px-2 py-1.5">
                                    {cls}
                                  </th>
                                ))}
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-rule/70">
                              {trainedModel.classes.map((rowCls, rIdx) => (
                                <tr key={rowCls}>
                                  <td className="py-1.5 pr-3 font-medium text-ink whitespace-nowrap">
                                    {rowCls}
                                  </td>
                                  {trainedModel.classes.map((colCls, cIdx) => {
                                    const count =
                                      trainedModel.metrics.confusionMatrix[rIdx]?.[cIdx] ?? 0;
                                    const isDiag = rIdx === cIdx;
                                    return (
                                      <td
                                        key={colCls}
                                        className={`px-2 py-1.5 ${
                                          isDiag && count > 0
                                            ? "font-semibold text-accent"
                                            : count > 0
                                              ? "font-semibold text-danger"
                                              : "text-ink-muted"
                                        }`}
                                      >
                                        {count}
                                      </td>
                                    );
                                  })}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="rounded-lg border border-rule bg-well/40 p-6 text-center text-sm text-ink-muted">
                      No model trained in this session yet. Click Train Model to fit weights on the
                      active dataset.
                    </div>
                  )}
                </div>
              )}

              {/* TAB 3: RUN INFERENCE */}
              {activeTab === "infer" && (
                <div className="flex flex-col gap-5">
                  {!trainedModel ? (
                    <div className="flex flex-col items-start gap-3 rounded-lg border border-rule bg-well/40 p-5">
                      <p className="text-sm text-ink-secondary">
                        No trained model is currently loaded on the server. Train a starter preset
                        or upload a verified model artifact first.
                      </p>
                      <button
                        type="button"
                        onClick={() => setActiveTab("train")}
                        className="min-h-[40px] rounded-md bg-accent px-4 text-sm font-semibold text-accent-ink hover:bg-accent-hover whitespace-nowrap"
                      >
                        Go to Train Model
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <h3 className="text-sm font-semibold text-ink">
                            Live Inference: {trainedModel.name}
                          </h3>
                          <p className="mt-0.5 text-xs text-ink-muted">
                            Executes directly against POST /api/model/infer using {quantization.toUpperCase()}{" "}
                            weights.
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={handleRunInference}
                          disabled={busyAction === "infer"}
                          className="inline-flex min-h-[40px] items-center gap-2 rounded-md bg-accent px-4 text-sm font-semibold text-accent-ink transition-colors duration-150 hover:bg-accent-hover disabled:opacity-60 whitespace-nowrap"
                        >
                          {busyAction === "infer" ? (
                            <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
                          ) : (
                            <IconTerminal2 size={16} stroke={1.5} />
                          )}
                          Run Inference
                        </button>
                      </div>

                      {trainedModel.taskType === "text-classification" ? (
                        <div className="flex flex-col gap-1.5">
                          <label htmlFor="infer-text-input" className="text-xs font-medium text-ink-secondary">
                            Input text or log line
                          </label>
                          <textarea
                            id="infer-text-input"
                            rows={3}
                            value={inferText}
                            onChange={(e) => setInferText(e.target.value)}
                            placeholder="Paste a console runtime error or developer prompt..."
                            className="w-full rounded-lg border border-rule bg-surface p-3 font-mono text-xs text-ink"
                          />
                        </div>
                      ) : (
                        <PixelCanvas pixels={inferPixels} onChange={setInferPixels} />
                      )}

                      {inferResult && (
                        <div className="grid grid-cols-1 gap-4 rounded-lg border border-rule bg-well/40 p-4 md:grid-cols-2">
                          <div>
                            <div className="flex items-baseline justify-between gap-2">
                              <span className="text-xs font-semibold text-ink">
                                Predicted Class
                              </span>
                              <span className="font-mono text-xs text-ink-muted">
                                {inferResult.latencyMs} ms ({inferResult.quantizationApplied.toUpperCase()})
                              </span>
                            </div>
                            <div className="mt-1 font-mono text-lg font-bold text-accent">
                              {inferResult.predictedLabel} ({(inferResult.confidence * 100).toFixed(1)}%)
                            </div>

                            <div className="mt-3 flex flex-col gap-2">
                              {inferResult.probabilities.map((item) => (
                                <div key={item.label} className="flex flex-col gap-1">
                                  <div className="flex justify-between font-mono text-xs">
                                    <span className="text-ink">{item.label}</span>
                                    <span className="text-ink-muted">
                                      {(item.probability * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                  <div className="h-2 w-full overflow-hidden rounded-sm bg-rule/70">
                                    <div
                                      style={{ width: `${Math.max(2, item.probability * 100)}%` }}
                                      className={`h-full ${
                                        item.label === inferResult.predictedLabel
                                          ? "bg-accent"
                                          : "bg-ink-muted"
                                      }`}
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>

                          <div>
                            <span className="text-xs font-semibold text-ink">
                              Top Feature Attributions
                            </span>
                            {inferResult.topFeatures.length > 0 ? (
                              <ul className="mt-2 divide-y divide-rule/70 font-mono text-xs">
                                {inferResult.topFeatures.map((feat) => (
                                  <li
                                    key={feat.feature}
                                    className="flex items-center justify-between py-1.5"
                                  >
                                    <span className="text-ink">{feat.feature}</span>
                                    <span
                                      className={
                                        feat.contribution >= 0 ? "text-accent" : "text-danger"
                                      }
                                    >
                                      {feat.contribution >= 0 ? "+" : ""}
                                      {feat.contribution.toFixed(4)}
                                    </span>
                                  </li>
                                ))}
                              </ul>
                            ) : (
                              <p className="mt-2 text-xs text-ink-muted">
                                No matching vocabulary tokens found in the input; prediction fell
                                back to class bias terms.
                              </p>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Live cURL & Results Download */}
                      <div className="rounded-lg border border-rule bg-surface p-3.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-ink">
                            API Request Snippet
                          </span>
                          <div className="flex flex-wrap items-center gap-2">
                            {inferHistory.length > 0 && (
                              <button
                                type="button"
                                onClick={handleDownloadInferenceHistory}
                                className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-3 text-xs font-medium text-ink hover:bg-well whitespace-nowrap"
                              >
                                <IconDownload size={14} stroke={1.5} />
                                Export Results ({inferHistory.length})
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => void copyToClipboard("curl", curlSnippet)}
                              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-3 text-xs font-medium text-ink hover:bg-well whitespace-nowrap"
                            >
                              {copiedKey === "curl" ? (
                                <IconCheck size={14} stroke={1.5} className="text-accent" />
                              ) : (
                                <IconCopy size={14} stroke={1.5} />
                              )}
                              {copiedKey === "curl" ? "Copied" : "Copy cURL"}
                            </button>
                          </div>
                        </div>
                        <pre className="mt-2 overflow-x-auto rounded-md bg-well p-3 font-mono text-[11px] leading-relaxed text-ink-secondary">
                          {curlSnippet}
                        </pre>
                      </div>
                    </>
                  )}
                </div>
              )}

              {/* TAB 4: EXPORT MODEL */}
              {activeTab === "export" && (
                <div className="flex flex-col gap-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h3 className="text-sm font-semibold text-ink">
                        Validate & Export Trained Model
                      </h3>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        Checks tensor shapes, finite weights, and SHA-256 integrity before packaging
                        downloadable output.
                      </p>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      {trainedModel && (
                        <button
                          type="button"
                          onClick={handleVerifyTamperGuard}
                          disabled={busyAction === "export"}
                          className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-rule bg-surface px-3.5 text-sm font-medium text-ink transition-colors duration-150 hover:bg-well disabled:opacity-60 whitespace-nowrap"
                        >
                          <IconShieldCheck size={16} stroke={1.5} />
                          Test Integrity Guard
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => void handleExportModel()}
                        disabled={busyAction === "export"}
                        className="inline-flex min-h-[40px] items-center gap-2 rounded-md bg-accent px-4 text-sm font-semibold text-accent-ink transition-colors duration-150 hover:bg-accent-hover disabled:opacity-60 whitespace-nowrap"
                      >
                        {busyAction === "export" ? (
                          <IconLoader2 size={16} stroke={1.5} className="animate-spin" />
                        ) : (
                          <IconDownload size={16} stroke={1.5} />
                        )}
                        Export Model
                      </button>
                    </div>
                  </div>

                  {/* Format Selector */}
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    {(
                      [
                        {
                          id: "xllm-json",
                          title: "xllama JSON (.xllm.json)",
                          detail: "Full FP32 + Int8 weights, vocabulary, metrics, and SHA-256 digest.",
                        },
                        {
                          id: "q8-bin",
                          title: "Quantized Pack (.q8.bin)",
                          detail: "Compact binary XLLM header + Int8 tensors ready for round-trip upload.",
                        },
                        {
                          id: "xllama-toml",
                          title: "Server Config (.xllama.toml)",
                          detail: "Xbox Dev Mode launch flags, thread count, port, and hardware limits.",
                        },
                      ] as const
                    ).map((fmt) => {
                      const active = exportFormat === fmt.id;
                      return (
                        <button
                          key={fmt.id}
                          type="button"
                          onClick={() => setExportFormat(fmt.id)}
                          className={`flex flex-col items-start gap-1 rounded-lg border p-3.5 text-left transition-colors duration-150 ${
                            active
                              ? "border-accent bg-accent-soft/50"
                              : "border-rule bg-surface hover:bg-well/60"
                          }`}
                        >
                          <span className="font-mono text-xs font-semibold text-ink">
                            {fmt.title}
                          </span>
                          <span className="text-xs text-ink-secondary">{fmt.detail}</span>
                        </button>
                      );
                    })}
                  </div>

                  {tamperCheckNotice && (
                    <div className="flex items-center gap-2 rounded-lg border border-accent/30 bg-accent-soft px-4 py-3 text-xs text-ink">
                      <IconShieldCheck size={16} stroke={1.5} className="shrink-0 text-accent" />
                      <span>{tamperCheckNotice}</span>
                    </div>
                  )}

                  {!trainedModel && (
                    <div className="rounded-lg border border-rule bg-well/40 p-5 text-sm text-ink-secondary">
                      No trained model loaded. Clicking Export Model now will demonstrate the
                      server-side missing-model guard, or head to Train Model first to generate a
                      real artifact.
                    </div>
                  )}

                  {exportReceipt && (
                    <div className="rounded-lg border border-rule bg-well/40 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <IconShieldCheck size={18} stroke={1.5} className="text-accent" />
                          <span className="text-sm font-semibold text-ink">
                            Export Validation Receipt
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => triggerBrowserDownload(exportReceipt)}
                            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-3 text-xs font-medium text-ink hover:bg-well whitespace-nowrap"
                          >
                            <IconDownload size={14} stroke={1.5} />
                            Download Again
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              void copyToClipboard(
                                "export-payload",
                                exportReceipt.encoding === "base64"
                                  ? exportReceipt.payloadSha256
                                  : exportReceipt.content
                              )
                            }
                            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-3 text-xs font-medium text-ink hover:bg-well whitespace-nowrap"
                          >
                            {copiedKey === "export-payload" ? (
                              <IconCheck size={14} stroke={1.5} className="text-accent" />
                            ) : (
                              <IconCopy size={14} stroke={1.5} />
                            )}
                            {copiedKey === "export-payload"
                              ? "Copied"
                              : exportReceipt.encoding === "base64"
                                ? "Copy SHA-256"
                                : "Copy Payload"}
                          </button>
                        </div>
                      </div>

                      <dl className="mt-3 grid grid-cols-1 gap-3 font-mono text-xs sm:grid-cols-2">
                        <div>
                          <dt className="text-[11px] text-ink-muted">Filename</dt>
                          <dd className="font-medium text-ink break-all">
                            {exportReceipt.filename}
                          </dd>
                        </div>
                        <div>
                          <dt className="text-[11px] text-ink-muted">Artifact Size</dt>
                          <dd className="font-medium text-ink">
                            {formatBytes(exportReceipt.sizeBytes)} ({exportReceipt.encoding})
                          </dd>
                        </div>
                        <div className="sm:col-span-2">
                          <dt className="text-[11px] text-ink-muted">Payload SHA-256</dt>
                          <dd className="font-medium text-ink break-all">
                            {exportReceipt.payloadSha256}
                          </dd>
                        </div>
                      </dl>

                      {modelValidation && modelValidation.warnings.length > 0 && (
                        <ul className="mt-3 list-disc pl-5 text-xs text-warn">
                          {modelValidation.warnings.map((w, idx) => (
                            <li key={idx}>{w}</li>
                          ))}
                        </ul>
                      )}

                      <pre className="mt-3 max-h-56 overflow-auto rounded-md border border-rule bg-surface p-3 font-mono text-[11px] leading-relaxed text-ink-secondary">
                        {exportReceipt.encoding === "base64"
                          ? `Binary .q8.bin payload (Base64 preview):\n${exportReceipt.content.slice(0, 320)}...`
                          : exportReceipt.content.slice(0, 1400)}
                      </pre>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Right Secondary Inspector: Runtime Config & Event Log */}
        <aside className="flex min-w-0 flex-col gap-6">
          <div className="rounded-xl border border-rule bg-surface p-4">
            <div className="flex items-center gap-2 border-b border-rule pb-3">
              <IconServer size={18} stroke={1.5} className="text-ink-secondary" />
              <h2 className="text-sm font-semibold text-ink">Runtime Configuration</h2>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-1">
                <label htmlFor="cfg-port" className="text-xs font-medium text-ink-muted">
                  Listen Port
                </label>
                <input
                  id="cfg-port"
                  type="number"
                  min={1024}
                  max={65535}
                  value={port}
                  onChange={(e) => setPort(Number(e.target.value) || 11434)}
                  className="min-h-[40px] rounded-md border border-rule bg-surface px-2.5 font-mono text-xs text-ink"
                />
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor="cfg-ctx" className="text-xs font-medium text-ink-muted">
                  Context Window
                </label>
                <select
                  id="cfg-ctx"
                  value={contextLength}
                  onChange={(e) => setContextLength(Number(e.target.value))}
                  className="min-h-[40px] rounded-md border border-rule bg-surface px-2.5 font-mono text-xs text-ink"
                >
                  <option value={2048}>2048 tokens</option>
                  <option value={4096}>4096 tokens</option>
                  <option value={8192}>8192 tokens</option>
                  <option value={16384}>16384 tokens</option>
                </select>
              </div>
            </div>

            <dl className="mt-4 divide-y divide-rule text-xs">
              <div className="flex items-center justify-between gap-2 py-2">
                <dt className="text-ink-muted">Session ID</dt>
                <dd className="font-mono text-ink">{server.serverId ?? "unassigned"}</dd>
              </div>
              <div className="flex items-center justify-between gap-2 py-2">
                <dt className="text-ink-muted">Compute Spec</dt>
                <dd className="font-mono text-ink text-right">{activeProfile.gpuSpec}</dd>
              </div>
              <div className="flex items-center justify-between gap-2 py-2">
                <dt className="text-ink-muted">Active Model</dt>
                <dd className="truncate font-mono text-ink text-right max-w-[190px]">
                  {trainedModel?.name ?? server.activeModelName ?? "none"}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-2 py-2">
                <dt className="text-ink-muted">Session Requests</dt>
                <dd className="font-mono text-ink">
                  {server.requestCount} ({server.inferenceCount} infer / {server.exportCount} export)
                </dd>
              </div>
            </dl>
          </div>

          {/* Live Runtime Event Log */}
          <div className="flex flex-1 flex-col rounded-xl border border-rule bg-surface p-4">
            <div className="flex items-center justify-between border-b border-rule pb-3">
              <h2 className="text-sm font-semibold text-ink">Server Event Log</h2>
              <span className="font-mono text-[11px] text-ink-muted">
                {server.recentLogs.length} events
              </span>
            </div>

            {server.recentLogs.length === 0 ? (
              <p className="mt-4 text-xs leading-relaxed text-ink-muted">
                No server events recorded yet. Click Start Server or press S to initialize the local
                runtime.
              </p>
            ) : (
              <ul className="mt-3 flex flex-col gap-2.5 font-mono text-[11px]">
                {server.recentLogs.map((entry) => (
                  <li key={entry.id} className="border-b border-rule/70 pb-2 last:border-b-0">
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`font-semibold ${
                          entry.level === "error"
                            ? "text-danger"
                            : entry.level === "warn"
                              ? "text-warn"
                              : "text-accent"
                        }`}
                      >
                        {entry.event}
                      </span>
                      <span className="text-ink-muted">
                        {entry.timestamp.slice(11, 19)}
                      </span>
                    </div>
                    <p className="mt-0.5 break-words text-ink-secondary">{entry.detail}</p>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </aside>
      </main>

      <footer className="border-t border-rule bg-surface">
        <div className="mx-auto flex w-full max-w-[1320px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-ink-muted sm:px-6">
          <span>Built by Pavan (@Astral-mk4u48)</span>
          <div className="flex items-center gap-4 font-mono">
            <a href="/api/healthz" className="underline hover:text-ink">
              /api/healthz
            </a>
            <button
              type="button"
              onClick={() => setShortcutsOpen(true)}
              className="underline hover:text-ink"
            >
              Shortcuts (?)
            </button>
          </div>
        </div>
      </footer>

      <ShortcutModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
    </div>
  );
}
