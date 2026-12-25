export type HardwareProfileId = "xbox-series-x" | "xbox-series-s" | "local-workstation";
export type QuantizationMode = "fp32" | "int8" | "q4_k_m";

export interface HardwareProfile {
  id: HardwareProfileId;
  label: string;
  shortLabel: string;
  totalMemoryGb: number;
  usableMemoryGb: number;
  optimalBusMemoryGb: number;
  optimalBandwidthGbps: number;
  standardBandwidthGbps: number;
  cpuSpec: string;
  gpuSpec: string;
  defaultThreads: number;
}

export const HARDWARE_PROFILES: Record<HardwareProfileId, HardwareProfile> = {
  "xbox-series-x": {
    id: "xbox-series-x",
    label: "Xbox Series X (Dev Mode)",
    shortLabel: "Series X",
    totalMemoryGb: 16,
    usableMemoryGb: 13.5,
    optimalBusMemoryGb: 10.0,
    optimalBandwidthGbps: 560,
    standardBandwidthGbps: 336,
    cpuSpec: "8x Zen 2 @ 3.8 GHz",
    gpuSpec: "52 CU RDNA 2 @ 1.825 GHz",
    defaultThreads: 6,
  },
  "xbox-series-s": {
    id: "xbox-series-s",
    label: "Xbox Series S (Dev Mode)",
    shortLabel: "Series S",
    totalMemoryGb: 10,
    usableMemoryGb: 8.0,
    optimalBusMemoryGb: 8.0,
    optimalBandwidthGbps: 224,
    standardBandwidthGbps: 56,
    cpuSpec: "8x Zen 2 @ 3.6 GHz",
    gpuSpec: "20 CU RDNA 2 @ 1.565 GHz",
    defaultThreads: 6,
  },
  "local-workstation": {
    id: "local-workstation",
    label: "Local Workstation (32 GB Unified)",
    shortLabel: "Workstation",
    totalMemoryGb: 32,
    usableMemoryGb: 26.0,
    optimalBusMemoryGb: 24.0,
    optimalBandwidthGbps: 400,
    standardBandwidthGbps: 400,
    cpuSpec: "12-Core Host CPU",
    gpuSpec: "Unified Compute Pool",
    defaultThreads: 8,
  },
};

export interface MemoryBudgetEstimate {
  profileId: HardwareProfileId;
  usableMemoryMb: number;
  optimalBusMb: number;
  runtimeOverheadMb: number;
  kvCacheMb: number;
  weightsMb: number;
  totalAllocatedMb: number;
  headroomMb: number;
  utilizationPct: number;
  status: "optimal" | "shared-pool" | "exceeds-limit";
  estimatedBandwidthGbps: number;
}

export function estimateMemoryBudget(params: {
  profileId: HardwareProfileId;
  weightsBytes: number;
  contextLength: number;
  quantization: QuantizationMode;
  externalGgufBytes?: number;
}): MemoryBudgetEstimate {
  const profile = HARDWARE_PROFILES[params.profileId];
  const usableMemoryMb = Math.round(profile.usableMemoryGb * 1024);
  const optimalBusMb = Math.round(profile.optimalBusMemoryGb * 1024);

  // UWP Dev Mode runtime and Vulkan/DX12 compute buffers reserve roughly 420 MB.
  const runtimeOverheadMb = params.profileId === "local-workstation" ? 512 : 420;
  const kvBytesPerToken = params.quantization === "fp32" ? 512 * 1024 : params.quantization === "int8" ? 192 * 1024 : 128 * 1024;
  const kvCacheMb = Number(((params.contextLength * kvBytesPerToken) / (1024 * 1024)).toFixed(1));

  const rawBytes = params.externalGgufBytes && params.externalGgufBytes > 0 ? params.externalGgufBytes : params.weightsBytes;
  const weightsMb = Number((rawBytes / (1024 * 1024)).toFixed(3));
  const totalAllocatedMb = Number((runtimeOverheadMb + kvCacheMb + weightsMb).toFixed(2));
  const headroomMb = Number((usableMemoryMb - totalAllocatedMb).toFixed(2));
  const utilizationPct = Number(Math.min(100, (totalAllocatedMb / usableMemoryMb) * 100).toFixed(1));

  let status: MemoryBudgetEstimate["status"] = "optimal";
  let estimatedBandwidthGbps = profile.optimalBandwidthGbps;

  if (totalAllocatedMb > usableMemoryMb) {
    status = "exceeds-limit";
    estimatedBandwidthGbps = profile.standardBandwidthGbps;
  } else if (totalAllocatedMb > optimalBusMb) {
    status = "shared-pool";
    estimatedBandwidthGbps = profile.standardBandwidthGbps;
  }

  return {
    profileId: params.profileId,
    usableMemoryMb,
    optimalBusMb,
    runtimeOverheadMb,
    kvCacheMb,
    weightsMb,
    totalAllocatedMb,
    headroomMb,
    utilizationPct,
    status,
    estimatedBandwidthGbps,
  };
}
