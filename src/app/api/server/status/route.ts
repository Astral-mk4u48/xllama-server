import { NextResponse } from "next/server";
import { HARDWARE_PROFILES } from "@/lib/hardware";
import { STARTER_PRESETS } from "@/lib/presets";
import { getServerSnapshot } from "@/lib/runtime";

export const dynamic = "force-dynamic";

export async function GET() {
  const server = getServerSnapshot();
  const presets = STARTER_PRESETS.map((preset) => ({
    id: preset.id,
    shortTitle: preset.shortTitle,
    name: preset.name,
    description: preset.description,
    taskType: preset.taskType,
    sampleCount:
      preset.taskType === "text-classification"
        ? preset.textSamples?.length ?? 0
        : preset.imageSamples?.length ?? 0,
    defaultEpochs: preset.defaultEpochs,
    defaultLearningRate: preset.defaultLearningRate,
    sampleInputText: preset.sampleInputText,
    sampleInputPixels: preset.sampleInputPixels,
  }));

  return NextResponse.json({
    server,
    hardwareProfiles: Object.values(HARDWARE_PROFILES),
    presets,
  });
}
