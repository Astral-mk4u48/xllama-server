import { WorkbenchClient, type PresetSummary } from "@/components/WorkbenchClient";
import { HARDWARE_PROFILES } from "@/lib/hardware";
import { STARTER_PRESETS } from "@/lib/presets";
import { getServerSnapshot } from "@/lib/runtime";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const initialServer = getServerSnapshot();
  const hardwareProfiles = Object.values(HARDWARE_PROFILES);

  const presets: PresetSummary[] = STARTER_PRESETS.map((preset) => {
    const previewRows =
      preset.taskType === "text-classification"
        ? (preset.textSamples ?? []).slice(0, 4).map((sample) => ({
            input: sample.text,
            label: sample.label,
          }))
        : (preset.imageSamples ?? []).slice(0, 4).map((sample) => ({
            input: `${sample.caption ?? "8x8 glyph"} (${sample.pixels.filter((v) => v > 0.5).length} lit px)`,
            label: sample.label,
          }));

    return {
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
      previewRows,
    };
  });

  return (
    <WorkbenchClient
      initialServer={initialServer}
      hardwareProfiles={hardwareProfiles}
      presets={presets}
    />
  );
}
