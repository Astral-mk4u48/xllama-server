"use client";

import type { EpochMetric } from "@/lib/ml-engine";

interface LossCurveChartProps {
  history: EpochMetric[];
}

export function LossCurveChart({ history }: LossCurveChartProps) {
  if (history.length < 2) {
    return null;
  }

  const width = 520;
  const height = 160;
  const padLeft = 40;
  const padRight = 16;
  const padTop = 14;
  const padBottom = 26;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const maxLoss = Math.max(...history.map((h) => h.trainLoss), 0.1);
  const minLoss = Math.min(...history.map((h) => h.trainLoss), 0);
  const lossSpan = Math.max(0.05, maxLoss - minLoss);
  const maxEpoch = history[history.length - 1]?.epoch ?? 1;
  const minEpoch = history[0]?.epoch ?? 1;
  const epochSpan = Math.max(1, maxEpoch - minEpoch);

  const lossPoints = history
    .map((point) => {
      const x = padLeft + ((point.epoch - minEpoch) / epochSpan) * innerW;
      const y = padTop + innerH - ((point.trainLoss - minLoss) / lossSpan) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const accPoints = history
    .map((point) => {
      const x = padLeft + ((point.epoch - minEpoch) / epochSpan) * innerW;
      const y = padTop + innerH - point.valAccuracy * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="rounded-lg border border-rule bg-surface p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-ink">Epoch Convergence</span>
        <div className="flex items-center gap-4 font-mono text-[11px] text-ink-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-ink" />
            Train Loss
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-accent" />
            Val Accuracy
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-[150px] w-full overflow-visible"
        role="img"
        aria-label="Training loss and validation accuracy curve across epochs"
      >
        {[0, 0.5, 1].map((ratio) => {
          const y = padTop + innerH - ratio * innerH;
          const labelVal = (minLoss + ratio * lossSpan).toFixed(2);
          return (
            <g key={ratio}>
              <line
                x1={padLeft}
                y1={y}
                x2={width - padRight}
                y2={y}
                stroke="var(--color-rule)"
                strokeWidth="1"
              />
              <text
                x={padLeft - 6}
                y={y + 3}
                textAnchor="end"
                className="fill-ink-muted font-mono text-[10px]"
              >
                {labelVal}
              </text>
            </g>
          );
        })}

        <polyline
          fill="none"
          stroke="var(--color-ink)"
          strokeWidth="2"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={lossPoints}
        />
        <polyline
          fill="none"
          stroke="var(--color-accent)"
          strokeWidth="2"
          strokeDasharray="4 3"
          strokeLinejoin="round"
          strokeLinecap="round"
          points={accPoints}
        />

        <text
          x={padLeft}
          y={height - 6}
          textAnchor="start"
          className="fill-ink-muted font-mono text-[10px]"
        >
          Epoch {minEpoch}
        </text>
        <text
          x={width - padRight}
          y={height - 6}
          textAnchor="end"
          className="fill-ink-muted font-mono text-[10px]"
        >
          Epoch {maxEpoch}
        </text>
      </svg>
    </div>
  );
}
