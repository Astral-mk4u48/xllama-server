"use client";

import { useState } from "react";
import { IconEraser, IconRefresh } from "@tabler/icons-react";

interface PixelCanvasProps {
  pixels: number[];
  onChange: (next: number[]) => void;
}

const TEMPLATES: Record<string, string[]> = {
  Cross: [
    "...##...",
    "...##...",
    "...##...",
    "########",
    "########",
    "...##...",
    "...##...",
    "...##...",
  ],
  Ring: [
    "..####..",
    ".##..##.",
    "##....##",
    "##....##",
    "##....##",
    "##....##",
    ".##..##.",
    "..####..",
  ],
  Frame: [
    "########",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "#......#",
    "########",
  ],
  Slash: [
    "##......",
    ".##.....",
    "..##....",
    "...##...",
    "....##..",
    ".....##.",
    "......##",
    "......##",
  ],
};

function parseTemplate(rows: string[]): number[] {
  const arr: number[] = [];
  for (let r = 0; r < 8; r += 1) {
    const line = rows[r] ?? "........";
    for (let c = 0; c < 8; c += 1) {
      arr.push(line[c] === "#" ? 1 : 0);
    }
  }
  return arr;
}

export function PixelCanvas({ pixels, onChange }: PixelCanvasProps) {
  const [paintingValue, setPaintingValue] = useState<number | null>(null);

  const toggleCell = (idx: number, forcedValue?: number) => {
    const next = [...pixels];
    const current = next[idx] ?? 0;
    next[idx] = forcedValue !== undefined ? forcedValue : current > 0.5 ? 0 : 1;
    onChange(next);
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-medium text-ink-muted">
          8x8 grayscale input matrix (click or drag to paint)
        </span>
        <div className="flex flex-wrap items-center gap-2">
          {Object.entries(TEMPLATES).map(([name, rows]) => (
            <button
              key={name}
              type="button"
              onClick={() => onChange(parseTemplate(rows))}
              className="min-h-[36px] rounded-md border border-rule bg-surface px-2.5 text-xs font-medium text-ink transition-colors duration-150 hover:bg-well whitespace-nowrap"
            >
              {name}
            </button>
          ))}
          <button
            type="button"
            onClick={() => onChange(new Array<number>(64).fill(0))}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-2.5 text-xs font-medium text-ink-secondary transition-colors duration-150 hover:bg-well whitespace-nowrap"
          >
            <IconEraser size={14} stroke={1.5} />
            Clear
          </button>
          <button
            type="button"
            onClick={() => onChange(pixels.map((v) => (v > 0.5 ? 0 : 1)))}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded-md border border-rule bg-surface px-2.5 text-xs font-medium text-ink-secondary transition-colors duration-150 hover:bg-well whitespace-nowrap"
          >
            <IconRefresh size={14} stroke={1.5} />
            Invert
          </button>
        </div>
      </div>

      <div
        className="grid w-full max-w-[272px] grid-cols-8 gap-1 rounded-lg border border-rule bg-well p-2 select-none"
        onMouseLeave={() => setPaintingValue(null)}
        onMouseUp={() => setPaintingValue(null)}
        role="grid"
        aria-label="8 by 8 pixel input grid"
      >
        {Array.from({ length: 64 }, (_, idx) => {
          const val = pixels[idx] ?? 0;
          const active = val > 0.5;
          return (
            <button
              key={idx}
              type="button"
              aria-label={`Pixel row ${Math.floor(idx / 8) + 1} col ${(idx % 8) + 1} ${active ? "on" : "off"}`}
              aria-pressed={active}
              onMouseDown={() => {
                const nextVal = active ? 0 : 1;
                setPaintingValue(nextVal);
                toggleCell(idx, nextVal);
              }}
              onMouseEnter={() => {
                if (paintingValue !== null) {
                  toggleCell(idx, paintingValue);
                }
              }}
              onClick={(e) => {
                // Keyboard activation via Enter/Space triggers click with detail === 0.
                if (e.detail === 0) {
                  toggleCell(idx);
                }
              }}
              className="aspect-square rounded-sm border border-rule transition-colors duration-150"
              style={{
                backgroundColor:
                  val > 0.75
                    ? "var(--color-ink)"
                    : val > 0.35
                      ? "var(--color-ink-muted)"
                      : "var(--color-surface)",
              }}
            />
          );
        })}
      </div>
    </div>
  );
}
