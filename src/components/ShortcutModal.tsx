"use client";

import { useEffect } from "react";
import { IconX } from "@tabler/icons-react";

interface ShortcutModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS: Array<{ keys: string; description: string }> = [
  { keys: "S", description: "Start or stop the local AI server" },
  { keys: "T", description: "Train active preset or uploaded dataset" },
  { keys: "E", description: "Export validated model artifact" },
  { keys: "1 / 2 / 3", description: "Load starter preset 1, 2, or 3" },
  { keys: "G", description: "Inspect sample GGUF v3 binary header" },
  { keys: "?", description: "Toggle this keyboard shortcuts modal" },
  { keys: "Esc", description: "Close active modal or dismiss alert" },
];

export function ShortcutModal({ open, onClose }: ShortcutModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink/30 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="shortcut-modal-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl border border-rule bg-surface p-5 shadow-overlay"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-rule pb-3">
          <h2 id="shortcut-modal-title" className="text-base font-semibold text-ink">
            Keyboard Shortcuts
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close keyboard shortcuts"
            className="inline-flex h-10 w-10 items-center justify-center rounded-md border border-rule bg-surface text-ink-secondary transition-colors duration-150 hover:bg-well"
          >
            <IconX size={18} stroke={1.5} />
          </button>
        </div>

        <ul className="mt-4 divide-y divide-rule">
          {SHORTCUTS.map((item) => (
            <li key={item.keys} className="flex items-center justify-between gap-4 py-2.5 text-sm">
              <span className="text-ink-secondary">{item.description}</span>
              <kbd className="shrink-0 rounded-md border border-rule-strong bg-well px-2 py-1 font-mono text-xs font-medium text-ink">
                {item.keys}
              </kbd>
            </li>
          ))}
        </ul>

        <p className="mt-4 text-xs text-ink-muted">
          Single-key shortcuts pause automatically while typing in an input or textarea.
        </p>
      </div>
    </div>
  );
}
