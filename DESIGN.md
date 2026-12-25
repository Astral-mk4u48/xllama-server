# Design System: Console Rack Telemetry

## Visual Direction
- **Direction Name:** Console Rack Telemetry
- **Subject Tie:** Built for `xllama-server`, a local AI model server workbench tuned for Xbox Series X/S Dev Mode and local edge hardware. The aesthetic draws from technical hardware service manuals and rack-mount console instrumentation: matte off-white surfaces, carbon ink, crisp 1px structural rules, and a single restrained hardware green accent.

## Color Palette (OKLCH Semantic Tokens)
- **Page Canvas (`--bg-canvas`):** `oklch(97.2% 0.004 148)` (`#F5F7F5`)
- **Elevated Surface (`--bg-surface`):** `oklch(100% 0 0)` (`#FFFFFF`)
- **Recessed Surface (`--bg-well`):** `oklch(94.6% 0.005 148)` (`#ECEFEC`)
- **Primary Ink (`--ink-primary`):** `oklch(18.5% 0.008 150)` (`#131715`)
- **Muted Ink (`--ink-muted`):** `oklch(45.5% 0.011 150)` (`#515B55`)
- **Structural Rule (`--border-rule`):** `oklch(88.2% 0.007 148)` (`#D6DCD7`)
- **Primary Accent (`--accent-primary`):** `oklch(45.5% 0.125 148)` (`#106D2B`, passes WCAG AA/AAA with white text)
- **Status Error (`--status-error`):** `oklch(48.5% 0.17 26)` (`#B42318`)
- **Status Caution (`--status-warn`):** `oklch(53% 0.13 68)` (`#9C5708`)

## Typography
- **UI & Headings:** `Plus Jakarta Sans` (weights 500, 600, 700), tight negative letter-spacing on the workspace title (`-0.02em`), hierarchy established via weight and ink contrast.
- **Technical Metadata & Code:** `JetBrains Mono` (weights 400, 500, 600) strictly for memory figures, epoch metrics, tensor shapes, SHA-256 digests, curl commands, and exported payloads.

## Layout Concept
Left-aligned two-column technical workbench immediately above the fold on desktop (primary pipeline canvas on the left, live server runtime and hardware VRAM budget inspector on the right separated by a 1px structural divider), collapsing cleanly to a single zero-overflow column at 390px width.

## Memorable Focal Element
The live Server Control & Hardware VRAM Budget header strip paired directly with the Start Server trigger and active model training/inference/export pipeline. Secondary controls stay visually quiet so the server lifecycle and model outputs dominate.

## Micro-Detail Rules
- Spacing locked to 4px/8px increments (`4, 8, 12, 16, 24, 32px`).
- Concentric nested corner radii (`12px` outer panel, `8px` inner surface, `6px` control/chip).
- Uniform `@tabler/icons-react` icons at `stroke={1.5}` strictly on functional actions.
- All buttons use `whitespace-nowrap`, minimum `40px` tap target height, and clear verb + object labels.
- Action-connected motion at `150ms-200ms` ease-out, respecting `prefers-reduced-motion`.
