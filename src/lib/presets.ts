import type { DatasetBundle, ImageSample } from "./ml-engine";

function gridToPixels(rows: string[]): number[] {
  const out: number[] = [];
  for (let r = 0; r < 8; r += 1) {
    const line = rows[r] ?? "........";
    for (let c = 0; c < 8; c += 1) {
      const ch = line[c] ?? ".";
      out.push(ch === "#" ? 1 : ch === "+" ? 0.65 : ch === ":" ? 0.3 : 0);
    }
  }
  return out;
}

function jitterGrid(base: number[], seed: number): number[] {
  let state = seed >>> 0;
  return base.map((val) => {
    state = (1664525 * state + 1013904223) >>> 0;
    const noise = ((state % 100) / 100 - 0.5) * 0.18;
    return Number(Math.max(0, Math.min(1, val + noise)).toFixed(3));
  });
}

function shiftGrid(base: number[], dr: number, dc: number): number[] {
  const shifted = new Array<number>(64).fill(0);
  for (let r = 0; r < 8; r += 1) {
    for (let c = 0; c < 8; c += 1) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
        shifted[nr * 8 + nc] = base[r * 8 + c] ?? 0;
      }
    }
  }
  return shifted;
}

function buildVisionSamples(): ImageSample[] {
  const templates: Array<{ label: string; caption: string; grid: string[] }> = [
    {
      label: "plus-cross",
      caption: "Centered plus crosshair",
      grid: [
        "...##...",
        "...##...",
        "...##...",
        "########",
        "########",
        "...##...",
        "...##...",
        "...##...",
      ],
    },
    {
      label: "hollow-ring",
      caption: "Circular ring glyph",
      grid: [
        "..####..",
        ".##..##.",
        "##....##",
        "##....##",
        "##....##",
        "##....##",
        ".##..##.",
        "..####..",
      ],
    },
    {
      label: "solid-frame",
      caption: "Square perimeter frame",
      grid: [
        "########",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "########",
      ],
    },
    {
      label: "slash-diag",
      caption: "Diagonal slash stroke",
      grid: [
        "##......",
        ".##.....",
        "..##....",
        "...##...",
        "....##..",
        ".....##.",
        "......##",
        "......##",
      ],
    },
  ];

  const samples: ImageSample[] = [];
  const shifts: Array<[number, number]> = [
    [0, 0],
    [0, 1],
    [0, -1],
    [1, 0],
    [-1, 0],
  ];

  templates.forEach((tpl, tIdx) => {
    const base = gridToPixels(tpl.grid);
    samples.push({ pixels: base, label: tpl.label, caption: tpl.caption });
    shifts.forEach(([dr, dc], sIdx) => {
      const moved = shiftGrid(base, dr, dc);
      samples.push({
        pixels: jitterGrid(moved, (tIdx + 1) * 97 + sIdx * 31),
        label: tpl.label,
        caption: `${tpl.caption} variant ${sIdx + 1}`,
      });
      samples.push({
        pixels: jitterGrid(moved, (tIdx + 1) * 211 + sIdx * 47),
        label: tpl.label,
        caption: `${tpl.caption} noisy ${sIdx + 1}`,
      });
    });
  });

  return samples;
}

export interface StarterPreset extends DatasetBundle {
  shortTitle: string;
  sampleInputText?: string;
  sampleInputPixels?: number[];
  defaultEpochs: number;
  defaultLearningRate: number;
}

export const STARTER_PRESETS: StarterPreset[] = [
  {
    id: "xbox-telemetry-triage",
    shortTitle: "Console Log Triage",
    name: "Xbox Dev Mode Telemetry Classifier",
    description:
      "Classifies local server runtime logs across VRAM OOM, shader compile faults, socket drops, and thermal throttling.",
    taskType: "text-classification",
    defaultEpochs: 60,
    defaultLearningRate: 1.4,
    sampleInputText:
      "dx12 allocator failed allocating 11200MB tensor buffer exceeding 10GB optimal GDDR6 bus",
    textSamples: [
      { text: "dx12 allocator failed allocating 11800MB weight buffer exceeding 10GB fast GDDR6 pool", label: "vram-oom" },
      { text: "out of device memory during kv cache allocation for 8192 context length", label: "vram-oom" },
      { text: "heap allocation rejected for fp16 tensor block 24 memory budget exceeded", label: "vram-oom" },
      { text: "uwp memory cap reached 13.5GB limit freeing scratch buffers failed", label: "vram-oom" },
      { text: "ggml buffer alloc failed size 4294967296 bytes not enough unified memory", label: "vram-oom" },
      { text: "oom killer terminated worker thread during batch prompt eval", label: "vram-oom" },
      { text: "quantized tensor load overflowed console 8GB series s ram ceiling", label: "vram-oom" },
      { text: "cannot commit 2048MB kv ring buffer memory fragmentation high", label: "vram-oom" },
      { text: "gpu memory pressure critical reducing offload layers to zero", label: "vram-oom" },
      { text: "unified pool exhausted while staging q8_0 embedding table", label: "vram-oom" },

      { text: "hlsl compute shader matmul_q4_k failed to compile invalid register binding", label: "shader-pipeline" },
      { text: "dxil root signature mismatch in rms_norm pipeline state object", label: "shader-pipeline" },
      { text: "vulkan spirv validation error unsupported subgroup shuffle operation", label: "shader-pipeline" },
      { text: "pipeline cache miss rebuilding flash_attention compute kernel took 1840ms", label: "shader-pipeline" },
      { text: "compute dispatch failed invalid threadgroup dimensions 1024x1x1", label: "shader-pipeline" },
      { text: "d3d12 createcomputepipelinestate returned E_INVALIDARG on rope shader", label: "shader-pipeline" },
      { text: "shader bytecode verification failed checksum mismatch in ggml_dx12.cso", label: "shader-pipeline" },
      { text: "rdna2 wave32 shader compilation warning register spilling detected", label: "shader-pipeline" },
      { text: "command list close error unresolved barrier transition in softmax kernel", label: "shader-pipeline" },
      { text: "failed loading precompiled hlsl kernel pack for quantized dot product", label: "shader-pipeline" },

      { text: "tcp listener on 0.0.0.0:11434 dropped client connection ECONNRESET", label: "network-socket" },
      { text: "http keepalive stream aborted before final sse token chunk flushed", label: "network-socket" },
      { text: "lan client 192.168.1.42 timed out waiting for completion response headers", label: "network-socket" },
      { text: "cors preflight rejected origin mismatch on /v1/chat/completions endpoint", label: "network-socket" },
      { text: "socket bind failed address already in use port 8080 occupied", label: "network-socket" },
      { text: "websocket upgrade handshake failed malformed sec-websocket-key header", label: "network-socket" },
      { text: "reverse proxy returned 502 bad gateway upstream server closed pipe", label: "network-socket" },
      { text: "client disconnected mid-generation cancelling active decode stream", label: "network-socket" },
      { text: "tls certificate handshake timeout on local subnet bridge adapter", label: "network-socket" },
      { text: "http request body exceeded 16MB payload limit returning 413", label: "network-socket" },

      { text: "soc die temperature hit 89C fan duty cycle ramped to 95 percent", label: "thermal-throttle" },
      { text: "gpu clock throttled from 1825MHz down to 1410MHz under sustained decode", label: "thermal-throttle" },
      { text: "thermal headroom low intake airflow restricted token throughput dropped", label: "thermal-throttle" },
      { text: "power envelope capped at 175W sustained load reducing compute frequency", label: "thermal-throttle" },
      { text: "exhaust vent sensor reports 84C steady state during 30 minute benchmark", label: "thermal-throttle" },
      { text: "zen2 cpu cores downclocked to 3.1GHz due to chassis heat soak", label: "thermal-throttle" },
      { text: "sustained matrix multiply triggered thermal guard cooldown interval", label: "thermal-throttle" },
      { text: "fan rpm pegged at 2900 while apu hotspot remained above 86C", label: "thermal-throttle" },
      { text: "decode speed degraded from 42 tok/s to 27 tok/s after thermal limit", label: "thermal-throttle" },
      { text: "apu voltage step reduced to preserve safe junction temperature", label: "thermal-throttle" },
    ],
  },
  {
    id: "local-prompt-router",
    shortTitle: "Prompt Intent Router",
    name: "Local LLM Prompt Intent Router",
    description:
      "Routes incoming developer prompts to specialized local quantized checkpoints (code, SQL, shell operations, or documentation extraction).",
    taskType: "text-classification",
    defaultEpochs: 60,
    defaultLearningRate: 1.4,
    sampleInputText:
      "write a postgres query joining orders and shipments grouped by warehouse region",
    textSamples: [
      { text: "fix the null pointer dereference in this typescript reducer hook", label: "code-debug" },
      { text: "refactor python asyncio worker pool to avoid event loop starvation", label: "code-debug" },
      { text: "why does this rust borrow checker reject mutable slice inside loop", label: "code-debug" },
      { text: "debug race condition in go mutex channel fanout goroutine", label: "code-debug" },
      { text: "optimize react memo dependency array preventing unnecessary re-renders", label: "code-debug" },
      { text: "trace segmentation fault in c++ smart pointer destructor callback", label: "code-debug" },
      { text: "add unit test mocking fetch timeout behavior in vitest", label: "code-debug" },
      { text: "convert recursive tree traversal to iterative stack implementation", label: "code-debug" },
      { text: "explain why json parse throws unexpected token at position 42", label: "code-debug" },
      { text: "fix off by one index bug in binary search boundary condition", label: "code-debug" },

      { text: "write postgres sql query joining invoices and customers by month", label: "sql-query" },
      { text: "create composite btree index for fast range scan on created_at", label: "sql-query" },
      { text: "explain analyze shows sequential scan on 4 million row events table", label: "sql-query" },
      { text: "use window function row_number partition by tenant_id order by score", label: "sql-query" },
      { text: "write sqlite upsert statement with on conflict do update timestamp", label: "sql-query" },
      { text: "aggregate daily revenue rollup using common table expression cte", label: "sql-query" },
      { text: "migrate nullable varchar column to enum with default value safely", label: "sql-query" },
      { text: "find duplicate email addresses using group by having count greater than 1", label: "sql-query" },
      { text: "calculate 7 day rolling retention cohort in postgresql sql", label: "sql-query" },
      { text: "normalize many to many tags schema with foreign key cascade delete", label: "sql-query" },

      { text: "write bash script to rotate nginx access logs older than 14 days", label: "shell-ops" },
      { text: "configure systemd service unit with automatic restart and memory limit", label: "shell-ops" },
      { text: "use rsync over ssh with bandwidth throttle and exclude node_modules", label: "shell-ops" },
      { text: "inspect listening tcp ports with ss and kill stale docker proxy", label: "shell-ops" },
      { text: "build multi stage dockerfile copying compiled binary into distroless image", label: "shell-ops" },
      { text: "set up ufw firewall allowing only ssh and port 11434 on local subnet", label: "shell-ops" },
      { text: "find top 10 largest directories on root partition using du and sort", label: "shell-ops" },
      { text: "parse journalctl kernel logs from last boot filtering usb errors", label: "shell-ops" },
      { text: "generate ed25519 ssh keypair and add host alias to ssh config", label: "shell-ops" },
      { text: "run cron job every midnight executing pg_dump backup to gzip archive", label: "shell-ops" },

      { text: "summarize the breaking changes in this release changelog into three bullets", label: "doc-extract" },
      { text: "extract all api endpoint paths and required headers from this specification", label: "doc-extract" },
      { text: "turn these raw meeting notes into structured action items with owners", label: "doc-extract" },
      { text: "draft a concise readme architecture overview explaining request flow", label: "doc-extract" },
      { text: "compare latency and memory tradeoffs mentioned in the whitepaper abstract", label: "doc-extract" },
      { text: "extract json schema fields and descriptions from this markdown table", label: "doc-extract" },
      { text: "rewrite technical incident postmortem timeline for stakeholder summary", label: "doc-extract" },
      { text: "list every environment variable documented across these setup paragraphs", label: "doc-extract" },
      { text: "condense rfc proposal section 4 into plain language requirements", label: "doc-extract" },
      { text: "identify key compliance dates and deliverables from this contract excerpt", label: "doc-extract" },
    ],
  },
  {
    id: "glyph-vision-8x8",
    shortTitle: "8x8 Pattern Vision",
    name: "8x8 Monochrome Pattern Classifier",
    description:
      "Trains a 64-feature softmax vision layer on 8x8 grayscale glyph bitmaps (plus-cross, hollow-ring, solid-frame, slash-diag) with live canvas inference.",
    taskType: "image-recognition",
    defaultEpochs: 70,
    defaultLearningRate: 0.9,
    sampleInputPixels: gridToPixels([
      "..####..",
      ".##..##.",
      "##....##",
      "##....##",
      "##....##",
      "##....##",
      ".##..##.",
      "..####..",
    ]),
    imageSamples: buildVisionSamples(),
  },
];

export function getPresetById(id: string): StarterPreset | undefined {
  return STARTER_PRESETS.find((p) => p.id === id);
}
