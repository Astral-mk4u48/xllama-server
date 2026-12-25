# xllama-server

Local AI model server workbench for inspecting Xbox Series X/S GGUF memory budgets, training compact classifiers, running live inference, and exporting SHA-256 verified Int8 model packs.

## Architecture & Features

Running local LLMs and small specialized classifiers on console hardware like Xbox Series X (13.5 GB usable Dev Mode RAM, 10 GB optimal GDDR6 bus at 560 GB/s) or Xbox Series S (8.0 GB usable RAM) breaks down quickly if weights spill out of the fast memory pool or ship with corrupted quantization metadata. I built `xllama-server` as a browser-accessible local server control plane and compact training workbench with zero external ML binaries required.

Key engineering choices:

- **Pure TypeScript Training & Quantization Engine (`src/lib/ml-engine.ts`)**: Runs L2-regularized multi-class softmax gradient descent on TF-IDF unigram/bigram text features and 8x8 grayscale bitmap matrices, then applies per-row symmetric Int8 quantization with real RMSE measurement and SHA-256 integrity digests.
- **Binary GGUF v2/v3 Header Parser (`src/lib/gguf.ts`)**: Parses little-endian GGUF binary headers from the leading 128 KB slice of a model file to extract architecture, tensor count, and context length, then computes bus-tier fit and bandwidth-bound tokens/sec estimates for Series X, Series S, and workstation targets.
- **Round-Trip Binary Weight Packing (`.q8.bin`)**: Packs Int8 weight tensors, Float32 row scales, and model metadata behind an `XLLM` binary header. Re-uploading a `.q8.bin` file unpacks and verifies the weights for immediate inference.
- **Validated API Surface (`src/app/api/**`)**: Every route validates inputs with Zod, emits structured Pino logs with per-request IDs, enforces fixed-window IP rate limiting on compute endpoints, attaches `SIGTERM`/`SIGINT` graceful shutdown hooks, and exposes `/api/healthz` with optional Upstash Redis readiness checks.

```mermaid
flowchart LR
    UI["Workbench UI (Next.js App Router)"] --> API["Validated API Routes (Zod + Pino + Rate Limit)"]
    API --> RT["Server Runtime Registry + SIGTERM Hooks"]
    API --> ML["ML Engine (TF-IDF / 8x8 Vision SGD + Int8 Quantizer)"]
    API --> GGUF["Binary GGUF v2/v3 Header Inspector"]
    RT --> CACHE["Optional Upstash Redis REST Mirror"]
    ML --> EXP["Verified Export (.xllm.json / .q8.bin / .xllama.toml)"]
```

## Trade-offs & Known Limitations

I kept the training engine in pure TypeScript with full-batch gradient descent so it executes deterministically in under 200 ms on serverless Node runtimes without native C++/CUDA bindings. That makes it fast for compact routing classifiers and 8x8 vision prototypes up to a few hundred samples, but past ~50k training rows or multi-layer transformer fine-tuning I would move training jobs to an out-of-process Rust or llama.cpp worker backed by a queue. Likewise, runtime state mirrors to Upstash Redis when configured and falls back to stateless request hydration on cold serverless instances; for multi-node production clusters handling persistent concurrent sessions, I would replace the in-memory registry with dedicated stateful worker nodes and object storage for binary artifacts.

## Local Setup

```bash
git clone https://github.com/Astral-mk4u48/xllama-server.git
cd xllama-server
cp .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`, click **Start Server** (or press `S`), pick one of the three starter presets (or upload a `.csv`, `.jsonl`, `.xllm.json`, `.q8.bin`, or `.gguf` file), train the model, test live inference, and export a verified artifact.

Run the verification suite locally:

```bash
npm run typecheck
npm run lint
npm test
npm run build
```

## Deployment

- Live Production App: https://xllama-server.vercel.app
- Health Check Endpoint: https://xllama-server.vercel.app/api/healthz
- Server Status API: https://xllama-server.vercel.app/api/server/status

## License

MIT
