import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import { getServerSnapshot } from "@/lib/runtime";

export const dynamic = "force-dynamic";

async function checkUpstashHealth(): Promise<{ configured: boolean; reachable: boolean }> {
  const url = process.env.UPSTASH_REDIS_REST_URL;
  const token = process.env.UPSTASH_REDIS_REST_TOKEN;
  if (!url || !token) {
    return { configured: false, reachable: true };
  }

  try {
    const res = await fetch(`${url.replace(/\/$/, "")}/ping`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(1500),
    });
    return { configured: true, reachable: res.ok };
  } catch {
    return { configured: true, reachable: false };
  }
}

export async function GET() {
  const log = createRequestLogger("GET /api/healthz");
  const snapshot = getServerSnapshot();
  const upstash = await checkUpstashHealth();
  const mem = process.memoryUsage();

  const healthy = !upstash.configured || upstash.reachable;
  const payload = {
    status: healthy ? "ok" : "degraded",
    service: "xllama-server",
    timestamp: new Date().toISOString(),
    runtime: {
      serverStatus: snapshot.status,
      serverId: snapshot.serverId,
      uptimeSeconds: snapshot.uptimeSeconds,
      profileId: snapshot.profileId,
      rssMb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
      heapUsedMb: Number((mem.heapUsed / (1024 * 1024)).toFixed(1)),
    },
    dependencies: {
      upstashRedis: upstash.configured ? (upstash.reachable ? "ok" : "unreachable") : "disabled",
    },
  };

  log.info({ healthy, serverStatus: snapshot.status }, "Health check served");
  return NextResponse.json(payload, { status: healthy ? 200 : 503 });
}
