import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import { checkRateLimit, extractClientIp, rateLimitHeaders } from "@/lib/rate-limit";
import { startServerRuntime } from "@/lib/runtime";
import { startServerSchema } from "@/lib/schemas";

export async function POST(request: Request) {
  const log = createRequestLogger("POST /api/server/start");
  const rate = checkRateLimit(`start:${extractClientIp(request)}`);
  if (!rate.allowed) {
    return NextResponse.json(
      { error: "Rate limit exceeded. Wait before restarting the server." },
      { status: 429, headers: rateLimitHeaders(rate) }
    );
  }

  let body: unknown = {};
  try {
    const raw = await request.text();
    if (raw.trim().length > 0) {
      body = JSON.parse(raw);
    }
  } catch {
    return NextResponse.json(
      { error: "Invalid JSON payload." },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const parsed = startServerSchema.safeParse(body);
  if (!parsed.success) {
    log.warn({ issues: parsed.error.issues }, "Invalid server start configuration");
    return NextResponse.json(
      { error: "Invalid server configuration.", details: parsed.error.flatten().fieldErrors },
      { status: 400, headers: rateLimitHeaders(rate) }
    );
  }

  const server = await startServerRuntime(parsed.data);
  log.info({ serverId: server.serverId, profileId: server.profileId, port: server.port }, "Server started");

  return NextResponse.json({ server }, { status: 200, headers: rateLimitHeaders(rate) });
}
