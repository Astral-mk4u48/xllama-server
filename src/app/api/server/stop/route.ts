import { NextResponse } from "next/server";
import { createRequestLogger } from "@/lib/logger";
import { stopServerRuntime } from "@/lib/runtime";

export async function POST() {
  const log = createRequestLogger("POST /api/server/stop");
  const server = await stopServerRuntime();
  log.info("Server stopped");
  return NextResponse.json({ server }, { status: 200 });
}
