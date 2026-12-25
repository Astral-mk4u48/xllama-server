import pino from "pino";

const level = process.env.LOG_LEVEL ?? (process.env.NODE_ENV === "test" ? "silent" : "info");

export const logger = pino({
  level,
  base: { service: "xllama-server" },
  timestamp: pino.stdTimeFunctions.isoTime,
});

export function createRequestLogger(route: string, requestId?: string) {
  return logger.child({
    route,
    requestId: requestId ?? crypto.randomUUID().slice(0, 8),
  });
}
