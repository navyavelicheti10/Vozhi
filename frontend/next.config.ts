import type { NextConfig } from "next";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseEnv } from "node:util";

// Read only explicitly public settings and the server proxy URL from the shared file.
// Provider/admin secrets are never copied into Next's environment or its client config.
const sharedEnvPath = resolve(__dirname, "../.env");
const sharedEnv = existsSync(sharedEnvPath) ? parseEnv(readFileSync(sharedEnvPath, "utf8")) : {};
const sharedNames = [
  "BACKEND_INTERNAL_URL", "NEXT_PUBLIC_API_BASE_URL", "NEXT_PUBLIC_WHATSAPP_NUMBER",
  "NEXT_PUBLIC_WHATSAPP_JOIN_CODE", "NEXT_PUBLIC_WHATSAPP_BASE_URL",
  "NEXT_PUBLIC_REQUEST_TIMEOUT_MS", "NEXT_PUBLIC_API_TIMEOUT_MS",
  "NEXT_PUBLIC_RECORDING_MAX_MS", "NEXT_PUBLIC_MAX_UPLOAD_BYTES", "NEXT_PUBLIC_STREAM_MAX_BYTES",
];
for (const name of sharedNames) {
  if (process.env[name] === undefined && sharedEnv[name] !== undefined) process.env[name] = sharedEnv[name];
}

for (const name of ["NEXT_PUBLIC_REQUEST_TIMEOUT_MS", "NEXT_PUBLIC_API_TIMEOUT_MS", "NEXT_PUBLIC_RECORDING_MAX_MS", "NEXT_PUBLIC_MAX_UPLOAD_BYTES", "NEXT_PUBLIC_STREAM_MAX_BYTES"]) {
  const value = process.env[name];
  if (value && (!Number.isSafeInteger(Number(value)) || Number(value) <= 0)) {
    throw new Error(`${name} must be a positive integer`);
  }
}
for (const name of ["BACKEND_INTERNAL_URL", "NEXT_PUBLIC_API_BASE_URL", "NEXT_PUBLIC_WHATSAPP_BASE_URL"]) {
  const value = process.env[name];
  if (!value) continue;
  try {
    const parsed = new URL(value);
    if (!["http:", "https:"].includes(parsed.protocol) || parsed.username || parsed.password) throw new Error();
  } catch {
    throw new Error(`${name} must be an HTTP(S) URL without credentials`);
  }
}

const backendBaseUrl = (process.env.BACKEND_INTERNAL_URL || process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const nextConfig: NextConfig = {
  output: "standalone",
  turbopack: {
    root: __dirname,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${backendBaseUrl}/api/:path*`,
      },
      {
        source: "/chat",
        destination: `${backendBaseUrl}/chat`,
      },
      {
        source: "/chat/:path*",
        destination: `${backendBaseUrl}/chat/:path*`,
      },
      {
        source: "/tts",
        destination: `${backendBaseUrl}/tts`,
      },
      {
        source: "/health",
        destination: `${backendBaseUrl}/health`,
      },
      {
        source: "/scrape",
        destination: `${backendBaseUrl}/scrape`,
      },
    ];
  },
};

export default nextConfig;
