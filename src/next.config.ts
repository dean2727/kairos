import type { NextConfig } from "next";
import { loadEnvConfig } from "@next/env";
import path from "path";

// Next only auto-loads .env from src/; the real secrets file lives one level up
// so the API and the web app share it locally.
loadEnvConfig(path.join(__dirname, ".."));

// Where /backend/* is forwarded: the API on this machine, unless told otherwise.
const apiProxyTarget = process.env.API_PROXY_TARGET ?? "http://localhost:8000";
// Extra hostnames the dev server may be opened from, e.g. "*.ts.net" for a phone.
const devOrigins = (process.env.DEV_ALLOWED_ORIGINS ?? "")
  .split(",")
  .map((origin) => origin.trim())
  .filter(Boolean);

const nextConfig: NextConfig = {
  allowedDevOrigins: devOrigins,
  // Same-origin path to the API: the page then works from any address it is
  // served at (localhost, a tailnet name) with no CORS and no second port.
  async rewrites() {
    return [{ source: "/backend/:path*", destination: `${apiProxyTarget}/:path*` }];
  },
  // Turbopack's NEXT_PUBLIC_* inlining does not pick up process.env mutations
  // from loadEnvConfig above — pin the browser-facing ones explicitly.
  env: {
    NEXT_PUBLIC_GOOGLE_CLIENT_ID: process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ?? "",
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL ?? "",
  },
  // Slim runtime image for Railway (see src/Dockerfile).
  output: "standalone",
  // Pin the app root so Turbopack does not walk up to a parent lockfile
  // (e.g. ~/pnpm-lock.yaml) and fail to resolve packages in src/node_modules.
  turbopack: {
    root: path.join(__dirname),
  },
};

export default nextConfig;
