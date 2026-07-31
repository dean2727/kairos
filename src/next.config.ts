import type { NextConfig } from "next";
import { loadEnvConfig } from "@next/env";
import path from "path";

// Next only auto-loads .env from src/; the real secrets file lives one level up
// so the API and the web app share it locally.
loadEnvConfig(path.join(__dirname, ".."));

const nextConfig: NextConfig = {
  // Turbopack's NEXT_PUBLIC_* inlining does not pick up process.env mutations
  // from loadEnvConfig above — pin the browser-facing ones explicitly.
  env: {
    NEXT_PUBLIC_GOOGLE_CLIENT_ID: process.env.NEXT_PUBLIC_GOOGLE_CLIENT_ID ?? "",
    NEXT_PUBLIC_KAIROS_API_URL: process.env.NEXT_PUBLIC_KAIROS_API_URL ?? "",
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
