import type { NextConfig } from "next";
import { loadEnvConfig } from "@next/env";
import path from "path";

// Next only auto-loads .env from src/; the real secrets file lives one level up
// so the API and the web app share it locally.
loadEnvConfig(path.join(__dirname, ".."));

const nextConfig: NextConfig = {
  // Slim runtime image for Railway (see src/Dockerfile).
  output: "standalone",
  // Pin the app root so Turbopack does not walk up to a parent lockfile
  // (e.g. ~/pnpm-lock.yaml) and fail to resolve packages in src/node_modules.
  turbopack: {
    root: path.join(__dirname),
  },
};

export default nextConfig;
