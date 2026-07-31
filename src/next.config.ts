import type { NextConfig } from "next";
import path from "path";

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
