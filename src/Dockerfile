# Next.js frontend. Built from the src/ root (path-as-root deploys).
FROM oven/bun:1.2-debian AS deps

WORKDIR /app
COPY package.json bun.lock ./
RUN bun install --frozen-lockfile

FROM oven/bun:1.2-debian AS builder

WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .

# Baked into the client bundle at build time.
ARG NEXT_PUBLIC_KAIROS_API_URL
ARG NEXT_PUBLIC_GOOGLE_CLIENT_ID
ENV NEXT_PUBLIC_KAIROS_API_URL=$NEXT_PUBLIC_KAIROS_API_URL \
    NEXT_PUBLIC_GOOGLE_CLIENT_ID=$NEXT_PUBLIC_GOOGLE_CLIENT_ID \
    NEXT_TELEMETRY_DISABLED=1

RUN bun run build

FROM node:20-bookworm-slim AS runtime

WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0

RUN useradd --create-home --uid 10001 kairos
COPY --from=builder --chown=kairos:kairos /app/public ./public
COPY --from=builder --chown=kairos:kairos /app/.next/standalone ./
COPY --from=builder --chown=kairos:kairos /app/.next/static ./.next/static

USER kairos
EXPOSE 3000

CMD ["sh", "-c", "exec node server.js"]
