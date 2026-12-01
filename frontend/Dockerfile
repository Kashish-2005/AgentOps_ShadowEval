# syntax=docker/dockerfile:1.7

# ─── Stage 1: builder ─────────────────────────────────────────────────────
FROM node:20-alpine AS builder

WORKDIR /app

# Install deps first for better cache reuse.
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund --prefer-offline

COPY . .
RUN npm run build

# ─── Stage 2: runtime ─────────────────────────────────────────────────────
# `nginxinc/nginx-unprivileged` runs as UID 101 on port 8080 by default —
# no root needed, no capability drops required.
FROM nginxinc/nginx-unprivileged:1.27-alpine

# Replace the default server config with ours.
COPY --chown=nginx:nginx nginx.conf /etc/nginx/conf.d/default.conf

# Static assets built in stage 1.
COPY --from=builder --chown=nginx:nginx /app/dist /usr/share/nginx/html

EXPOSE 8080

# Light healthcheck — just confirm nginx is responding.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/ >/dev/null 2>&1 || exit 1

CMD ["nginx", "-g", "daemon off;"]
