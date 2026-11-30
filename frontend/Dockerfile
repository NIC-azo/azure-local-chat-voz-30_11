FROM node:20-slim

WORKDIR /app

ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0

COPY package.json pnpm-lock.yaml* ./
RUN corepack enable && pnpm install

COPY . .

EXPOSE 5173

CMD ["pnpm", "dev"]
