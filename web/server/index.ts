import { serve } from "@hono/node-server";
import { parseArgs } from "node:util";
import { fileURLToPath } from "node:url";
import { dirname, join, relative } from "node:path";
import { makeApp } from "./app";

const { values } = parseArgs({
  options: {
    "data-dir": { type: "string" },
    port: { type: "string", default: "0" },
  },
});

const dataDir = values["data-dir"];
const token = process.env.CURATE_TOKEN ?? "";
if (!dataDir || !token) {
  console.error("usage: CURATE_TOKEN=... tsx server/index.ts --data-dir PATH [--port N]");
  process.exit(2);
}

// serveStatic roots are resolved relative to process.cwd(); keep it relative.
const distDir = relative(process.cwd(), join(dirname(fileURLToPath(import.meta.url)), "..", "dist"));
const app = makeApp({ dataDir, token, distDir });

const server = serve(
  { fetch: app.fetch, hostname: "127.0.0.1", port: Number(values.port) },
  (info) => {
    console.log(`curate server on http://127.0.0.1:${info.port}/?token=${token}`);
  },
);

process.on("SIGTERM", () => server.close());
process.on("SIGINT", () => server.close());
