// Pipeline state comes from Python (`personalised-agents status --json`);
// the server never derives it from data/ itself. The runner is injectable
// so tests never start Python.
import { spawn } from "node:child_process";

export type Runner = (
  cmd: string,
  args: string[],
  options: { cwd: string; env: NodeJS.ProcessEnv },
) => Promise<{ code: number | null; stdout: string; stderr: string }>;

export const runCommand: Runner = (cmd, args, options) =>
  new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { cwd: options.cwd, env: options.env, stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (chunk) => (stdout += chunk));
    child.stderr.on("data", (chunk) => (stderr += chunk));
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, stdout, stderr }));
  });

export interface StatusOptions {
  python: string;
  repoRoot: string;
  env?: NodeJS.ProcessEnv;
  run?: Runner;
}

export function makeStatusProvider(options: StatusOptions): () => Promise<unknown> {
  const run = options.run ?? runCommand;
  return async () => {
    const result = await run(
      options.python,
      ["-m", "personalised_agents.cli", "status", "--json"],
      { cwd: options.repoRoot, env: options.env ?? process.env },
    );
    if (result.code !== 0) {
      // The last line names the error; the one before it is often a traceback caret line.
      const last = result.stderr.trim().split("\n").at(-1) ?? "";
      throw new Error(`status failed (exit ${result.code}): ${last}`);
    }
    if (!result.stdout.trim()) throw new Error(`status printed nothing (exit ${result.code})`);
    return JSON.parse(result.stdout);
  };
}
