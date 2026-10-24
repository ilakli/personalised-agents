// Which API keys are set — never their values.
export const KEY_ENV = {
  anthropic: "ANTHROPIC_API_KEY",
  together: "TOGETHER_API_KEY",
  openai: "OPENAI_API_KEY",
} as const;

export type KeyName = keyof typeof KEY_ENV;

export function keyPresence(env: NodeJS.ProcessEnv): Record<KeyName, "env" | null> {
  const presence = {} as Record<KeyName, "env" | null>;
  for (const [name, variable] of Object.entries(KEY_ENV) as [KeyName, string][]) {
    presence[name] = (env[variable] ?? "").trim() ? "env" : null;
  }
  return presence;
}
