const token = new URLSearchParams(window.location.search).get("token") ?? "";

async function request(path: string, init: RequestInit = {}) {
  const res = await fetch(path, {
    ...init,
    headers: { "X-Curate-Token": token, ...(init.headers ?? {}) },
  });
  if (!res.ok) {
    // Prefer the server's own message ({error}) over a bare status code.
    const body = await res.json().catch(() => null);
    const detail = typeof body?.error === "string" ? `: ${body.error}` : "";
    throw new Error(`${init.method ?? "GET"} ${path} -> ${res.status}${detail}`);
  }
  return res.json();
}

export const getJson = (path: string) => request(path);
export const postJson = (path: string, body: unknown) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
