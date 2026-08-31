const token = new URLSearchParams(window.location.search).get("token") ?? "";

async function request(path: string, init: RequestInit = {}) {
  const res = await fetch(path, {
    ...init,
    headers: { "X-Curate-Token": token, ...(init.headers ?? {}) },
  });
  if (!res.ok)
    throw new Error(`${init.method ?? "GET"} ${path} -> ${res.status}`);
  return res.json();
}

export const getJson = (path: string) => request(path);
export const postJson = (path: string, body: unknown) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
