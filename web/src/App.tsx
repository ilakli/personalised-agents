import { useState } from "react";

export type Mode = "domains" | "pages";

export function App() {
  const [mode, setMode] = useState<Mode>("domains");
  return (
    <div className="shell">
      <div className="tabs">
        {(["domains", "pages"] as Mode[]).map((m) => (
          <button key={m} className={m === mode ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
      </div>
      <ModeView key={mode} mode={mode} />
    </div>
  );
}

function ModeView({ mode }: { mode: Mode }) {
  return <p className="meta">mode: {mode} (review UI lands in the next task)</p>;
}
