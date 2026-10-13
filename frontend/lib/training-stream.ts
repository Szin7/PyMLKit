import type { Config, TrainingEvent } from "./types";
export async function train(
  config: Config,
  onEvent: (event: TrainingEvent) => void,
  signal: AbortSignal,
) {
  const response = await fetch("/api/train", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
    signal,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(
      typeof body.detail === "string"
        ? body.detail
        : `Training request rejected (${response.status}).`,
    );
  }
  if (!response.body)
    throw new Error("This browser did not provide a response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = pending.indexOf("\n\n")) >= 0) {
        const block = pending.slice(0, boundary);
        pending = pending.slice(boundary + 2);
        for (const line of block.split("\n"))
          if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)));
      }
    }
  } finally {
    reader.releaseLock();
  }
}
