export async function getJSON<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api${path}`, { signal, cache: "no-store" });
  if (!response.ok)
    throw new Error(
      `API returned ${response.status}. Is FastAPI running on port 8000?`,
    );
  return response.json();
}
