import type { ProcessRequest, ProcessResponse } from './types';
import { mockProcess } from './mock';

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
const API_URL = (import.meta.env.VITE_API_URL as string | undefined) ?? '/api';

export interface Timed<T> {
  data: T;
  ms: number;
}

export async function processAd(req: ProcessRequest, signal?: AbortSignal): Promise<Timed<ProcessResponse>> {
  const t0 = performance.now();
  let data: ProcessResponse;
  if (USE_MOCK) {
    data = await mockProcess(req);
  } else {
    const res = await fetch(`${API_URL}/process`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal,
    });
    if (!res.ok) {
      const body = await res.text().catch(() => '');
      throw new Error(`Сервер ответил ${res.status}${body ? `: ${body.slice(0, 200)}` : ''}`);
    }
    data = (await res.json()) as ProcessResponse;
    if (!data || !Array.isArray(data.drafts)) throw new Error('Ответ без поля drafts');
  }
  return { data, ms: Math.round(performance.now() - t0) };
}
