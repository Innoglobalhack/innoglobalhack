import type { Draft, McId, ProcessRequest, ProcessResponse } from './types';
import { mockProcess } from './mock';

export const USE_MOCK = import.meta.env.VITE_USE_MOCK === 'true';
const API_URL = import.meta.env.VITE_API_URL ?? '/api';

export interface Timed<T> {
  data: T;
  ms: number;
}

export interface DatasetRow {
  title?: string;
  description?: string;
  categories?: string[];
}

export async function processAd(
  req: ProcessRequest,
  signal?: AbortSignal
): Promise<Timed<ProcessResponse>> {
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

export async function regenerateDraft(
  description: string,
  mcId: McId,
  title?: string
): Promise<Draft> {
  if (USE_MOCK) {
    await new Promise((resolve) => setTimeout(resolve, 400));
    const mockRes = await mockProcess({ description, mcId });
    const found = mockRes.drafts.find((d) => d.mcId === mcId);
    if (found) return found;
    throw new Error('Услуга не найдена в тексте (мок)');
  }

  const res = await fetch(`${API_URL}/regenerate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ description, mcId, title }),
  });

  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`Ошибка регенерации: ${res.status}${body ? `: ${body.slice(0, 200)}` : ''}`);
  }

  return (await res.json()) as Draft;
}

export async function fetchDataset(): Promise<DatasetRow[]> {
  if (USE_MOCK) {
    return [];
  }

  const res = await fetch(`${API_URL}/dataset`);
  if (!res.ok) {
    throw new Error(`Не удалось загрузить датасет: ${res.status}`);
  }

  return (await res.json()) as DatasetRow[];
}
