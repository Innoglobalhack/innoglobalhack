/** Идентификаторы микрокатегорий кейса. */
export type McId = 101 | 102 | 103 | 104 | 105 | 106;

export type TargetMcId = Exclude<McId, 101>;

const MC_ID_SET: ReadonlySet<number> = new Set([101, 102, 103, 104, 105, 106]);

export function isMcId(v: unknown): v is McId {
  return typeof v === 'number' && MC_ID_SET.has(v);
}

/** Для <select> и подобных мест, где значение приходит строкой. */
export function parseMcId(v: unknown): McId | null {
  if (isMcId(v)) return v;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    if (isMcId(n)) return n;
  }
  return null;
}

/** Вход решения — по постановке задачи. */
export interface ProcessRequest {
  description: string;
  mcId: McId;
  /** Необязательно, вне контракта: модель обучалась на title + description и с ним точнее. */
  title?: string;
}

/** Черновик — по постановке задачи; title/text = null, если генерация не реализована. */
export interface Draft {
  mcId: TargetMcId;
  title: string | null;
  text: string | null;
}

/**
 * Необязательные поля для интерфейса (не входят в обязательный контракт).
 * Бэкенд может их не отдавать — тогда подсветки и пояснений просто не будет.
 */
export interface Evidence {
  mcId: TargetMcId;
  /** Точная цитата из description. */
  quote: string;
}

export interface Meta {
  classifier: string;
  generator: string;
  ms: number;
  security?: string;
}

export interface ProcessResponse {
  drafts: Draft[];
  evidence?: Evidence[];
  /** Уверенность по TargetMcId, 0..1. */
  scores?: Partial<Record<TargetMcId, number>>;
  injections?: string[];
  meta?: Meta;
}
