/** Идентификаторы микрокатегорий кейса. */
export type McId = 101 | 102 | 103 | 104 | 105 | 106;

/** Вход решения — по постановке задачи. */
export interface ProcessRequest {
  description: string;
  mcId: McId;
}

/** Черновик — по постановке задачи; title/text = null, если генерация не реализована. */
export interface Draft {
  mcId: McId;
  title: string | null;
  text: string | null;
}

/**
 * Необязательные поля для интерфейса (не входят в обязательный контракт).
 * Бэкенд может их не отдавать — тогда подсветки и пояснений просто не будет.
 */
export interface Evidence {
  mcId: McId;
  /** Точная цитата из description. */
  quote: string;
}

export interface Rejection {
  mcId: McId;
  quote: string;
  reason: string;
}

export interface ProcessResponse {
  drafts: Draft[];
  evidence?: Evidence[];
  rejected?: Rejection[];
  /** Уверенность по mcId, 0..1. */
  scores?: Partial<Record<McId, number>>;
}
