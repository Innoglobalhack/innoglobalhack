import type { ReactNode } from 'react';
import type { Evidence, McId, Rejection } from '../api/types';
import { CATEGORIES } from '../data/categories';

interface Span {
  start: number;
  end: number;
  mcId: McId;
  rejected: boolean;
}

/** Находит цитаты в тексте и строит непересекающиеся отрезки (длинные цитаты в приоритете). */
function buildSpans(text: string, evidence: Evidence[], rejected: Rejection[]): Span[] {
  const lower = text.toLowerCase();
  const candidates: Span[] = [];
  const add = (quote: string, mcId: McId, isRejected: boolean) => {
    const q = quote.trim().toLowerCase();
    if (q.length < 2) return;
    let from = 0;
    for (;;) {
      const i = lower.indexOf(q, from);
      if (i < 0) break;
      candidates.push({ start: i, end: i + q.length, mcId, rejected: isRejected });
      from = i + q.length;
    }
  };
  rejected.forEach((r) => add(r.quote, r.mcId, true));
  evidence.forEach((e) => add(e.quote, e.mcId, false));

  candidates.sort((a, b) => b.end - b.start - (a.end - a.start));
  const taken: Span[] = [];
  for (const c of candidates) {
    if (taken.every((t) => c.end <= t.start || c.start >= t.end)) taken.push(c);
  }
  return taken.sort((a, b) => a.start - b.start);
}

interface Props {
  text: string;
  evidence?: Evidence[];
  rejected?: Rejection[];
}

export function HighlightedText({ text, evidence = [], rejected = [] }: Props) {
  const spans = buildSpans(text, evidence, rejected);
  const parts: ReactNode[] = [];
  let pos = 0;
  spans.forEach((s, i) => {
    if (s.start > pos) parts.push(text.slice(pos, s.start));
    const cat = CATEGORIES[s.mcId];
    const fragment = text.slice(s.start, s.end);
    parts.push(
      s.rejected ? (
        <span key={i} className="neg" title={`${cat.id} ${cat.name}: отклонено`}>
          {fragment}
        </span>
      ) : (
        <mark
          key={i}
          title={`${cat.id} ${cat.name}`}
          style={{ background: cat.tint, boxShadow: `inset 0 -2px 0 ${cat.color}` }}
        >
          {fragment}
        </mark>
      ),
    );
    pos = s.end;
  });
  if (pos < text.length) parts.push(text.slice(pos));
  return <p className="description">{parts}</p>;
}
