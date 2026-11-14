import type { ReactNode } from 'react';
import type { Evidence, McId } from '../api/types';
import { CATEGORIES } from '../data/categories';

interface Span {
  start: number;
  end: number;
  mcId: McId;
}

/** Находит цитаты в тексте и строит непересекающиеся отрезки (длинные цитаты в приоритете). */
function buildSpans(text: string, evidence: Evidence[]): Span[] {
  const lower = text.toLowerCase();
  const candidates: Span[] = [];
  const add = (quote: string, mcId: McId) => {
    const q = quote.trim().toLowerCase();
    if (q.length < 2) return;
    let from = 0;
    for (;;) {
      const i = lower.indexOf(q, from);
      if (i < 0) break;
      candidates.push({ start: i, end: i + q.length, mcId });
      from = i + q.length;
    }
  };
  evidence.forEach((e) => add(e.quote, e.mcId));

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
}

export function HighlightedText({ text, evidence = [] }: Props) {
  const spans = buildSpans(text, evidence);
  const parts: ReactNode[] = [];
  let pos = 0;
  spans.forEach((s, i) => {
    if (s.start > pos) parts.push(text.slice(pos, s.start));
    const cat = CATEGORIES[s.mcId];
    const fragment = text.slice(s.start, s.end);
    parts.push(
      <mark
        key={i}
        title={`${cat.id} ${cat.name}`}
        style={{ background: cat.tint, boxShadow: `inset 0 -2px 0 ${cat.color}` }}
      >
        {fragment}
      </mark>
    );
    pos = s.end;
  });
  if (pos < text.length) parts.push(text.slice(pos));
  return <p className="description">{parts}</p>;
}
