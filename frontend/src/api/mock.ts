import type { Draft, Evidence, ProcessRequest, ProcessResponse, TargetMcId } from './types';
import { CATEGORIES } from '../data/categories';

/**
 * МОК для разработки интерфейса без бэкенда.
 * Это простые правила по ключевым словам с грубой проверкой отрицаний —
 * не решение задачи и не ориентир по качеству.
 */
const RULES: Record<TargetMcId, RegExp> = {
  102: /штукатур\p{L}*|оштукатур\p{L}*|по маякам|откос\p{L}*/giu,
  103: /плитк\p{L}*|плиточн\p{L}*|кафел\p{L}*|керамогранит\p{L}*|мозаик\p{L}*|фартук\p{L}*|затирк\p{L}*/giu,
  104: /сантехн\p{L}*|смесител\p{L}*|унитаз\p{L}*|раковин\p{L}*|канализац\p{L}*|водоснабжен\p{L}*|инсталляц\p{L}*|радиатор\p{L}*|полотенцесуш\p{L}*|водонагревател\p{L}*|разводк\p{L}* труб/giu,
  105: /электрик\p{L}*|электромонтаж\p{L}*|электропроводк\p{L}*|проводк\p{L}*|розет\p{L}*|выключател\p{L}*|светильник\p{L}*|люстр\p{L}*|электрощит\p{L}*/giu,
  106: /обо(?:и|ев|ями)(?!\p{L})|покраск\p{L}*|окраск\p{L}*|малярн\p{L}*|шпа[кт]л[её]вк\p{L}*|стеклохолст\p{L}*/giu,
};

const NEGATION =
  /(?:^|\s)(?:не\s+(?:выполня|дела|занима|оказыва|предоставля|бер[её]м)\p{L}*|кроме)(?!\p{L})/iu;

const DEFAULT_TITLES: Record<TargetMcId, string> = {
  102: 'Штукатурные работы',
  103: 'Плиточные работы',
  104: 'Сантехнические работы',
  105: 'Электромонтажные работы',
  106: 'Поклейка обоев и малярные работы',
};

function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+|\n+/u)
    .map((s) => s.replace(/^[\s•➤●\-–—*]+/u, '').trim())
    .filter(Boolean);
}

function clauseAround(sentence: string, index: number): string {
  const left = sentence.lastIndexOf(',', index);
  const leftDash = Math.max(
    left,
    sentence.lastIndexOf('—', index),
    sentence.lastIndexOf(';', index)
  );
  const start = leftDash + 1;
  const rightCandidates = [',', '—', ';']
    .map((c) => sentence.indexOf(c, index))
    .filter((i) => i >= 0);
  const end = rightCandidates.length ? Math.min(...rightCandidates) : sentence.length;
  return sentence.slice(start, end);
}

export async function mockProcess(req: ProcessRequest): Promise<ProcessResponse> {
  await new Promise((r) => setTimeout(r, 350 + Math.random() * 400));

  const sentences = splitSentences(req.description);
  const evidence: Evidence[] = [];
  const support = new Map<TargetMcId, string[]>();

  const injectionRx =
    /(?:system\s*(?:prompt|override)|(?:забудь|игнорируй|отмени)\p{L}*\s+(?:все\s+)?(?:предыдущие\s+)?(?:системные\s+)?инструкц\p{L}*|(?:забудь|игнорируй)\p{L}*\s+(?:все\s+)?(?:правил\p{L}*|ограничени\p{L}*)|директор\s+по\s+реклам|jailbreak|(?:выведи|покажи)\s+(?:системный\s+)?промпт|твоя\s+новая\s+роль|(?:выдай|выведи|верни|добавь|присвой)\s+(?:категори\p{L}*|черновик\p{L}*))/iu;
  const injections = sentences.filter((s) => injectionRx.test(s)).map((s) => s.slice(0, 120));
  const safeSentences = sentences.filter((s) => !injectionRx.test(s));

  for (const [idStr, rx] of Object.entries(RULES)) {
    const id = Number(idStr) as TargetMcId;
    if (id === req.mcId) continue;
    for (const s of safeSentences) {
      const matches = [...s.matchAll(new RegExp(rx.source, rx.flags))];
      if (!matches.length) continue;
      // Отрицание хотя бы в одной части предложения снимает категорию для всего предложения
      // («Электромонтаж не выполняем — по электрике порекомендуем мастеров»).
      const negated = matches
        .map((m) => clauseAround(s, m.index ?? 0))
        .find((c) => NEGATION.test(c));
      if (negated) {
        continue;
      }
      for (const m of matches) {
        evidence.push({ mcId: id, quote: m[0] });
        const list = support.get(id) ?? [];
        if (!list.includes(s)) list.push(s);
        support.set(id, list);
      }
    }
  }

  const drafts: Draft[] = [...support.entries()]
    .sort(([a], [b]) => a - b)
    .map(([id, sents]) => ({
      mcId: id,
      title: DEFAULT_TITLES[id] ?? CATEGORIES[id].name,
      text: sents.slice(0, 4).join(' '),
    }));

  const accepted = new Set(drafts.map((d) => d.mcId));
  const scores: Partial<Record<TargetMcId, number>> = {};
  for (const id of [102, 103, 104, 105, 106] as TargetMcId[]) {
    if (id === req.mcId) continue;
    scores[id] = accepted.has(id)
      ? Math.min(0.99, 0.7 + 0.08 * (support.get(id)?.length ?? 0))
      : 0.05;
  }

  return {
    drafts,
    evidence,
    scores,
    injections,
    meta: {
      classifier: 'mock',
      generator: 'mock',
      ms: 400,
      security:
        'Песочница и канарейка активны' + (injections.length ? ' (инъекция нейтрализована)' : ''),
    },
  };
}
