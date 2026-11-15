import { useState, useRef, useEffect, ChangeEvent } from 'react';
import type { McId, TargetMcId, Draft } from '../api/types';
import { processAd } from '../api/client';
import { parquetReadObjects } from 'hyparquet';
import { CATEGORIES } from '../data/categories';
import { parseCSV } from '../utils/csv';

interface Props {
  onClose: () => void;
  initialData?:
    { description: string; mcId: number; expected: TargetMcId[]; title?: string }[] | null;
  onLoadSingleAd: (title: string, description: string, mcId: number) => void;
}

interface Stats {
  total: number;
  processed: number;
  found: number;
  empty: number;
  errors: number;
  categories: Record<number, number>;
  timeMs: number;
  tp: number;
  fp: number;
  fn: number;
  f1Score: number;
  hasGroundTruth: boolean;
}

interface BatchResult {
  index: number;
  description: string;
  drafts: Draft[];
}

interface ParquetRow {
  title?: string;
  description?: string;
  categories?: string[];
}

interface JsonRow {
  title?: string;
  description?: string;
  mcId?: number;
  found_microcategories?: { mcId: TargetMcId }[];
}

export function BatchProcessModal({ onClose, initialData, onLoadSingleAd }: Props) {
  const [status, setStatus] = useState<'idle' | 'loading' | 'done'>('idle');
  const [progress, setProgress] = useState(0);
  const [stats, setStats] = useState<Stats | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [resultsData, setResultsData] = useState<BatchResult[]>([]);

  const processItems = async (
    items: { description: string; mcId: number; expected: TargetMcId[]; title?: string }[]
  ) => {
    if (!items || items.length === 0) return;

    setStatus('loading');
    setProgress(0);
    const startTime = performance.now();

    const currentStats: Stats = {
      total: items.length,
      processed: 0,
      found: 0,
      empty: 0,
      errors: 0,
      categories: { 102: 0, 103: 0, 104: 0, 105: 0, 106: 0 },
      timeMs: 0,
      tp: 0,
      fp: 0,
      fn: 0,
      f1Score: 0,
      hasGroundTruth: false,
    };

    const results: BatchResult[] = [];

    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      let itemDrafts: Draft[] = [];
      try {
        const { data } = await processAd({
          description: item.description,
          mcId: item.mcId as McId,
          title: item.title || undefined,
        });

        itemDrafts = data.drafts;

        currentStats.processed++;
        const predIds = data.drafts.map((d) => Number(d.mcId));
        const expectedIds = item.expected.map((id) => Number(id));

        if (expectedIds.length > 0) {
          currentStats.hasGroundTruth = true;
          const truePositives = predIds.filter((id) => expectedIds.includes(id)).length;
          currentStats.tp += truePositives;
          currentStats.fp += predIds.length - truePositives;
          currentStats.fn += expectedIds.filter((id) => !predIds.includes(id)).length;
        }
        if (data.drafts.length > 0) {
          currentStats.found++;
          data.drafts.forEach((d) => {
            if (currentStats.categories[d.mcId] !== undefined) {
              currentStats.categories[d.mcId]++;
            }
          });
        } else {
          currentStats.empty++;
        }
      } catch {
        currentStats.errors++;
      }

      results.push({
        index: i + 1,
        description: item.description,
        drafts: itemDrafts,
      });

      if (i % Math.max(1, Math.floor(items.length / 100)) === 0) {
        setProgress(Math.round(((i + 1) / items.length) * 100));
      }
    }

    currentStats.timeMs = Math.round(performance.now() - startTime);
    const denom = 2 * currentStats.tp + currentStats.fp + currentStats.fn;
    currentStats.f1Score = denom === 0 ? 0 : (2 * currentStats.tp) / denom;

    setStats(currentStats);
    setResultsData(results);
    setStatus('done');
  };

  useEffect(() => {
    if (initialData && initialData.length > 0) {
      Promise.resolve().then(() => processItems(initialData));
    }
  }, [initialData]);

  // 3. ОБРАБОТКА ФАЙЛА (ТЕПЕРЬ ПРОСТО ПАРСИТ И ВЫЗЫВАЕТ PROCESS_ITEMS)
  const handleFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    try {
      const text = await file.text();
      let items: { description: string; mcId: number; expected: TargetMcId[]; title?: string }[] =
        [];

      if (file.name.endsWith('.parquet')) {
        const arrayBuffer = await file.arrayBuffer();
        const data = await parquetReadObjects({ file: arrayBuffer });
        const catNameToId: Record<string, TargetMcId> = {};
        (Object.keys(CATEGORIES) as unknown as string[]).forEach((id) => {
          const numId = Number(id) as McId;
          if (numId !== 101) catNameToId[CATEGORIES[numId].name] = numId as TargetMcId;
        });
        items = (data as ParquetRow[]).map((row) => {
          const cats: string[] = row.categories || [];
          const expected = cats
            .map((cName) => catNameToId[cName])
            .filter((id): id is TargetMcId => id !== undefined);

          return { description: row.description || '', mcId: 101, expected, title: row.title };
        });
      } else if (file.name.endsWith('.jsonl')) {
        const lines = text.split('\n').filter((l) => l.trim());
        items = lines.map((line) => {
          const obj = JSON.parse(line);
          return {
            description: obj.description || '',
            mcId: obj.mcId || 101,
            expected: (obj.found_microcategories || []).map((m: { mcId: TargetMcId }) => m.mcId),
          };
        });
      } else if (file.name.endsWith('.json')) {
        const parsed = JSON.parse(text);
        const arr = Array.isArray(parsed) ? parsed : [parsed];
        items = (arr as JsonRow[]).map((obj) => ({
          description: obj.description || '',
          mcId: obj.mcId || 101,
          expected: (obj.found_microcategories || []).map((m) => m.mcId),
        }));
      } else if (file.name.endsWith('.csv')) {
        const rows = parseCSV(text);
        if (rows.length < 2) {
          alert('Файл пуст или не содержит данных');
          setStatus('idle');
          return;
        }

        const headers = rows[0].map((h) => h.trim().toLowerCase());
        const descIdx =
          headers.indexOf('description') !== -1
            ? headers.indexOf('description')
            : headers.indexOf('descriptions');
        const titleIdx = headers.indexOf('title');
        const catsIdx = headers.indexOf('microcats');

        if (descIdx === -1) {
          alert('В CSV файле не найдена колонка "description" или "descriptions"');
          return;
        }

        items = rows.slice(1).map((row) => {
          let expected: TargetMcId[] = [];

          if (catsIdx !== -1 && row[catsIdx]) {
            try {
              const parsed = JSON.parse(row[catsIdx]);
              if (Array.isArray(parsed)) {
                expected = parsed
                  .map(Number)
                  .filter((id): id is TargetMcId => [102, 103, 104, 105, 106].includes(id));
              }
            } catch {
              try {
                const parsedArray = row[catsIdx].replace(/\[|\]/g, '').split(',');
                expected = parsedArray
                  .map((s: string) => Number(s.trim()))
                  .filter((id): id is TargetMcId => [102, 103, 104, 105, 106].includes(id));
              } catch {
                console.warn('Не удалось распарсить microcats:', row[catsIdx]);
              }
            }
          }

          return {
            title: titleIdx !== -1 && row[titleIdx] ? row[titleIdx] : undefined,
            description: row[descIdx] || '', // Берем текст как есть
            mcId: 101,
            expected,
          };
        });
      } else {
        alert('Неизвестный формат файла');
        setStatus('idle');
        return;
      }

      if (items.length === 0) {
        alert('Файл пуст или не содержит данных');
        setStatus('idle');
        return;
      }

      if (items.length === 1) {
        const item = items[0];
        onLoadSingleAd(item.title || 'Без названия', item.description, item.mcId);
        return;
      }

      processItems(items);
    } catch {
      alert('Ошибка при чтении файла. Проверьте формат.');
      setStatus('idle');
    }
  };

  const downloadJSON = () => {
    const blob = new Blob([JSON.stringify({ results: resultsData }, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'batch_results.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadCSV = () => {
    const headers = 'testcase,microcats,descriptions\n';
    const escapeCSV = (str: string) => `"${str.replace(/"/g, '""')}"`;

    const rows = resultsData
      .map((r) => {
        const testcaseId = `case-${String(r.index).padStart(3, '0')}`;
        const microcatsStr = JSON.stringify(r.drafts.map((d) => d.mcId));
        const descriptionsStr = JSON.stringify(r.drafts.map((d) => d.text || ''));
        return `${escapeCSV(testcaseId)},${escapeCSV(microcatsStr)},${escapeCSV(descriptionsStr)}`;
      })
      .join('\n');
    const blob = new Blob(['\uFEFF' + headers + rows], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'batch_results.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const getDonutStyle = () => {
    if (!stats || stats.found === 0) return '#eee';
    const c = stats.categories;
    const total = c[102] + c[103] + c[104] + c[105] + c[106];
    if (total === 0) return '#eee';

    const p1 = (c[102] / total) * 100;
    const p2 = p1 + (c[103] / total) * 100;
    const p3 = p2 + (c[104] / total) * 100;
    const p4 = p3 + (c[105] / total) * 100;

    return `conic-gradient(
      ${CATEGORIES[102].color} 0% ${p1}%, 
      ${CATEGORIES[103].color} ${p1}% ${p2}%, 
      ${CATEGORIES[104].color} ${p2}% ${p3}%, 
      ${CATEGORIES[105].color} ${p3}% ${p4}%,
      ${CATEGORIES[106].color} ${p4}% 100%
    )`;
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="preview-container batch-modal" onClick={(e) => e.stopPropagation()}>
        <div className="preview-tabs">
          <h2 style={{ margin: 0, fontSize: '20px' }}>Пакетная обработка</h2>
          <button className="preview-close" onClick={onClose}>
            ✕
          </button>
        </div>

        {status === 'idle' && (
          <div className="batch-dropzone" onClick={() => fileInputRef.current?.click()}>
            <svg
              width="48"
              height="48"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              style={{ marginBottom: '16px' }}
            >
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="17 8 12 3 7 8" />
              <line x1="12" y1="3" x2="12" y2="15" />
            </svg>
            <p className="bold">Нажмите, чтобы загрузить файл</p>
            <p className="muted text-center" style={{ marginTop: '8px', lineHeight: 1.5 }}>
              Форматы: .json, .jsonl, .csv, .parquet
              <br />
              Для расчета точности (F1) файл
              <br />
              должен содержать поле <b>found_microcategories</b>
            </p>
            <input
              type="file"
              accept=".json,.jsonl,.csv,.parquet"
              style={{ display: 'none' }}
              ref={fileInputRef}
              onChange={handleFile}
            />
          </div>
        )}

        {status === 'loading' && (
          <div style={{ padding: '40px 20px', textAlign: 'center' }}>
            <h3 style={{ marginBottom: '16px' }}>Анализ данных...</h3>
            <div className="progress-bar-bg">
              <div className="progress-bar-fill" style={{ width: `${progress}%` }} />
            </div>
            <p className="muted" style={{ marginTop: '12px' }}>
              {progress}% завершено
            </p>
          </div>
        )}

        {status === 'done' && stats && (
          <div className="batch-stats-dashboard">
            <div className="stats-grid">
              <div className="stat-card">
                <div className="stat-value">{stats.total}</div>
                <div className="stat-label">Объявлений</div>
              </div>

              {/* КАРТОЧКА MICRO-F1 С ПРОВЕРКОЙ */}
              <div
                className="stat-card"
                style={{ background: stats.hasGroundTruth ? '#e6f9ed' : '#f2f1f0' }}
              >
                <div
                  className="stat-value"
                  style={{ color: stats.hasGroundTruth ? '#007a35' : '#707070' }}
                >
                  {stats.hasGroundTruth ? `${(stats.f1Score * 100).toFixed(1)}%` : '—'}
                </div>
                <div
                  className="stat-label"
                  style={{ color: stats.hasGroundTruth ? '#007a35' : '#707070' }}
                >
                  {stats.hasGroundTruth ? 'Micro-F1' : 'Нет эталона'}
                </div>
              </div>

              <div className="stat-card">
                <div className="stat-value" style={{ color: '#0068b3' }}>
                  {Math.round(stats.total / (stats.timeMs / 1000))}
                </div>
                <div className="stat-label">Объявл/сек</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {stats.timeMs > 1000
                    ? `${(stats.timeMs / 1000).toFixed(1)} с`
                    : `${stats.timeMs} мс`}
                </div>
                <div className="stat-label">Время</div>
              </div>
            </div>

            <div className="donut-container">
              <div className="donut-chart" style={{ background: getDonutStyle() }}>
                <div className="donut-hole">
                  <span className="donut-total">{stats.found}</span>
                  <span className="donut-label">с услугами</span>
                </div>
              </div>
            </div>

            <h3 style={{ marginTop: '16px', marginBottom: '12px' }}>Найденные микрокатегории</h3>
            <div className="stats-bars">
              {(Object.entries(stats.categories) as [string, number][]).map(([id, count]) => {
                const mcId = Number(id) as McId;
                const percentage = stats.found > 0 ? Math.round((count / stats.found) * 100) : 0;
                return (
                  <div key={id} className="stat-bar-row">
                    <div className="stat-bar-label">
                      <span className="dot" style={{ background: CATEGORIES[mcId].color }} />
                      {CATEGORIES[mcId].short}
                    </div>
                    <div className="stat-bar-track">
                      <div
                        className="stat-bar-fill"
                        style={{ width: `${percentage}%`, background: CATEGORIES[mcId].color }}
                      />
                    </div>
                    <div className="stat-bar-value">{count} шт.</div>
                  </div>
                );
              })}
            </div>

            <div className="row" style={{ marginTop: '24px', gap: '12px' }}>
              <button className="btn btn-primary" style={{ flex: 1 }} onClick={onClose}>
                Отлично!
              </button>
              <button className="btn btn-soft" onClick={downloadJSON} title="Скачать полный JSON">
                JSON
              </button>
              <button
                className="btn btn-soft"
                onClick={downloadCSV}
                title="Скачать таблицу для Excel"
              >
                CSV
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
