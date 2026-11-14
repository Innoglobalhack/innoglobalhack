import { useState, useRef } from 'react';
import type { McId } from '../api/types';
import { processAd } from '../api/client';
import { CATEGORIES } from '../data/categories';

interface Props {
  onClose: () => void;
}

interface Stats {
  total: number;
  processed: number;
  found: number;
  empty: number;
  errors: number;
  categories: Record<number, number>;
  timeMs: number;
}

export function BatchProcessModal({ onClose }: Props) {
  const [status, setStatus] = useState<'idle' | 'loading' | 'done'>('idle');
  const [progress, setProgress] = useState(0);
  const [stats, setStats] = useState<Stats | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setStatus('loading');
    setProgress(0);
    const startTime = performance.now();

    try {
      const text = await file.text();
      let items: { description: string; mcId: number }[] = [];

      if (file.name.endsWith('.json')) {
        const parsed = JSON.parse(text);
        items = Array.isArray(parsed) ? parsed : [parsed];
      } else if (file.name.endsWith('.csv')) {
        const lines = text.split(/\r?\n/).filter((l) => l.trim());
        const startIdx = lines[0].toLowerCase().includes('title') ? 1 : 0;
        items = lines.slice(startIdx).map((line) => {
          const comma = line.indexOf(',');
          return {
            description: comma !== -1 ? line.slice(comma + 1).trim() : line.trim(),
            mcId: 101,
          };
        });
      }

      const currentStats: Stats = {
        total: items.length,
        processed: 0,
        found: 0,
        empty: 0,
        errors: 0,
        categories: { 102: 0, 103: 0, 104: 0, 105: 0, 106: 0 },
        timeMs: 0,
      };

      const results = [];

      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        try {
          const { data } = await processAd({
            description: item.description,
            mcId: item.mcId as McId,
          });

          currentStats.processed++;
          if (data.drafts.length > 0) {
            currentStats.found++;
            data.drafts.forEach((d) => {
              if (currentStats.categories[d.mcId] !== undefined) {
                currentStats.categories[d.mcId]++;
              }
            });
            results.push({ index: i + 1, description: item.description, drafts: data.drafts });
          } else {
            currentStats.empty++;
          }
        } catch {
          currentStats.errors++;
        }

        setProgress(Math.round(((i + 1) / items.length) * 100));
      }

      currentStats.timeMs = Math.round(performance.now() - startTime);
      setStats(currentStats);

      const blob = new Blob([JSON.stringify({ results }, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'batch_results.json';
      a.click();
      URL.revokeObjectURL(url);

      setStatus('done');
    } catch {
      alert('Ошибка при чтении файла. Проверьте формат.');
      setStatus('idle');
    }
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
            <p className="muted text-center">
              Поддерживаются форматы .csv и .json
              <br />
              Файл должен содержать колонки title и description
            </p>
            <input
              type="file"
              accept=".json,.csv"
              style={{ display: 'none' }}
              ref={fileInputRef}
              onChange={handleFile}
            />
          </div>
        )}

        {status === 'loading' && (
          <div style={{ padding: '40px 20px', textAlign: 'center' }}>
            <h3 style={{ marginBottom: '16px' }}>Обработка данных...</h3>
            <div className="progress-bar-bg">
              <div className="progress-bar-fill" style={{ width: `${progress}%` }} />
            </div>
            <p className="muted" style={{ marginTop: '12px' }}>
              {progress}% завершено
            </p>
            <p className="small muted">Пожалуйста, не закрывайте окно</p>
          </div>
        )}

        {status === 'done' && stats && (
          <div className="batch-stats-dashboard">
            <div className="stats-grid">
              <div className="stat-card">
                <div className="stat-value">{stats.total}</div>
                <div className="stat-label">Всего объявлений</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">
                  {stats.timeMs > 1000
                    ? `${(stats.timeMs / 1000).toFixed(1)} с`
                    : `${stats.timeMs} мс`}
                </div>
                <div className="stat-label">Затрачено времени</div>
              </div>
              <div className="stat-card">
                <div className="stat-value" style={{ color: '#00C853' }}>
                  {stats.found}
                </div>
                <div className="stat-label">С найденными услугами</div>
              </div>
              <div className="stat-card">
                <div className="stat-value">{stats.empty}</div>
                <div className="stat-label">Без доп. услуг</div>
              </div>
            </div>

            <h3 style={{ marginTop: '24px', marginBottom: '12px' }}>Найденные микрокатегории</h3>
            <div className="stats-bars">
              {(Object.entries(stats.categories) as [string, number][]).map(([id, count]) => {
                const mcId = Number(id) as McId;
                const percentage = stats.found > 0 ? Math.round((count / stats.found) * 100) : 0;
                return (
                  <div key={id} className="stat-bar-row">
                    <div className="stat-bar-label">
                      <span className="dot" style={{ background: CATEGORIES[mcId].color }} />
                      {CATEGORIES[mcId].name}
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

            <p className="muted small" style={{ marginTop: '24px', textAlign: 'center' }}>
              Итоговый JSON с результатами уже скачан на ваш компьютер.
            </p>
            <button className="btn btn-primary" style={{ marginTop: '16px' }} onClick={onClose}>
              Отлично!
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
