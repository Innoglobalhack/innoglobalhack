import { useState } from 'react';
import type { Draft } from '../api/types';
import { CATEGORIES } from '../data/categories';
import { PreviewModal } from './PreviewModal';

interface Props {
  draft: Draft;
  score?: number;
  isApproved: boolean;
  onChange: (d: Draft) => void;
  onRemove: () => void;
  onRegenerate: () => Promise<void>;
  onToggleApprove: () => void;
}

export function DraftCard({
  draft,
  score,
  isApproved,
  onChange,
  onRemove,
  onRegenerate,
  onToggleApprove,
}: Props) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(draft.title ?? '');
  const [text, setText] = useState(draft.text ?? '');
  const cat = CATEGORIES[draft.mcId];
  const titleId = `draft-title-${draft.mcId}`;
  const textId = `draft-text-${draft.mcId}`;
  const [showPreview, setShowPreview] = useState(false);
  const [isRegenerating, setIsRegenerating] = useState(false);
  const [regenError, setRegenError] = useState<string | null>(null);
  const [collapsed, setCollapsed] = useState(true);

  const [prevDraft, setPrevDraft] = useState(draft);
  if (draft !== prevDraft) {
    setPrevDraft(draft);
    if (!editing) {
      setTitle(draft.title ?? '');
      setText(draft.text ?? '');
    }
  }

  const save = () => {
    onChange({ ...draft, title: title.trim() || null, text: text.trim() || null });
    setEditing(false);
  };

  const cancel = () => {
    setTitle(draft.title ?? '');
    setText(draft.text ?? '');
    setEditing(false);
  };

  const handleRegenerate = async () => {
    setIsRegenerating(true);
    try {
      await onRegenerate();
    } catch (e) {
      setRegenError((e as Error).message || 'Не удалось обновить текст');
    } finally {
      setIsRegenerating(false);
    }
  };

  return (
    <article className={`card draft ${isApproved ? 'draft-approved' : ''}`}>
      <div
        className="draft-head"
        style={{ background: cat.tint, cursor: 'pointer' }}
        onClick={() => setCollapsed(!collapsed)}
      >
        <span className="draft-cat">
          <span className="dot" style={{ background: cat.color }} />
          {cat.id} {cat.name}
        </span>
        <div className="row" style={{ gap: '8px' }}>
          {isApproved && (
            <span className="confidence-badge" style={{ background: '#00C853', color: '#fff' }}>
              Одобрено
            </span>
          )}
          {score !== undefined && !isApproved && (
            <span className="confidence-badge">{Math.round(score * 100)}% совпадение</span>
          )}
          <svg
            className="chevron-icon"
            style={{ transform: collapsed ? 'rotate(0deg)' : 'rotate(180deg)' }}
            width="16"
            height="16"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M6 9l6 6 6-6" />
          </svg>
        </div>
      </div>

      {!collapsed && (
        <div className="draft-body">
          {editing ? (
            <>
              <label htmlFor={titleId} className="label">
                Заголовок
              </label>
              <input
                id={titleId}
                className="input"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
              />
              <label htmlFor={textId} className="label">
                Текст
              </label>
              <textarea
                id={textId}
                className="input"
                rows={6}
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <div className="row">
                <button type="button" className="btn btn-primary" onClick={save}>
                  Сохранить
                </button>
                <button type="button" className="btn btn-soft" onClick={cancel}>
                  Отмена
                </button>
              </div>
            </>
          ) : (
            <>
              <div className="draft-title">
                {draft.title ?? <span className="muted">Заголовок не сгенерирован</span>}
              </div>
              <p className="draft-text">
                {draft.text ? (
                  draft.text.replace(/[;,.]$/, '.')
                ) : (
                  <span className="muted">Текст не сгенерирован</span>
                )}
              </p>
              {regenError && (
                <div className="note-neg" style={{ padding: '8px 12px', marginBottom: '8px' }}>
                  <div className="small text-2" style={{ color: '#D6002A' }}>
                    {regenError}
                  </div>
                </div>
              )}
              <div
                className="row"
                style={{ justifyContent: 'space-between', alignItems: 'center', marginTop: '12px' }}
              >
                <div className="row" style={{ gap: '8px' }}>
                  <button type="button" className="btn btn-soft" onClick={() => setEditing(true)}>
                    <svg
                      width="16"
                      height="16"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path>
                      <path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path>
                    </svg>
                    Изменить
                  </button>

                  {/* Кнопка переключения статуса */}
                  {isApproved ? (
                    <button
                      type="button"
                      className="btn btn-soft"
                      onClick={onToggleApprove}
                      title={'Не готово к публикации'}
                    >
                      Отменить
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary" // Черная кнопка
                      onClick={onToggleApprove}
                      title={'Готово к публикации'}
                    >
                      Одобрить
                    </button>
                  )}
                </div>

                <div className="row" style={{ gap: '4px' }}>
                  <button
                    type="button"
                    className="icon-btn"
                    onClick={handleRegenerate}
                    disabled={isRegenerating}
                    title="Обновить текст"
                  >
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      className={isRegenerating ? 'spin' : ''}
                    >
                      <path d="M23 4v6h-6"></path>
                      <path d="M1 20v-6h6"></path>
                      <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path>
                    </svg>
                  </button>

                  <button
                    type="button"
                    className="icon-btn"
                    onClick={() => setShowPreview(true)}
                    title="Превью"
                  >
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
                      <circle cx="12" cy="12" r="3"></circle>
                    </svg>
                  </button>

                  <button
                    type="button"
                    className="icon-btn"
                    onClick={onRemove}
                    title="Убрать"
                    style={{ color: '#D6002A' }}
                  >
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    >
                      <polyline points="3 6 5 6 21 6"></polyline>
                      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                    </svg>
                  </button>
                </div>
              </div>
            </>
          )}
        </div>
      )}
      {showPreview && <PreviewModal draft={draft} onClose={() => setShowPreview(false)} />}
    </article>
  );
}
