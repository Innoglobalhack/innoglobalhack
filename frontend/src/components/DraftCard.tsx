import { useState } from 'react';
import type { Draft } from '../api/types';
import { CATEGORIES } from '../data/categories';
import { PreviewModal } from './PreviewModal';

interface Props {
  draft: Draft;
  score?: number;
  onChange: (d: Draft) => void;
  onRemove: () => void;
  onRegenerate: () => Promise<void>;
}

export function DraftCard({ draft, score, onChange, onRemove, onRegenerate }: Props) {
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(draft.title ?? '');
  const [text, setText] = useState(draft.text ?? '');
  const cat = CATEGORIES[draft.mcId];
  const titleId = `draft-title-${draft.mcId}`;
  const textId = `draft-text-${draft.mcId}`;
  const [showPreview, setShowPreview] = useState(false);
  const [isRegenerating, setIsRegenerating] = useState(false);
  const [regenError, setRegenError] = useState<string | null>(null);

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
    <article className="card draft">
      <div className="draft-head" style={{ background: cat.tint }}>
        <span className="draft-cat">
          <span className="dot" style={{ background: cat.color }} />
          {cat.id} {cat.name}
        </span>
        {score !== undefined && (
          <span className="muted-dark">уверенность {score.toFixed(2).replace('.', ',')}</span>
        )}
      </div>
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
              {draft.text ?? <span className="muted">Текст не сгенерирован</span>}
            </p>
            {regenError && (
              <div className="note-neg" style={{ padding: '8px 12px', marginBottom: '8px' }}>
                <div className="small text-2" style={{ color: '#D6002A' }}>
                  {regenError}
                </div>
              </div>
            )}
            <div className="row">
              <button type="button" className="btn btn-soft" onClick={() => setEditing(true)}>
                Редактировать
              </button>
              <button
                type="button"
                className="btn btn-soft"
                onClick={handleRegenerate}
                disabled={isRegenerating}
              >
                {isRegenerating ? 'Генерация...' : 'Обновить текст'}
              </button>
              <button type="button" className="btn btn-soft" onClick={() => setShowPreview(true)}>
                Превью
              </button>
              <button type="button" className="btn btn-soft" onClick={onRemove}>
                Убрать
              </button>

            </div>
          </>
        )}
      </div>
      {showPreview && (
        <PreviewModal draft={draft} onClose={() => setShowPreview(false)} />
      )}
    </article>
  );
}
