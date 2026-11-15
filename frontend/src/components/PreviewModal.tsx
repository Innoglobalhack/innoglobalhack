import { useEffect, useState } from 'react';
import type { McId } from '../api/types';
import { CATEGORIES } from '../data/categories';
import { getCategoryPhotos } from '../data/photos';

export interface PreviewItem {
  mcId: McId;
  title: string | null;
  text: string | null;
}

interface Props {
  draft: PreviewItem;
  photos?: string[];
  onClose: () => void;
}

export function PreviewModal({ draft, photos: propsPhotos, onClose }: Props) {
  const [viewMode, setViewMode] = useState<'mobile' | 'desktop'>('mobile');
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [activePhotoIdx, setActivePhotoIdx] = useState(0);
  const cat = CATEGORIES[draft.mcId];
  const photos = propsPhotos ?? getCategoryPhotos(draft.mcId);
  const currentPhoto = photos[activePhotoIdx] || photos[0];

  useEffect(() => {
    const originalStyle = window.getComputedStyle(document.body).overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = originalStyle;
    };
  }, []);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="preview-container" onClick={(e) => e.stopPropagation()}>
        {/* Переключатель видов */}
        <div className="preview-tabs">
          <div className="preview-tabs-group">
            <button
              className={viewMode === 'mobile' ? 'active' : ''}
              onClick={() => setViewMode('mobile')}
            >
              Мобильная варсия
            </button>
            <button
              className={viewMode === 'desktop' ? 'active' : ''}
              onClick={() => setViewMode('desktop')}
            >
              Веб-версия
            </button>
            {viewMode === 'mobile' && (
              <button
                className="theme-toggle-btn"
                style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
                onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
                title={theme === 'light' ? 'Включить тёмную тему' : 'Включить светлую тему'}
              >
                {theme === 'light' ? (
                  <>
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
                      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
                    </svg>
                  </>
                ) : (
                  <>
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
                      <circle cx="12" cy="12" r="5"></circle>
                      <line x1="12" y1="1" x2="12" y2="3"></line>
                      <line x1="12" y1="21" x2="12" y2="23"></line>
                      <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"></line>
                      <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"></line>
                      <line x1="1" y1="12" x2="3" y2="12"></line>
                      <line x1="21" y1="12" x2="23" y2="12"></line>
                      <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"></line>
                      <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"></line>
                    </svg>
                  </>
                )}
              </button>
            )}
          </div>
          <button className="preview-close" onClick={onClose}>
            ✕
          </button>
        </div>

        {/* --- МОБИЛЬНАЯ ВЕРСИЯ --- */}
        {viewMode === 'mobile' && (
          <div className={`mobile-frame theme-${theme}`}>
            <div className="m-header">
              <div className="m-header-icons">
                <svg
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path d="M19 12H5M12 19l-7-7 7-7" />
                </svg>
              </div>
              <div className="m-header-icons">
                <svg
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  style={{ marginRight: '16px' }}
                >
                  <path d="M4 12v8a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-8" />
                  <polyline points="16 6 12 2 8 6" />
                  <line x1="12" y1="2" x2="12" y2="15" />
                </svg>
                <svg
                  width="24"
                  height="24"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                >
                  <path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z" />
                </svg>
              </div>
            </div>

            <div className="m-scroll-area">
              <div
                className="m-photo"
                onClick={() => {
                  if (photos.length > 1) {
                    setActivePhotoIdx((prev) => (prev + 1) % photos.length);
                  }
                }}
                style={{ cursor: photos.length > 1 ? 'pointer' : 'default' }}
                title={photos.length > 1 ? 'Нажмите, чтобы переключить фото' : undefined}
              >
                {currentPhoto ? (
                  <img src={currentPhoto} alt={draft.title || cat.name} className="m-photo-img" />
                ) : null}
                {photos.length > 1 && (
                  <span className="m-photo-counter">
                    {activePhotoIdx + 1} / {photos.length}
                  </span>
                )}
              </div>

              <div className="m-content">
                <h1 className="m-title">{draft.title || 'Заголовок объявления'}</h1>
                <div className="m-rating-row">
                  <span className="m-rating-badge">5,0</span>
                  <span className="m-rating-text">12 отзывов клиента</span>
                </div>

                <h2 className="m-section-title">Услуги и цены</h2>
                <div className="m-services">
                  <div className="m-service-row">
                    <span>{cat.name}</span>
                    <span>Договорная</span>
                  </div>
                </div>
                <button className="m-pill-btn">Все услуги</button>

                <div className="m-profile">
                  <div>
                    <h2 className="m-profile-name">
                      Исполнитель <span style={{ color: '#aaa' }}>›</span>
                    </h2>
                    <div className="m-profile-rating">
                      5,0 <span style={{ color: '#FFD700' }}>★★★★★</span> 12 отзывов
                    </div>
                    <p className="m-profile-desc">
                      Частный мастер
                      <br />
                      Отвечает около 30 минут
                    </p>
                  </div>
                  <div className="m-avatar">И</div>
                </div>

                <h2 className="m-section-title">Описание</h2>
                <p className="m-description">
                  {draft.text || 'Описание не сгенерировано'}
                  <br />
                  <br />
                  <span className="m-more">Читать полностью</span>
                </p>
              </div>
            </div>

            <div className="m-bottom-bar">
              <button className="m-btn m-btn-green">Позвонить</button>
              <button className="m-btn m-btn-blue">Написать</button>
            </div>
          </div>
        )}

        {/* --- ДЕСКТОПНАЯ ВЕРСИЯ --- */}
        {viewMode === 'desktop' && (
          <div className="desktop-frame">
            {/* Фейковый браузер */}
            <div className="d-browser-bar">
              <div className="d-dots">
                <span />
                <span />
                <span />
              </div>
              <div className="d-url">avito.ru</div>
            </div>

            <div className="d-page">
              {/* Хедер сайта */}
              <div className="d-header">
                <img src="/avito-logo.png" alt="Avito" className="d-logo" />
                <div className="d-search">Поиск по объявлениям</div>
                <div className="d-nav">Вход и регистрация</div>
              </div>

              <div className="d-breadcrumbs">
                <span className="d-badge">5,0</span> 12 отзывов клиента &nbsp;›&nbsp; Услуги
                &nbsp;›&nbsp; Ремонт и отделка &nbsp;›&nbsp; {cat.name}
              </div>

              <h1 className="d-title">{draft.title || 'Заголовок объявления'}</h1>
              <button className="d-fav-btn">♡ Добавить в избранное</button>

              <div className="d-layout">
                {/* Левая колонка */}
                <div className="d-main">
                  <div className="d-photo-main">
                    {currentPhoto ? (
                      <img
                        src={currentPhoto}
                        alt={draft.title || cat.name}
                        className="d-photo-img"
                      />
                    ) : null}
                  </div>
                  {photos.length > 1 && (
                    <div className="d-thumbnails">
                      {photos.map((src, idx) => (
                        <button
                          key={idx}
                          type="button"
                          className={`d-thumb ${idx === activePhotoIdx ? 'active' : ''}`}
                          onClick={() => setActivePhotoIdx(idx)}
                          aria-label={`Фото ${idx + 1}`}
                        >
                          <img src={src} alt="" className="d-thumb-img" />
                        </button>
                      ))}
                    </div>
                  )}

                  <h2 className="d-section-title">Услуги и цены</h2>
                  <div className="d-services">
                    <div className="d-service-row">
                      <div>
                        <div className="d-service-name">{cat.name}</div>
                        <div className="d-service-price">Договорная</div>
                      </div>
                      <button className="d-btn-choose">Выбрать</button>
                    </div>
                  </div>
                  <div className="d-more-services">Ещё 2 услуги →</div>

                  <h2 className="d-section-title">Описание</h2>
                  <div className="d-description">
                    {draft.text || 'Описание не сгенерировано'}
                    <br />
                    <br />
                    <span className="d-more">Читать полностью</span>
                  </div>
                </div>

                {/* Правая колонка */}
                <div className="d-sidebar">
                  <h2 className="d-price-title">Цена договорная</h2>

                  <button className="d-btn-green">
                    Показать телефон
                    <br />
                    <span>8 958 XXX-XX-XX</span>
                  </button>
                  <button className="d-btn-blue">
                    Написать сообщение
                    <br />
                    <span>Отвечает около 30 минут</span>
                  </button>

                  <div className="d-profile">
                    <div className="d-profile-info">
                      <div className="d-profile-name">Исполнитель</div>
                      <div className="d-profile-rating">
                        5,0 <span style={{ color: '#FFD700' }}>★★★★★</span> 12 отзывов
                      </div>
                      <div className="d-profile-type">Частный исполнитель</div>
                    </div>
                    <div className="d-avatar">И</div>
                  </div>
                  <button className="d-btn-follow">Подписаться</button>

                  <h3 className="d-ask-title">Спросите у исполнителя</h3>
                  <div className="d-chat-input">
                    Здравствуйте! <span style={{ float: 'right', color: '#aaa' }}>➤</span>
                  </div>
                  <div className="d-quick-replies">
                    <div className="d-reply">Сколько займёт работа?</div>
                    <div className="d-reply">Цена актуальна?</div>
                    <div className="d-reply">Когда можете приступить?</div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
