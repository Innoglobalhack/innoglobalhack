import type { McId } from '../api/types';

export interface Category {
  id: McId;
  name: string;
  short: string;
  /** Цвет метки (точка, подчёркивание). */
  color: string;
  /** Светлая заливка подсветки. */
  tint: string;
}

export const CATEGORIES: Record<McId, Category> = {
  101: { id: 101, name: 'Ремонт под ключ', short: 'Под ключ', color: '#000000', tint: '#F2F1F0' },
  102: {
    id: 102,
    name: 'Штукатурные работы',
    short: 'Штукатурка',
    color: '#965EEB',
    tint: '#EFE5FC',
  },
  103: { id: 103, name: 'Плиточные работы', short: 'Плитка', color: '#00B84F', tint: '#DDF9E8' },
  104: { id: 104, name: 'Сантехника', short: 'Сантехника', color: '#00AAFF', tint: '#DCF2FF' },
  105: { id: 105, name: 'Электрика', short: 'Электрика', color: '#FF4053', tint: '#FFE5E9' },
  106: {
    id: 106,
    name: 'Поклейка обоев и малярные работы',
    short: 'Обои и малярка',
    color: '#FF9F1A',
    tint: '#FFF1DC',
  },
};

export const MC_IDS: McId[] = [101, 102, 103, 104, 105, 106];
