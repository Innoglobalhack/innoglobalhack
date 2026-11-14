import type { McId } from '../api/types';

import img1 from '../assets/1.jpg'; // 104 Сантехника (коллекторный узел)
import img2 from '../assets/2.jpg'; // 105 Электрика (электрощит)
import img3 from '../assets/3.jpg'; // Ванная комната с плиткой / санузел
import img4 from '../assets/4.jpg'; // 101 Ремонт под ключ (чистовая отделка)
import img5 from '../assets/5.jpg'; // 106 Поклейка обоев и малярные работы (валик)
import img6 from '../assets/6.jpg'; // 102 Штукатурные работы (по маякам)
import img7 from '../assets/7.png'; // Черновой ремонт / проект / образцы
import img8 from '../assets/8.jpeg'; // 103 Плиточные работы (укладка с СВП)

export const PHOTOS = {
  plumbing: img1,
  electrical: img2,
  bathroom: img3,
  apartmentDone: img4,
  painting: img5,
  plastering: img6,
  roughRenovation: img7,
  tiling: img8,
};

export const CATEGORY_PHOTOS: Record<McId, string[]> = {
  101: [img4, img7, img3],
  102: [img6, img7, img4],
  103: [img8, img3, img4],
  104: [img1, img3, img7],
  105: [img2, img7, img4],
  106: [img5, img4, img6],
};

export function getCategoryPhotos(mcId: McId): string[] {
  return CATEGORY_PHOTOS[mcId] ?? [img4, img7, img3];
}

export function getAdPhotos(title: string, description: string, mcId: McId): string[] {
  const text = (title + ' ' + description).toLowerCase();

  // Примеры с акцентом на конкретные работы
  if (text.includes('плитк') || text.includes('керамогранит') || text.includes('кафел')) {
    return [img8, img3, img4];
  }
  if (
    text.includes('шпатлев') ||
    text.includes('шпаклев') ||
    (text.includes('покраск') && !text.includes('под ключ'))
  ) {
    return [img6, img5, img4];
  }
  if (text.includes('чернов') && (text.includes('отделк') || text.includes('ремонт'))) {
    return [img7, img1, img2];
  }
  if (text.includes('сантехн') && !text.includes('под ключ')) {
    return [img1, img3, img7];
  }
  if ((text.includes('электрик') || text.includes('электромонтаж')) && !text.includes('под ключ')) {
    return [img2, img7, img4];
  }

  return CATEGORY_PHOTOS[mcId] ?? [img4, img7, img3];
}
