import type { ParsedLabel } from '../types';

const CROP_OVERRIDES: Record<string, string> = {
  'Pepper,_bell': 'Bell pepper',
  'Corn_(maize)': 'Corn (maize)',
  'Cherry_(including_sour)': 'Cherry (incl. sour)',
};

const CONDITION_OVERRIDES: Record<string, string> = {
  'Cercospora_leaf_spot Gray_leaf_spot': 'Cercospora / Gray leaf spot',
  'Spider_mites Two-spotted_spider_mite': 'Two-spotted spider mite',
  'Haunglongbing_(Citrus_greening)': 'Huanglongbing (Citrus greening)',
  'Tomato_Yellow_Leaf_Curl_Virus': 'Yellow Leaf Curl Virus',
  'Tomato_mosaic_virus': 'Mosaic virus',
  'Esca_(Black_Measles)': 'Esca (Black measles)',
  'Leaf_blight_(Isariopsis_Leaf_Spot)': 'Leaf blight (Isariopsis)',
};

export function parseClassName(raw: string): ParsedLabel {
  const [rawCrop, rawCondition = ''] = raw.split('___');
  const crop =
    CROP_OVERRIDES[rawCrop] ??
    rawCrop.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();

  const trimmedCondition = rawCondition.replace(/_+$/, '').trim();
  const isHealthy = trimmedCondition.toLowerCase() === 'healthy';

  let condition: string;
  if (isHealthy) {
    condition = 'Healthy';
  } else if (CONDITION_OVERRIDES[trimmedCondition]) {
    condition = CONDITION_OVERRIDES[trimmedCondition];
  } else {
    condition = trimmedCondition.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
  }

  return {
    raw,
    crop,
    condition,
    isHealthy,
    fullLabel: `${crop}: ${condition}`,
  };
}

export function formatScore(value: number, digits = 3): string {
  return value.toFixed(digits);
}

export function formatPercent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}
