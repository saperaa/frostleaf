export const CLASSES = [
  'Apple___Apple_scab',
  'Apple___Black_rot',
  'Apple___Cedar_apple_rust',
  'Apple___healthy',
  'Blueberry___healthy',
  'Cherry_(including_sour)___Powdery_mildew',
  'Cherry_(including_sour)___healthy',
  'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
  'Corn_(maize)___Common_rust_',
  'Corn_(maize)___Northern_Leaf_Blight',
  'Corn_(maize)___healthy',
  'Grape___Black_rot',
  'Grape___Esca_(Black_Measles)',
  'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
  'Grape___healthy',
  'Orange___Haunglongbing_(Citrus_greening)',
  'Peach___Bacterial_spot',
  'Peach___healthy',
  'Pepper,_bell___Bacterial_spot',
  'Pepper,_bell___healthy',
  'Potato___Early_blight',
  'Potato___Late_blight',
  'Potato___healthy',
  'Raspberry___healthy',
  'Soybean___healthy',
  'Squash___Powdery_mildew',
  'Strawberry___Leaf_scorch',
  'Strawberry___healthy',
  'Tomato___Bacterial_spot',
  'Tomato___Early_blight',
  'Tomato___Late_blight',
  'Tomato___Leaf_Mold',
  'Tomato___Septoria_leaf_spot',
  'Tomato___Spider_mites Two-spotted_spider_mite',
  'Tomato___Target_Spot',
  'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
  'Tomato___Tomato_mosaic_virus',
  'Tomato___healthy',
] as const;

export const NUM_CLASSES = CLASSES.length;

export interface ParsedClassName {
  crop: string;
  disease: string;
}

const CROP_OVERRIDES: Record<string, string> = {
  'Pepper,_bell': 'Bell pepper',
  'Corn_(maize)': 'Corn (maize)',
  'Cherry_(including_sour)': 'Cherry (incl. sour)',
};

const DISEASE_OVERRIDES: Record<string, string> = {
  'Cercospora_leaf_spot Gray_leaf_spot': 'Cercospora / Gray leaf spot',
  'Spider_mites Two-spotted_spider_mite': 'Two-spotted spider mite',
  'Haunglongbing_(Citrus_greening)': 'Huanglongbing (Citrus greening)',
  'Tomato_Yellow_Leaf_Curl_Virus': 'Yellow Leaf Curl Virus',
  'Tomato_mosaic_virus': 'Mosaic virus',
  'Esca_(Black_Measles)': 'Esca (Black measles)',
  'Leaf_blight_(Isariopsis_Leaf_Spot)': 'Leaf blight (Isariopsis)',
};

export function parseClassName(raw: string): ParsedClassName {
  const [rawCrop, rawCondition = ''] = raw.split('___');
  const crop =
    CROP_OVERRIDES[rawCrop] ??
    rawCrop.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();

  const trimmedCondition = rawCondition.replace(/_+$/, '').trim();
  const isHealthy = trimmedCondition.toLowerCase() === 'healthy';

  let disease: string;
  if (isHealthy) {
    disease = 'Healthy';
  } else if (DISEASE_OVERRIDES[trimmedCondition]) {
    disease = DISEASE_OVERRIDES[trimmedCondition];
  } else {
    disease = trimmedCondition.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
  }

  return { crop, disease };
}
