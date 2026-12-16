export interface SeedResult {
  seed: number;
  epochs: number;
  val_macro_f1: number;
  val_accuracy: number;
}

export interface ModelComparisonRow {
  model: string;
  val_macro_f1: number;
  val_accuracy: number;
}

export interface Bf16SingleSeedArm {
  fp32: number;
  mixed: number;
  bf16_rtn: number;
  bf16_sr: number;
  updates_lost_rtn_backbone: number;
  update_ratio_rtn: number;
}

export interface Bf16ThreeSeedMode {
  val_macro_f1: number;
  std: number;
  updates_lost_backbone: number;
  update_ratio: number;
}

export interface OptimizerBf16Row {
  optimizer: string;
  fp32: number;
  bf16_rtn: number;
  freeze_rate_rtn: number;
}

export interface PerClassMetric {
  f1: number;
  support: number;
}

export interface TeamMember {
  name: string;
  role: string;
}

export interface ResultsData {
  note: string;
  dataset: {
    name: string;
    classes: number;
    image_size: number;
    val_images: number;
    split: string;
  };
  final_model: {
    name: string;
    config: string;
    seeds: SeedResult[];
    val_macro_f1_mean: number;
    val_macro_f1_std: number;
    val_accuracy_mean: number;
    val_accuracy_std: number;
    website_model: string;
  };
  models_vs_baselines: ModelComparisonRow[];
  bf16_single_seed: {
    note: string;
    C: Bf16SingleSeedArm;
    A: Bf16SingleSeedArm;
  };
  bf16_three_seeds_from_B: {
    note: string;
    fp32: Bf16ThreeSeedMode;
    bf16_rtn: Bf16ThreeSeedMode;
    bf16_sr: Bf16ThreeSeedMode;
  };
  optimizers_bf16: OptimizerBf16Row[];
  per_class_val_seed42: Record<string, PerClassMetric>;
  team: TeamMember[];
  links: {
    repo: string;
    weights: string;
  };
}

export interface SampleSpecimen {
  id: string;
  file: string;
  label: string;
  leaf_id: string;
  split: string;
  width: number;
  height: number;
}

export interface ParsedLabel {
  raw: string;
  crop: string;
  condition: string;
  isHealthy: boolean;
  fullLabel: string;
}

export interface PredictionItem {
  index: number;
  label: ParsedLabel;
  probability: number;
}

export interface InferenceResult {
  top: PredictionItem[];
  inferenceMs: number;
  preprocessMs?: number;
  backend: string;
  coldStart?: boolean;
  isLowConfidence: boolean;
  targetLogit?: number;
  cached?: boolean;
}

export type ModelStatus = 'idle' | 'waking' | 'ready' | 'error';
