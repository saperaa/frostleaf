import type { ResultsData } from '../types';
import { useSpotlight } from '../hooks/useMotion';

interface TeamSectionProps {
  results: ResultsData;
  reducedMotion: boolean;
  isActiveSlide: boolean;
}

const BUILT_BY_MEMBER: Record<string, string> = {
  'Mohamed Alaa':
    'Training pipeline (src/train.py), EDA & classical baselines, 3-seed final runs, and browser deployment.',
  'Ahmed Yasser':
    'Models A, B, and C (src/models.py), pure-bf16 rounding & stochastic rounding (src/precision.py), and 3-seed H1/H2.',
  'Mohamed Mostafa':
    'Leaf-grouped leak-free splits (src/data.py), PlantVillage/PlantDoc loaders, and run-comparison scripts.',
  'Muhammed Adel':
    'Experiment logger (src/experiment_log.py), GPU timing benchmarks, and ablation tracking.',
  'Marawan Khaled':
    'Evaluation & Grad-CAM error analysis (src/evaluate.py), CLI predictor (src/predict.py), and PlantDoc curation.',
};

export function TeamSection({ results, reducedMotion, isActiveSlide }: TeamSectionProps) {
  const spotlight = useSpotlight<HTMLElement>(reducedMotion);

  return (
    <section
      id="team"
      className={`section slide-section ${isActiveSlide ? 'is-active-slide' : ''}`}
      aria-labelledby="team-heading"
    >
      <div className="container">
        <div className="section-header">
          <p className="section-kicker">AIE231 Neural Networks, Alamein International University</p>
          <h2 id="team-heading" className="section-title">
            Team
          </h2>
          <p className="section-lead">
            Five engineers splitting data integrity, precision architecture, experimentation,
            evaluation, and browser deployment.
          </p>
        </div>

        <div className="team-grid" role="list">
          {results.team.map((member) => (
            <article
              key={member.name}
              role="listitem"
              className="team-card spotlight-card"
              onMouseMove={spotlight.onMouseMove}
            >
              <h3 className="team-name">{member.name}</h3>
              <p className="team-role">{member.role}</p>
              <p className="team-built">
                {BUILT_BY_MEMBER[member.name] ?? 'Core FrostLeaf project contributor.'}
              </p>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
