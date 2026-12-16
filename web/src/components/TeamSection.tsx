import type { ResultsData } from '../types';

interface TeamSectionProps {
  results: ResultsData;
}

export function TeamSection({ results }: TeamSectionProps) {
  return (
    <section id="team" className="section section--paper" aria-labelledby="team-heading">
      <div className="container">
        <div className="section-header">
          <h2 id="team-heading" className="section-title">
            Team
          </h2>
          <p className="section-lead">
            Built for AIE231 Neural Networks at Alamein International University.
          </p>
        </div>

        <div className="team-grid" role="list">
          {results.team.map((member) => (
            <div key={member.name} className="team-member" role="listitem">
              <h3 className="team-name">{member.name}</h3>
              <p className="team-role">{member.role}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
