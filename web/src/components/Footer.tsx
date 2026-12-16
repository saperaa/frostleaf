import type { ResultsData } from '../types';

interface FooterProps {
  results: ResultsData;
}

export function Footer({ results }: FooterProps) {
  const repoUrl = results.links.repo;
  const weightsUrl = results.links.weights;
  const reportUrl = `${repoUrl}/tree/main/report`;

  return (
    <footer className="site-footer">
      <div className="container">
        <div className="footer-grid">
          <div>
            <p className="footer-brand">FrostLeaf</p>
            <p className="footer-note">
              All numbers shown on this site are measured on the leak-free PlantVillage validation
              split; held-out test and PlantDoc field numbers are in the report.
            </p>
          </div>

          <nav aria-label="Project resources">
            <ul className="footer-links">
              <li>
                <a href={repoUrl} target="_blank" rel="noreferrer">
                  GitHub repository
                </a>
              </li>
              <li>
                <a href={weightsUrl} target="_blank" rel="noreferrer">
                  Model weights release
                </a>
              </li>
              <li>
                <a href={reportUrl} target="_blank" rel="noreferrer">
                  Research report
                </a>
              </li>
            </ul>
          </nav>
        </div>

        <div className="footer-bottom">
          <span>AIE231 Neural Networks, Alamein International University</span>
          <span>Zero cookies, zero tracking; photos are sent to Vercel for classification and not stored.</span>
        </div>
      </div>
    </footer>
  );
}
