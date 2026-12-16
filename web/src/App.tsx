import { useEffect, useState } from 'react';
import { initialClasses, initialResults, initialSamples } from 'virtual:frostleaf-data';
import type { ResultsData, SampleSpecimen } from './types';
import { Navbar } from './components/Navbar';
import { Hero } from './components/Hero';
import { DemoSection } from './components/DemoSection';
import { HowItWorksSection } from './components/HowItWorksSection';
import { ResultsSection } from './components/ResultsSection';
import { ResearchFindingSection } from './components/ResearchFindingSection';
import { TeamSection } from './components/TeamSection';
import { Footer } from './components/Footer';

export function App() {
  const [results, setResults] = useState<ResultsData>(initialResults);
  const [classes, setClasses] = useState<string[]>(initialClasses);
  const [samples, setSamples] = useState<SampleSpecimen[]>(initialSamples);

  // Hydrate from public JSON endpoints so post-build data updates reflect live without rebuilds.
  useEffect(() => {
    let cancelled = false;
    async function refreshData() {
      try {
        const [resResp, clsResp, smpResp] = await Promise.all([
          fetch('/data/results.json'),
          fetch('/data/classes.json'),
          fetch('/samples/samples.json'),
        ]);
        if (cancelled) return;
        if (resResp.ok) {
          const parsedResults = (await resResp.json()) as ResultsData;
          if (!cancelled) setResults(parsedResults);
        }
        if (clsResp.ok) {
          const parsedClasses = (await clsResp.json()) as string[];
          if (!cancelled) setClasses(parsedClasses);
        }
        if (smpResp.ok) {
          const parsedSamples = (await smpResp.json()) as SampleSpecimen[];
          if (!cancelled) setSamples(parsedSamples);
        }
      } catch {
        // Keep build-time copy from public/data if offline.
      }
    }
    void refreshData();
    return () => {
      cancelled = true;
    };
  }, []);

  const featuredSample = samples[1] ?? samples[0];

  return (
    <>
      <Navbar />
      <main id="main-content">
        <Hero results={results} featuredSample={featuredSample} />
        <DemoSection results={results} classes={classes} samples={samples} />
        <HowItWorksSection results={results} />
        <ResultsSection results={results} />
        <ResearchFindingSection results={results} />
        <TeamSection results={results} />
      </main>
      <Footer results={results} />
    </>
  );
}

export default App;
