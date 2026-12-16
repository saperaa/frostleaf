/// <reference types="vite/client" />

declare module 'virtual:frostleaf-data' {
  import type { ResultsData, SampleSpecimen } from './types';
  export const initialResults: ResultsData;
  export const initialClasses: string[];
  export const initialSamples: SampleSpecimen[];
}
