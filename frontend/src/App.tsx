import { useCallback, useEffect, useState } from "react";
import { extractApiError, harApi } from "./api/client";
import { Layout, type PageId } from "./components/Layout";
import type {
  DatasetSummaryResponse,
  HealthResponse,
  ModelsResultsResponse,
} from "./types/api";
import { OverviewPage } from "./pages/OverviewPage";
import { DatasetExplorerPage } from "./pages/DatasetExplorerPage";
import { SensorVisualizationPage } from "./pages/SensorVisualizationPage";
import { ActivityRecognitionPage } from "./pages/ActivityRecognitionPage";
import { ModelEvaluationPage } from "./pages/ModelEvaluationPage";
import { MissingDataExperimentPage } from "./pages/MissingDataExperimentPage";
import { AboutProjectPage } from "./pages/AboutProjectPage";

export function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<DatasetSummaryResponse | null>(null);
  const [summaryLoading, setSummaryLoading] = useState(true);
  const [summaryError, setSummaryError] = useState<string | null>(null);
  const [modelResults, setModelResults] = useState<ModelsResultsResponse | null>(null);

  const loadHealthAndModels = useCallback(async () => {
    try {
      const [h, m] = await Promise.all([
        harApi.getHealth(),
        harApi.getModelResults(),
      ]);
      setHealth(h);
      setModelResults(m);
    } catch {
      setHealth(null);
    }
  }, []);

  const loadSummary = useCallback(async () => {
    setSummaryLoading(true);
    setSummaryError(null);
    try {
      const data = await harApi.getDatasetSummary();
      setSummary(data);
    } catch (err) {
      setSummaryError(extractApiError(err));
    } finally {
      setSummaryLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealthAndModels();
    void loadSummary();
  }, [loadHealthAndModels, loadSummary]);

  return (
    <Layout activePage={activePage} onSelectPage={setActivePage} health={health}>
      {activePage === "overview" && (
        <OverviewPage
          summary={summary}
          loading={summaryLoading}
          error={summaryError}
          onRetry={loadSummary}
          modelResults={modelResults}
          onNavigate={setActivePage}
        />
      )}
      {activePage === "explorer" && <DatasetExplorerPage summary={summary} />}
      {activePage === "sensors" && <SensorVisualizationPage summary={summary} />}
      {activePage === "recognition" && (
        <ActivityRecognitionPage
          modelResults={modelResults}
          onModelTrained={loadHealthAndModels}
        />
      )}
      {activePage === "evaluation" && (
        <ModelEvaluationPage modelResults={modelResults} onNavigate={setActivePage} />
      )}
      {activePage === "missing" && <MissingDataExperimentPage />}
      {activePage === "about" && <AboutProjectPage />}
    </Layout>
  );
}

export default App;
