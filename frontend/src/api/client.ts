import axios, { AxiosError } from "axios";
import type {
  AlgorithmName,
  DatasetPreviewResponse,
  DatasetSummaryResponse,
  HealthResponse,
  MissingDataExperimentRequest,
  MissingDataExperimentResponse,
  ModelEvaluationResult,
  ModelsResultsResponse,
  PredictResponse,
  SensorPlotResponse,
  SensorsListResponse,
  TrainRequest,
} from "../types/api";

const baseURL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://127.0.0.1:8000/api";

export const apiClient = axios.create({
  baseURL,
  timeout: 120000,
});

export function extractApiError(err: unknown): string {
  if (err instanceof AxiosError) {
    const detail = err.response?.data?.detail;
    if (typeof detail === "string" && detail.length > 0) {
      return detail;
    }
    if (err.code === "ERR_NETWORK") {
      return `Cannot connect to FastAPI backend at ${baseURL}. Verify the backend server is running on port 8000.`;
    }
    return err.message;
  }
  if (err instanceof Error) return err.message;
  return "Unexpected API error.";
}

export const harApi = {
  getHealth: async (): Promise<HealthResponse> => {
    const { data } = await apiClient.get<HealthResponse>("/health");
    return data;
  },

  getDatasetSummary: async (forceRefresh = false): Promise<DatasetSummaryResponse> => {
    const { data } = await apiClient.get<DatasetSummaryResponse>("/dataset/summary", {
      params: { force_refresh: forceRefresh },
    });
    return data;
  },

  getDatasetPreview: async (params: {
    session_id: string;
    page: number;
    page_size: number;
    search?: string;
    activity_filter?: string;
    target_track?: string;
    category_filter?: string;
  }): Promise<DatasetPreviewResponse> => {
    const { data } = await apiClient.get<DatasetPreviewResponse>("/dataset/preview", {
      params,
    });
    return data;
  },

  getSensors: async (): Promise<SensorsListResponse> => {
    const { data } = await apiClient.get<SensorsListResponse>("/dataset/sensors");
    return data;
  },

  getSensorPlot: async (params: {
    session_id: string;
    channel: string;
    target_track?: string;
    activity_filter?: string;
    start_idx?: number;
    end_idx?: number;
    max_points?: number;
  }): Promise<SensorPlotResponse> => {
    const { data } = await apiClient.get<SensorPlotResponse>("/sensors/plot", {
      params,
    });
    return data;
  },

  trainModel: async (payload: TrainRequest): Promise<ModelEvaluationResult> => {
    const { data } = await apiClient.post<ModelEvaluationResult>("/models/train", payload);
    return data;
  },

  getModelResults: async (): Promise<ModelsResultsResponse> => {
    const { data } = await apiClient.get<ModelsResultsResponse>("/models/results");
    return data;
  },

  predictActivity: async (payload: {
    algorithm: AlgorithmName;
    sample_index?: number;
    features?: Record<string, number>;
  }): Promise<PredictResponse> => {
    const { data } = await apiClient.post<PredictResponse>("/models/predict", payload);
    return data;
  },

  runMissingDataExperiment: async (
    payload: MissingDataExperimentRequest
  ): Promise<MissingDataExperimentResponse> => {
    const { data } = await apiClient.post<MissingDataExperimentResponse>(
      "/experiments/missing-data",
      payload
    );
    return data;
  },
};
