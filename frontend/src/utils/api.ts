import type {
  PersonaInfo,
  RunResult,
  EvaluationRecord,
  DashboardStats,
  CanaryStatus,
  CanaryResultEntry,
  DatasetRun,
  DatasetRunSummary,
} from "../types";

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const ADMIN_KEY_STORAGE = "shadoweval.adminKey";

export function getAdminKey(): string | null {
  try {
    return sessionStorage.getItem(ADMIN_KEY_STORAGE);
  } catch {
    return null;
  }
}

export function setAdminKey(key: string): void {
  try {
    sessionStorage.setItem(ADMIN_KEY_STORAGE, key);
  } catch {
    // sessionStorage can be unavailable in some privacy modes; ignore.
  }
}

export function clearAdminKey(): void {
  try {
    sessionStorage.removeItem(ADMIN_KEY_STORAGE);
  } catch {
    // no-op
  }
}

export class ApiError extends Error {
  public readonly status: number;
  public readonly endpoint: string;

  constructor(
    status: number,
    endpoint: string,
    message: string
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.endpoint = endpoint;
  }
}

class ApiClient {
  private async request<T>(
    endpoint: string,
    options?: RequestInit
  ): Promise<T> {
    const response = await fetch(`${BASE_URL}${endpoint}`, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options?.headers ?? {}),
      },
    });
    if (!response.ok) {
      const body = await response
        .json()
        .catch(() => ({ detail: "Request failed" }));
      throw new ApiError(
        response.status,
        endpoint,
        body.detail ?? body.message ?? "Request failed"
      );
    }
    return response.json() as Promise<T>;
  }

  async getPersonas(): Promise<PersonaInfo[]> {
    return this.request<PersonaInfo[]>("/api/v1/personas");
  }

  async evaluate(
    persona_name: string,
    concurrency_limit = 3
  ): Promise<RunResult> {
    return this.request<RunResult>("/api/v1/evaluate", {
      method: "POST",
      body: JSON.stringify({ persona_name, concurrency_limit }),
    });
  }
  async evaluateCustom(prompt: string, persona_name = "power_user"): Promise<RunResult> {
    return this.request<RunResult>("/api/v1/evaluate/custom", {
      method: "POST",
      body: JSON.stringify({ prompt, persona_name }),
    });
  }
  async batchEvaluate(
    persona_names: string[],
    concurrency_limit = 3
  ): Promise<RunResult[]> {
    return this.request<RunResult[]>("/api/v1/evaluate/batch", {
      method: "POST",
      body: JSON.stringify({ persona_names, concurrency_limit }),
    });
  }

  async getHistory(
    persona?: string,
    limit = 50
  ): Promise<EvaluationRecord[]> {
    const params = new URLSearchParams();
    if (persona) params.set("persona", persona);
    params.set("limit", String(limit));
    return this.request<EvaluationRecord[]>(`/api/v1/history?${params}`);
  }

  async getStats(): Promise<DashboardStats> {
    return this.request<DashboardStats>("/api/v1/stats");
  }

  async deleteEvaluation(id: number): Promise<{ deleted: boolean }> {
    const adminKey = getAdminKey();
    if (!adminKey) {
      throw new ApiError(
        401,
        `/api/v1/history/${id}`,
        "Admin key required. Open the admin panel to set it."
      );
    }
    return this.request<{ deleted: boolean }>(`/api/v1/history/${id}`, {
      method: "DELETE",
      headers: {
        "X-Admin-Key": adminKey,
      },
    });
  }

  async checkHealth(): Promise<boolean> {
    try {
      await this.request("/health");
      return true;
    } catch {
      return false;
    }
  }

  async getCanaryStatus(): Promise<CanaryStatus> {
    return this.request<CanaryStatus>("/api/v1/canary/status");
  }

  async runCanaryNow(): Promise<CanaryResultEntry[]> {
    const adminKey = getAdminKey();
    if (!adminKey) {
      throw new ApiError(
        401,
        "/api/v1/canary/run",
        "Admin key required. Open the admin panel to set it."
      );
    }
    return this.request<CanaryResultEntry[]>("/api/v1/canary/run", {
      method: "POST",
      headers: { "X-Admin-Key": adminKey },
    });
  }

  async listBenchmarks(): Promise<string[]> {
    return this.request<string[]>("/api/v1/benchmarks");
  }

  async listDatasetRuns(limit = 25): Promise<DatasetRun[]> {
    return this.request<DatasetRun[]>(`/api/v1/dataset-runs?limit=${limit}`);
  }

  async getLeaderboard(runId: string): Promise<DatasetRunSummary> {
    return this.request<DatasetRunSummary>(
      `/api/v1/leaderboard/${encodeURIComponent(runId)}`
    );
  }

  async runDatasetBenchmark(params: {
    benchmark: string;
    n: number;
    seed?: number;
    models?: string[];
  }): Promise<DatasetRunSummary> {
    const adminKey = getAdminKey();
    if (!adminKey) {
      throw new ApiError(
        401,
        "/api/v1/evaluate/dataset",
        "Admin key required. Open the admin panel to set it."
      );
    }
    return this.request<DatasetRunSummary>("/api/v1/evaluate/dataset", {
      method: "POST",
      headers: { "X-Admin-Key": adminKey },
      body: JSON.stringify({
        benchmark: params.benchmark,
        n: params.n,
        seed: params.seed ?? 42,
        models: params.models ?? [],
      }),
    });
  }
}

export const apiClient = new ApiClient();