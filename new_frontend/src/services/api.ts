import { ClarifyRequest, ClarifyResponse, AnalyzeRequest, AnalyzeResponse, AgentStatus } from '../types';

const API_BASE = '/api/v1';

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public detail?: any,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const errorText = await res.text();
    let errorDetail = errorText;
    try {
      const errJson = JSON.parse(errorText);
      if (errJson.detail) {
        errorDetail = typeof errJson.detail === 'string' ? errJson.detail : JSON.stringify(errJson.detail);
      } else if (errJson.error?.message) {
        errorDetail = errJson.error.message;
      }
    } catch {
      // errorText was not JSON, use errorText directly
    }
    throw new ApiError(res.status, errorDetail || `Request failed with HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const apiService = {
  async startAnalysisJob(payload: AnalyzeRequest): Promise<{ job_id: string }> {
    return handleResponse(await fetch(`${API_BASE}/demo/analysis-jobs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    }));
  },

  async getAnalysisJob(id: string, signal?: AbortSignal): Promise<{ status: 'running' | 'completed' | 'failed'; stages: AgentStatus[]; report: AnalyzeResponse | null; error: string | null }> {
    return handleResponse(await fetch(`${API_BASE}/demo/analysis-jobs/${encodeURIComponent(id)}`, { signal }));
  },
  /**
   * Clarify a user query to extract questions and detected stock/company
   */
  async clarify(query: string): Promise<ClarifyResponse> {
    const res = await fetch(`${API_BASE}/demo/clarify`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ query } as ClarifyRequest),
    });
    return handleResponse<ClarifyResponse>(res);
  },

  /**
   * Run full multi-stage AI research pipeline
   */
  async analyze(payload: AnalyzeRequest, signal?: AbortSignal): Promise<AnalyzeResponse> {
    const res = await fetch(`${API_BASE}/demo/analyze`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal,
    });
    return handleResponse<AnalyzeResponse>(res);
  },

  /**
   * Upload research document (PDF) to the Research Vault
   */
  async uploadDocument(
    file: File,
    ticker: string,
    documentType: string = '10-K',
  ): Promise<{
    document_id: string;
    ticker: string;
    document_type: string;
    original_filename: string;
    file_size_bytes: number;
    upload_status: string;
    uploaded_at: string;
  }> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('ticker', ticker.trim().toUpperCase());
    formData.append('document_type', documentType);

    const res = await fetch(`${API_BASE}/documents/upload`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse(res);
  },

  /**
   * Health check endpoint
   */
  async getHealth(): Promise<{ status: string }> {
    try {
      const res = await fetch(`${API_BASE}/health`);
      return handleResponse<{ status: string }>(res);
    } catch {
      return { status: 'unavailable' };
    }
  },
};
