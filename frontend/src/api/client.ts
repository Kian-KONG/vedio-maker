const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export type TaskStatusInfo = {
  ready: boolean;
  missing: string[];
  task_root: string;
};

export type ModelStatus = {
  ready: boolean;
  missing: string[];
  hint: string | null;
  models_dir: string;
  quant: string;
  tasks: {
    i2v?: TaskStatusInfo;
    t2v?: TaskStatusInfo;
  };
};

export type Task = {
  id: string;
  kind: string;
  status: string;
  message: string;
  progress: number;
  result: { output_path?: string | null };
  error?: string | null;
  created_at: string;
};

export function getModelStatus() {
  return request<ModelStatus>("/api/models/status");
}

export function listTasks() {
  return request<{ tasks: Task[] }>("/api/tasks");
}

export function runI2V(body: {
  image_path: string;
  prompt: string;
  preset: string;
  seed: number;
}) {
  return request<{ task_id: string }>("/api/i2v/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function runT2V(body: {
  prompt: string;
  preset: string;
  seed: number;
}) {
  return request<{ task_id: string }>("/api/t2v/run", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export { API_BASE };
