export type Role = 'guest' | 'user' | 'admin';

export interface Session {
  username: string;
  role: Role;
}

export interface Settings {
  index: string;
  model: string;
  matching: string;
  max_query_terms: number;
  on_exceed: string;
  k: number;
}

export interface AppState {
  loaded_documents: number;
  full_document_count: number;
  index_ready: boolean;
  index_error: string | null;
  settings_error: string | null;
  index_name: string;
  document_count: number;
  vocabulary_size: number;
  steps: string[];
  classes: string[];
  class_counts: Record<string, number>;
  settings: Settings;
  jobs: Record<string, Job>;
}

export interface Job {
  status: 'queued' | 'running' | 'done' | 'failed';
  stage: string;
  done: number;
  total: number;
  error?: string;
  document_count?: number;
  vocabulary_size?: number;
}

export interface TestQuery {
  class: string;
  description: string;
}

export interface SearchOptions {
  settings: Settings;
  models: string[];
  functions: string[];
  matching: string[];
  policies: string[];
  max_top_k: number;
  test_queries: TestQuery[];
  authenticated: boolean;
  user: string | null;
  role: Role;
  index_ready: boolean;
  index_name: string;
  document_count: number;
  vocabulary_size: number;
}

export interface SearchResultItem {
  rank: number;
  newid: number | string;
  score: number;
  title: string;
  classes: string[];
  relevant: boolean;
  ranked: boolean;
  snippet?: string;
  snippet_html?: string;
}

export interface SearchParameters {
  index: string;
  model: string;
  matching: string;
  K: number;
  max_query_terms: number;
  on_exceed: string;
}

export interface SearchResponse {
  model: string;
  function: string;
  query_tokens: string[];
  query_terms: string[];
  processed_terms: string[];
  unknown_tokens: string[];
  truncated: boolean;
  dropped_terms: string[];
  top_k: number;
  ranked: boolean;
  total_matches: number;
  results: SearchResultItem[];
  message: string | null;
  response_time_ms: number;
  p_at_k?: number;
  test_class?: string | null;
  parameters?: SearchParameters;
  history_id?: string;
  saved?: boolean;
  guest?: boolean;
}

export interface DownloadRecord {
  date: string;
  format: string;
  file: string;
}

export interface HistoryEntry {
  id: string;
  date: string;
  query_raw: string;
  query_terms: string[];
  params: SearchParameters;
  results: SearchResultItem[];
  saved: boolean;
  downloads: DownloadRecord[];
  test_class?: string;
  p_at_k?: number;
}

export interface HistoryResponse {
  user: string;
  entries: HistoryEntry[];
}

export interface ProfilePayload {
  user: string;
  profile: {
    term_weights: Record<string, number>;
    relevant_docs: Array<number | string>;
    class_interest: Record<string, number>;
  };
  history_count: number;
  saved_count: number;
}

export interface DatasetSummary {
  files: number;
  full_documents: number;
  documents: number;
  topic_documents: number;
  duplicates: number;
  empty_text: number;
  classes: string[];
  class_counts: Record<string, number>;
}

export interface TableInfo {
  model: string;
  representation: string;
  rows: number;
  cols: number;
  nnz: number;
  bytes: number;
}

export interface GridData {
  rows: number;
  cols: number;
  row_offset: number;
  col_offset: number;
  row_labels: string[];
  col_labels: string[];
  values: number[][];
}

export interface InvertedRow {
  row: string;
  col: string;
  weight: number;
}

export interface InvertedPage {
  total: number;
  offset: number;
  items: InvertedRow[];
}

export interface SettingsPayload {
  settings: Settings;
  indexes: Array<{
    name: string;
    document_count: number;
    vocabulary_size: number;
    created_utc: string | null;
    classes: string[];
  }>;
  defaults: Settings;
  models: string[];
  matching: string[];
  policies: string[];
}

export interface EvaluationFigure {
  title: string;
  url: string;
}

export interface EvaluationRow {
  configuration: string;
  form: string;
  MAP: number | '';
  'P@10': number;
  'R@20': number;
  'F@20': number;
  'R-precision': number | '';
  MRR: number | '';
  'nDCG@10': number | '';
}

export interface EvaluationData {
  available: boolean;
  generated?: number;
  document_count?: number;
  vocabulary_size?: number;
  figures: EvaluationFigure[];
  summary: EvaluationRow[];
  agreement: Array<Record<string, string>>;
  qnom_comparison?: Array<Record<string, string>>;
  qnom_vs_qdesc_url?: string;
  summary_url?: string;
  summary_markdown_url?: string;
  results_url?: string;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function parseError(response: Response): Promise<string> {
  const body = await response.json().catch(() => null);
  const detail = body?.detail ?? body?.error ?? response.statusText;
  if (Array.isArray(detail)) {
    return detail.map((item: {msg?: string}) => item.msg || JSON.stringify(item)).join('; ');
  }
  return String(detail || 'Request failed.');
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    credentials: 'same-origin',
    ...init,
    headers: {
      ...(init.body ? {'Content-Type': 'application/json'} : {}),
      ...(init.headers || {}),
    },
  });
  if (!response.ok) throw new ApiError(response.status, await parseError(response));
  return (await response.json()) as T;
}

export async function getSession(): Promise<Session | null> {
  try {
    return await api<Session>('/api/auth/me');
  } catch (error) {
    if (error instanceof ApiError && error.status === 401) return null;
    throw error;
  }
}

export function formatInt(value: number | string | null | undefined): string {
  const n = Number(value);
  return Number.isFinite(n) ? n.toLocaleString('en-US') : '—';
}

export function formatScore(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(6) : '—';
}

export function formatMetric(value: number | '' | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : 'N/A';
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return 'Unknown date';
  const parsed = new Date(value.endsWith('Z') ? value : `${value}Z`);
  if (Number.isNaN(parsed.valueOf())) return value;
  return new Intl.DateTimeFormat('en-GB', {
    day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  }).format(parsed);
}

export function formatPct(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : '—';
}

export function visiblePageTitle(): string {
  const path = window.location.pathname.replace(/\/+$/, '') || '/';
  if (path === '/login') return 'Sign in';
  if (path === '/register') return 'Create account';
  if (path === '/search') return 'Search';
  if (path === '/saved') return 'Saved searches';
  if (path === '/profile') return 'Profile';
  if (path === '/evaluation') return 'Evaluation';
  if (path === '/') return 'Admin';
  return 'Reuters IR';
}

export function nextPath(): string {
  const candidate = new URLSearchParams(window.location.search).get('next');
  if (candidate && candidate.startsWith('/') && !candidate.startsWith('//')) return candidate;
  return '/search';
}
