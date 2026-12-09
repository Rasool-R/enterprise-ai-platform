export type OrganizationRole = "owner" | "admin" | "approver" | "member" | "viewer";

export interface AuthUserSummary {
  id: string;
  email: string;
  full_name: string;
}

export interface AuthOrganizationSummary {
  id: string;
  name: string;
  slug: string;
  role: OrganizationRole;
}

export interface TokenPairResponse {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
}

export interface AuthResponse {
  user: AuthUserSummary;
  organization: AuthOrganizationSummary;
  tokens: TokenPairResponse;
}

export interface RegisterRequest {
  email: string;
  password: string;
  full_name: string;
  organization_name: string;
  organization_slug: string;
}

export interface LoginRequest {
  email: string;
  password: string;
  organization_slug?: string;
}

export interface CurrentUserResponse {
  id: string;
  email: string;
  full_name: string;
  is_active: boolean;
  organization_id: string;
  role: OrganizationRole;
}

export interface OrganizationResponse {
  id: string;
  name: string;
  slug: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface MemberResponse {
  membership_id: string;
  user_id: string;
  email: string;
  full_name: string;
  role: OrganizationRole;
  is_active: boolean;
  created_at: string;
}

export interface AuditLogResponse {
  id: string;
  organization_id: string;
  actor_user_id: string | null;
  action: string;
  resource_type: string;
  resource_id: string | null;
  request_id: string | null;
  details: Record<string, unknown>;
  created_at: string;
}

export type DocumentType = "pdf" | "docx" | "xlsx" | "csv" | "txt";
export type DocumentStatus = "uploaded" | "processing" | "ready" | "failed";
export type DocumentStage =
  | "upload"
  | "extraction"
  | "normalization"
  | "chunking"
  | "embedding"
  | "completed";

export interface DocumentResponse {
  id: string;
  organization_id: string;
  uploaded_by_user_id: string | null;
  filename: string;
  content_type: string;
  document_type: DocumentType;
  size_bytes: number;
  content_sha256: string;
  status: DocumentStatus;
  current_stage: DocumentStage;
  stage_statuses: Record<string, unknown>;
  doc_metadata: Record<string, unknown>;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentChunkResponse {
  id: string;
  document_id: string;
  chunk_index: number;
  content: string;
  page_number: number;
  section_title: string | null;
  char_start: number;
  char_end: number;
  token_estimate: number;
  language: string;
}

export interface DocumentDeletionResponse {
  document_id: string;
  deleted: boolean;
  chunks_deleted: number;
  storage_deleted: boolean;
}

export interface RagQueryRequest {
  query: string;
  top_k?: number;
  min_score?: number;
  document_ids?: string[];
}

export interface RagCitation {
  citation_index: number;
  document_id: string;
  filename: string;
  chunk_id: string;
  chunk_index: number;
  page_number: number;
  section_title: string | null;
  char_start: number;
  char_end: number;
  score: number;
  excerpt: string;
}

export interface RagUsageSummary {
  embedding_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

export interface RagQueryResponse {
  answer: string;
  grounded: boolean;
  insufficient_evidence: boolean;
  citations: RagCitation[];
  retrieved_chunks_count: number;
  model: string | null;
  embedding_model: string;
  usage: RagUsageSummary;
  latency_ms: number;
}

export type WorkflowStatus =
  | "pending"
  | "running"
  | "awaiting_approval"
  | "completed"
  | "rejected"
  | "failed";

export type ApprovalStatus = "pending" | "approved" | "rejected";
export type ToolRiskLevel = "read_only" | "mutating" | "high_impact";

export interface WorkflowStepTrace {
  step: number;
  action: string;
  tool_name: string | null;
  status: string;
  rationale: string | null;
  output: Record<string, unknown> | null;
  error: string | null;
}

export interface ApprovalRequestResponse {
  id: string;
  organization_id: string;
  workflow_run_id: string;
  requested_by_user_id: string | null;
  decided_by_user_id: string | null;
  tool_name: string;
  risk_level: ToolRiskLevel;
  tool_arguments: Record<string, unknown>;
  rationale: string | null;
  status: ApprovalStatus;
  decision_comment: string | null;
  decided_at: string | null;
  execution_result: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface WorkflowRunResponse {
  id: string;
  organization_id: string;
  created_by_user_id: string | null;
  status: WorkflowStatus;
  goal: string;
  max_steps: number;
  current_step: number;
  final_answer: string | null;
  error_message: string | null;
  steps: WorkflowStepTrace[];
  usage_summary: Record<string, unknown>;
  pending_approval: ApprovalRequestResponse | null;
  created_at: string;
  updated_at: string;
}

export interface ApprovalDecisionResponse {
  approval: ApprovalRequestResponse;
  workflow_run: WorkflowRunResponse;
}
