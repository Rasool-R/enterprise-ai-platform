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
export type IngestionJobStatus = "queued" | "running" | "retrying" | "succeeded" | "failed";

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

export interface IngestionJobResponse {
  id: string;
  organization_id: string;
  document_id: string;
  requested_by_user_id: string | null;
  celery_task_id: string | null;
  status: IngestionJobStatus;
  attempt_count: number;
  max_retries: number;
  started_at: string | null;
  completed_at: string | null;
  error_code: string | null;
  error_message: string | null;
  result_summary: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export type RetrievalMode = "dense" | "keyword" | "hybrid";

export interface RagQueryRequest {
  query: string;
  top_k?: number;
  min_score?: number;
  document_ids?: string[];
  retrieval_mode?: RetrievalMode;
  use_reranker?: boolean;
  conversation_id?: string;
  rewrite_followup?: boolean;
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
  retrieval_mode: RetrievalMode;
  reranked: boolean;
  conversation_id: string | null;
  rewritten_query: string | null;
  prompt_id: string;
  prompt_version: string;
  context_tokens_used: number;
  model: string | null;
  embedding_model: string;
  usage: RagUsageSummary;
  latency_ms: number;
}

export interface ConversationResponse {
  id: string;
  organization_id: string;
  user_id: string | null;
  title: string;
  summary: string | null;
  summarized_message_count: number;
  total_tokens_used: number;
  total_cost_usd: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationMessageResponse {
  id: string;
  conversation_id: string;
  sequence_number: number;
  role: "user" | "assistant";
  content: string;
  rewritten_query: string | null;
  citations: RagCitation[];
  grounded: boolean | null;
  prompt_id: string | null;
  prompt_version: string | null;
  token_count: number;
  estimated_cost_usd: number;
  created_at: string;
}

export interface ConversationDetailResponse extends ConversationResponse {
  messages: ConversationMessageResponse[];
}

export interface ConversationDeletionResponse {
  conversation_id: string;
  deleted: boolean;
  messages_deleted: number;
}

export type CalendarType = "gregorian" | "shamsi";
export type ContractExpiryStatus =
  | "expiring_within_window"
  | "expired"
  | "active_outside_window"
  | "undetermined";

export interface EvidenceReference {
  citation_index: number;
  document_id: string;
  filename: string;
  chunk_id: string;
  chunk_index: number;
  page_number: number;
  section_title: string | null;
  char_start: number;
  char_end: number;
  score: number | null;
  excerpt: string;
}

export interface AnalysisUsageSummary {
  embedding_tokens: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

export interface ContractExpiryAnalysisRequest {
  window_days: number;
  reference_date?: string;
  document_ids?: string[];
  include_non_expiring?: boolean;
  use_llm_fallback?: boolean;
}

export interface ContractExpiryRecord {
  document_id: string;
  filename: string;
  status: ContractExpiryStatus;
  extraction_method: "deterministic" | "llm_validated" | "none";
  contract_reference: string | null;
  expiry_date_gregorian: string | null;
  expiry_date_shamsi: string | null;
  source_calendar: CalendarType | null;
  raw_date_text: string | null;
  days_until_expiry: number | null;
  renewal_notice_days: number | null;
  owner_email: string | null;
  evidence: EvidenceReference | null;
  notes: string | null;
}

export interface ContractExpiryAnalysisResponse {
  reference_date: string;
  window_days: number;
  total_documents_scanned: number;
  expiring_count: number;
  expired_count: number;
  active_outside_window_count: number;
  undetermined_count: number;
  contracts: ContractExpiryRecord[];
  prompt_id: string | null;
  prompt_version: string | null;
  usage: AnalysisUsageSummary;
  latency_ms: number;
}

export interface ProposalComparisonRequest {
  document_ids: string[];
  criteria: string[];
  top_k_per_criterion?: number;
  min_score?: number;
  retrieval_mode?: RetrievalMode;
  use_reranker?: boolean;
}

export interface ProposalCriterionAssessment {
  document_id: string;
  filename: string;
  criterion: string;
  assessment: string;
  key_value: string | null;
  grounded: boolean;
  insufficient_evidence: boolean;
  citations: EvidenceReference[];
}

export interface ProposalDocumentComparison {
  document_id: string;
  filename: string;
  grounded_criteria_count: number;
  insufficient_evidence_count: number;
  assessments: ProposalCriterionAssessment[];
}

export interface CriterionComparisonRow {
  criterion: string;
  entries: ProposalCriterionAssessment[];
}

export interface ProposalComparisonResponse {
  criteria: string[];
  retrieval_mode: RetrievalMode;
  reranked: boolean;
  documents: ProposalDocumentComparison[];
  criteria_matrix: CriterionComparisonRow[];
  prompt_id: string;
  prompt_version: string;
  usage: AnalysisUsageSummary;
  latency_ms: number;
}

export type WorkflowStatus =
  | "pending"
  | "running"
  | "awaiting_approval"
  | "completed"
  | "rejected"
  | "cancelled"
  | "failed";

export type ApprovalStatus = "pending" | "approved" | "rejected" | "cancelled" | "expired";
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
  cancelled_by_user_id: string | null;
  tool_name: string;
  risk_level: ToolRiskLevel;
  tool_arguments: Record<string, unknown>;
  payload_hash: string;
  rationale: string | null;
  status: ApprovalStatus;
  expires_at: string | null;
  is_expired: boolean;
  decision_comment: string | null;
  decided_at: string | null;
  cancelled_at: string | null;
  execution_result: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface WorkflowRunResponse {
  id: string;
  organization_id: string;
  created_by_user_id: string | null;
  idempotency_key: string | null;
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

export interface RetentionPolicyResponse {
  organization_id: string;
  audit_logs_days: number;
  conversations_days: number;
  workflow_runs_days: number;
  ingestion_jobs_days: number;
  implemented_rights: string[];
  not_yet_implemented_rights: string[];
}

export interface RetentionPurgeResponse {
  organization_id: string;
  dry_run: boolean;
  executed_at: string;
  conversations_purged: number;
  workflow_runs_purged: number;
  ingestion_jobs_purged: number;
  audit_logs_purged: number;
}

export interface UserDeletionResponse {
  user_id: string;
  deleted: boolean;
  memberships_removed: number;
  conversations_deleted: number;
  cache_keys_cleared: number;
}

export interface OrganizationDeletionResponse {
  organization_id: string;
  deleted: boolean;
  documents_deleted: number;
  storage_files_deleted: number;
  chunks_deleted: number;
  conversations_deleted: number;
  workflows_deleted: number;
  cache_keys_cleared: number;
}
