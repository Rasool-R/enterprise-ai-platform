import type {
  ApprovalDecisionResponse,
  ApprovalRequestResponse,
  ApprovalStatus,
  AuditLogResponse,
  AuthOrganizationSummary,
  AuthResponse,
  AuthUserSummary,
  ContractExpiryAnalysisRequest,
  ContractExpiryAnalysisResponse,
  ConversationDeletionResponse,
  ConversationDetailResponse,
  ConversationResponse,
  CurrentUserResponse,
  DocumentChunkResponse,
  DocumentDeletionResponse,
  DocumentResponse,
  IngestionJobResponse,
  IngestionJobStatus,
  LoginRequest,
  MemberResponse,
  OrganizationDeletionResponse,
  OrganizationResponse,
  OrganizationRole,
  ProposalComparisonRequest,
  ProposalComparisonResponse,
  RagQueryRequest,
  RagQueryResponse,
  RegisterRequest,
  RetentionPolicyResponse,
  RetentionPurgeResponse,
  UserDeletionResponse,
  WorkflowRunResponse,
} from "../types/api";

const STORAGE_KEY = "enterprise_ai_session_v1";

export interface StoredSession {
  accessToken: string;
  refreshToken: string;
  user: AuthUserSummary;
  organization: AuthOrganizationSummary;
}

export interface RagStreamCallbacks {
  onStatus?: (stage: string) => void;
  onDelta?: (text: string) => void;
}

export class ApiError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId: string | null;

  constructor(
    message: string,
    status: number,
    errorCode = "api_error",
    requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorCode = errorCode;
    this.requestId = requestId;
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  return (configured && configured.trim() ? configured : "http://127.0.0.1:8000").replace(
    /\/+$/,
    "",
  );
}

export function loadStoredSession(): StoredSession | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredSession>;
    if (!parsed.accessToken || !parsed.refreshToken || !parsed.user || !parsed.organization) {
      return null;
    }
    return parsed as StoredSession;
  } catch {
    return null;
  }
}

export function saveStoredSession(session: StoredSession): void {
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(session));
}

export function clearStoredSession(): void {
  window.localStorage.removeItem(STORAGE_KEY);
}

export function toStoredSession(auth: AuthResponse): StoredSession {
  return {
    accessToken: auth.tokens.access_token,
    refreshToken: auth.tokens.refresh_token,
    user: auth.user,
    organization: auth.organization,
  };
}

let onSessionUpdated: ((session: StoredSession | null) => void) | null = null;

export function registerSessionListener(
  listener: ((session: StoredSession | null) => void) | null,
): void {
  onSessionUpdated = listener;
}

async function parseErrorResponse(response: Response): Promise<ApiError> {
  try {
    const payload = (await response.json()) as {
      message?: string;
      detail?: string;
      error_code?: string;
      request_id?: string;
    };
    const msg =
      payload.message ||
      (typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status})`);
    return new ApiError(
      msg,
      response.status,
      payload.error_code ?? `http_${response.status}`,
      payload.request_id ?? null,
    );
  } catch {
    return new ApiError(`Request failed (${response.status})`, response.status);
  }
}

async function attemptTokenRefresh(current: StoredSession): Promise<StoredSession | null> {
  const response = await fetch(`${getApiBaseUrl()}/api/v1/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: current.refreshToken }),
  });
  if (!response.ok) {
    clearStoredSession();
    onSessionUpdated?.(null);
    return null;
  }
  const auth = (await response.json()) as AuthResponse;
  const refreshed = toStoredSession(auth);
  saveStoredSession(refreshed);
  onSessionUpdated?.(refreshed);
  return refreshed;
}

async function authorizedFetch(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    formData?: FormData;
    auth?: boolean;
    accept?: string;
  } = {},
): Promise<Response> {
  const { method = "GET", body, formData, auth = true, accept } = options;
  const url = `${getApiBaseUrl()}${path}`;

  const execute = async (token: string | null): Promise<Response> => {
    const headers = new Headers();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (accept) {
      headers.set("Accept", accept);
    }
    let requestBody: BodyInit | undefined;
    if (formData) {
      requestBody = formData;
    } else if (body !== undefined) {
      headers.set("Content-Type", "application/json");
      requestBody = JSON.stringify(body);
    }
    return fetch(url, { method, headers, body: requestBody });
  };

  const session = auth ? loadStoredSession() : null;
  let response = await execute(session?.accessToken ?? null);

  if (response.status === 401 && auth && session?.refreshToken) {
    const refreshed = await attemptTokenRefresh(session);
    if (refreshed) {
      response = await execute(refreshed.accessToken);
    }
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response;
}

async function request<T>(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    formData?: FormData;
    auth?: boolean;
  } = {},
): Promise<T> {
  const response = await authorizedFetch(path, options);
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

async function streamRagEndpoint(
  path: string,
  body: unknown,
  callbacks: RagStreamCallbacks = {},
): Promise<RagQueryResponse> {
  const response = await authorizedFetch(path, {
    method: "POST",
    body,
    accept: "text/event-stream",
  });

  if (!response.body) {
    throw new ApiError("Streaming response body is unavailable.", 500, "stream_unavailable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalPayload: RagQueryResponse | null = null;

  const consumeBlock = (rawBlock: string) => {
    const block = rawBlock.trim();
    if (!block) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    if (eventName === "status" && typeof parsed.stage === "string") {
      callbacks.onStatus?.(parsed.stage);
    } else if (eventName === "delta" && typeof parsed.text === "string") {
      callbacks.onDelta?.(parsed.text);
    } else if (eventName === "final") {
      finalPayload = parsed as unknown as RagQueryResponse;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      consumeBlock(part);
    }
  }

  if (buffer.trim()) {
    consumeBlock(buffer);
  }

  if (!finalPayload) {
    throw new ApiError("Stream completed without a verified final response.", 502, "stream_incomplete");
  }
  return finalPayload;
}

export const apiClient = {
  register(payload: RegisterRequest): Promise<AuthResponse> {
    return request<AuthResponse>("/api/v1/auth/register", {
      method: "POST",
      body: payload,
      auth: false,
    });
  },

  login(payload: LoginRequest): Promise<AuthResponse> {
    return request<AuthResponse>("/api/v1/auth/login", {
      method: "POST",
      body: payload,
      auth: false,
    });
  },

  getMe(): Promise<CurrentUserResponse> {
    return request<CurrentUserResponse>("/api/v1/users/me");
  },

  deleteCurrentUser(): Promise<UserDeletionResponse> {
    return request<UserDeletionResponse>("/api/v1/users/me", { method: "DELETE" });
  },

  getCurrentOrganization(): Promise<OrganizationResponse> {
    return request<OrganizationResponse>("/api/v1/organizations/current");
  },

  updateCurrentOrganization(name: string): Promise<OrganizationResponse> {
    return request<OrganizationResponse>("/api/v1/organizations/current", {
      method: "PATCH",
      body: { name },
    });
  },

  deleteCurrentOrganization(confirmSlug: string): Promise<OrganizationDeletionResponse> {
    return request<OrganizationDeletionResponse>("/api/v1/organizations/current", {
      method: "DELETE",
      body: { confirm_slug: confirmSlug },
    });
  },

  getRetentionPolicy(): Promise<RetentionPolicyResponse> {
    return request<RetentionPolicyResponse>("/api/v1/organizations/current/retention");
  },

  purgeRetentionData(dryRun: boolean): Promise<RetentionPurgeResponse> {
    return request<RetentionPurgeResponse>("/api/v1/organizations/current/retention/purge", {
      method: "POST",
      body: { dry_run: dryRun },
    });
  },

  listMembers(): Promise<MemberResponse[]> {
    return request<MemberResponse[]>("/api/v1/organizations/current/members");
  },

  addMember(payload: {
    email: string;
    full_name: string;
    password?: string;
    role: OrganizationRole;
  }): Promise<MemberResponse> {
    return request<MemberResponse>("/api/v1/organizations/current/members", {
      method: "POST",
      body: payload,
    });
  },

  listAuditLogs(limit = 50): Promise<AuditLogResponse[]> {
    return request<AuditLogResponse[]>(`/api/v1/organizations/current/audit-logs?limit=${limit}`);
  },

  listDocuments(): Promise<DocumentResponse[]> {
    return request<DocumentResponse[]>("/api/v1/documents");
  },

  uploadDocument(file: File): Promise<DocumentResponse> {
    const formData = new FormData();
    formData.append("file", file);
    return request<DocumentResponse>("/api/v1/documents", {
      method: "POST",
      formData,
    });
  },

  ingestDocument(documentId: string): Promise<DocumentResponse> {
    return request<DocumentResponse>(`/api/v1/documents/${documentId}/ingest`, {
      method: "POST",
    });
  },

  enqueueDocumentIngestion(documentId: string): Promise<IngestionJobResponse> {
    return request<IngestionJobResponse>(`/api/v1/documents/${documentId}/ingest/async`, {
      method: "POST",
    });
  },

  listDocumentJobs(documentId: string): Promise<IngestionJobResponse[]> {
    return request<IngestionJobResponse[]>(`/api/v1/documents/${documentId}/jobs`);
  },

  listJobs(status?: IngestionJobStatus): Promise<IngestionJobResponse[]> {
    const query = status ? `?status=${status}` : "";
    return request<IngestionJobResponse[]>(`/api/v1/jobs${query}`);
  },

  listDocumentChunks(documentId: string): Promise<DocumentChunkResponse[]> {
    return request<DocumentChunkResponse[]>(`/api/v1/documents/${documentId}/chunks`);
  },

  deleteDocument(documentId: string): Promise<DocumentDeletionResponse> {
    return request<DocumentDeletionResponse>(`/api/v1/documents/${documentId}`, {
      method: "DELETE",
    });
  },

  queryRag(payload: RagQueryRequest): Promise<RagQueryResponse> {
    return request<RagQueryResponse>("/api/v1/rag/query", {
      method: "POST",
      body: payload,
    });
  },

  streamRagQuery(
    payload: RagQueryRequest,
    callbacks?: RagStreamCallbacks,
  ): Promise<RagQueryResponse> {
    return streamRagEndpoint("/api/v1/rag/query/stream", payload, callbacks);
  },

  createConversation(title?: string): Promise<ConversationResponse> {
    return request<ConversationResponse>("/api/v1/conversations", {
      method: "POST",
      body: title ? { title } : {},
    });
  },

  listConversations(): Promise<ConversationResponse[]> {
    return request<ConversationResponse[]>("/api/v1/conversations");
  },

  getConversation(conversationId: string): Promise<ConversationDetailResponse> {
    return request<ConversationDetailResponse>(`/api/v1/conversations/${conversationId}`);
  },

  deleteConversation(conversationId: string): Promise<ConversationDeletionResponse> {
    return request<ConversationDeletionResponse>(`/api/v1/conversations/${conversationId}`, {
      method: "DELETE",
    });
  },

  sendConversationMessage(
    conversationId: string,
    payload: Omit<RagQueryRequest, "conversation_id">,
  ): Promise<RagQueryResponse> {
    return request<RagQueryResponse>(`/api/v1/conversations/${conversationId}/messages`, {
      method: "POST",
      body: payload,
    });
  },

  streamConversationMessage(
    conversationId: string,
    payload: Omit<RagQueryRequest, "conversation_id">,
    callbacks?: RagStreamCallbacks,
  ): Promise<RagQueryResponse> {
    return streamRagEndpoint(
      `/api/v1/conversations/${conversationId}/messages/stream`,
      payload,
      callbacks,
    );
  },

  analyzeExpiringContracts(
    payload: ContractExpiryAnalysisRequest,
  ): Promise<ContractExpiryAnalysisResponse> {
    return request<ContractExpiryAnalysisResponse>("/api/v1/analysis/contracts/expiring", {
      method: "POST",
      body: payload,
    });
  },

  compareProposals(payload: ProposalComparisonRequest): Promise<ProposalComparisonResponse> {
    return request<ProposalComparisonResponse>("/api/v1/analysis/proposals/compare", {
      method: "POST",
      body: payload,
    });
  },

  startWorkflowRun(
    goal: string,
    maxSteps = 5,
    idempotencyKey?: string,
  ): Promise<WorkflowRunResponse> {
    return request<WorkflowRunResponse>("/api/v1/workflows/runs", {
      method: "POST",
      body: {
        goal,
        max_steps: maxSteps,
        idempotency_key: idempotencyKey || undefined,
      },
    });
  },

  listWorkflowRuns(): Promise<WorkflowRunResponse[]> {
    return request<WorkflowRunResponse[]>("/api/v1/workflows/runs");
  },

  cancelWorkflowRun(runId: string, comment?: string): Promise<WorkflowRunResponse> {
    return request<WorkflowRunResponse>(`/api/v1/workflows/runs/${runId}/cancel`, {
      method: "POST",
      body: comment ? { comment } : {},
    });
  },

  listApprovals(status?: ApprovalStatus): Promise<ApprovalRequestResponse[]> {
    const query = status ? `?status=${status}` : "";
    return request<ApprovalRequestResponse[]>(`/api/v1/approvals${query}`);
  },

  approveRequest(
    approvalId: string,
    comment?: string,
    expectedPayloadHash?: string,
  ): Promise<ApprovalDecisionResponse> {
    return request<ApprovalDecisionResponse>(`/api/v1/approvals/${approvalId}/approve`, {
      method: "POST",
      body: {
        comment: comment || undefined,
        expected_payload_hash: expectedPayloadHash || undefined,
      },
    });
  },

  rejectRequest(approvalId: string, comment?: string): Promise<ApprovalDecisionResponse> {
    return request<ApprovalDecisionResponse>(`/api/v1/approvals/${approvalId}/reject`, {
      method: "POST",
      body: comment ? { comment } : {},
    });
  },

  cancelApprovalRequest(approvalId: string, comment?: string): Promise<ApprovalDecisionResponse> {
    return request<ApprovalDecisionResponse>(`/api/v1/approvals/${approvalId}/cancel`, {
      method: "POST",
      body: comment ? { comment } : {},
    });
  },
};
