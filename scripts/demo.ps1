<#
.SYNOPSIS
Reproducible end-to-end demonstration of the Enterprise AI Knowledge & Workflow Platform.

.DESCRIPTION
Verifies API health, registers a fresh demo organization, uploads bilingual (English and Persian)
documents, discovers MCP-compatible tools, inspects the data retention policy, and — when an
LLM/Embedding API key is configured — runs ingestion, multi-turn hybrid RAG chat, deterministic
Gregorian/Shamsi contract expiry analysis, and a HITL-gated workflow.
#>
[CmdletBinding()]
param(
    [string]$ApiBaseUrl = "http://localhost:8000"
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Net.Http

$baseUrl = $ApiBaseUrl.TrimEnd("/")
$runId = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$email = "demo-$runId@acme.example"
$password = "DemoPassword123!"
$orgSlug = "demo-org-$runId"

function Write-Section([string]$Title) {
    Write-Host ""
    Write-Host "=== $Title ===" -ForegroundColor Cyan
}

function Upload-TextDocument {
    param(
        [string]$Token,
        [string]$Filename,
        [string]$Content
    )

    $client = [System.Net.Http.HttpClient]::new()
    try {
        $client.DefaultRequestHeaders.Authorization =
            [System.Net.Http.Headers.AuthenticationHeaderValue]::new("Bearer", $Token)
        $multipart = [System.Net.Http.MultipartFormDataContent]::new()
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Content)
        $fileContent = [System.Net.Http.ByteArrayContent]::new($bytes)
        $fileContent.Headers.ContentType =
            [System.Net.Http.Headers.MediaTypeHeaderValue]::Parse("text/plain")
        $multipart.Add($fileContent, "file", $Filename)

        $response = $client.PostAsync("$baseUrl/api/v1/documents", $multipart).GetAwaiter().GetResult()
        $body = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        if (-not $response.IsSuccessStatusCode) {
            throw "Upload failed ($($response.StatusCode)): $body"
        }
        return ($body | ConvertFrom-Json)
    }
    finally {
        $client.Dispose()
    }
}

Write-Section "1. Health & Readiness"
$health = Invoke-RestMethod -Uri "$baseUrl/health" -Method Get
$ready = Invoke-RestMethod -Uri "$baseUrl/ready" -Method Get
Write-Host "Health: $($health.status) | Readiness: $($ready.status)" -ForegroundColor Green

Write-Section "2. Register Demo Organization"
$regPayload = @{
    email             = $email
    password          = $password
    full_name         = "Demo Owner"
    organization_name = "Acme Demo Corp"
    organization_slug = $orgSlug
} | ConvertTo-Json

$auth = Invoke-RestMethod `
    -Uri "$baseUrl/api/v1/auth/register" `
    -Method Post `
    -ContentType "application/json" `
    -Body $regPayload

$token = $auth.tokens.access_token
$headers = @{ Authorization = "Bearer $token" }
Write-Host "Registered org '$($auth.organization.slug)' as $($auth.user.email) ($($auth.organization.role))" -ForegroundColor Green

Write-Section "3. Upload Bilingual Documents (English & Persian)"
$enDoc = Upload-TextDocument -Token $token -Filename "vendor_policy_en.txt" -Content @"
Section 1: Annual Leave

Full-time employees receive 20 days of paid annual leave per calendar year.

Section 2: Vendor Contract Expiry

Contract CNT-9042-IR with Alpha Cloud expires on 2027-01-15 with 30 days advance renewal notice to renewals@acme.example.
"@

$faDoc = Upload-TextDocument -Token $token -Filename "contract_fa.txt" -Content @"
ماده ۱: مدت قرارداد

قرارداد پشتیبانی نرم‌افزاری شرکت پارس با کد PRS-405 در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود و تمدید آن نیازمند اطلاع ۳۰ روز پیش از انقضا است.
"@

Write-Host "Uploaded EN doc: $($enDoc.id) ($($enDoc.filename))" -ForegroundColor Green
Write-Host "Uploaded FA doc: $($faDoc.id) ($($faDoc.filename))" -ForegroundColor Green

Write-Section "4. Discover MCP-Compatible Tools & Privacy Retention Policy"
$tools = Invoke-RestMethod -Uri "$baseUrl/api/v1/tools" -Method Get -Headers $headers
foreach ($tool in $tools) {
    Write-Host " - $($tool.name) [risk=$($tool.annotations.riskLevel), approval=$($tool.annotations.requiresApproval)]"
}
$retention = Invoke-RestMethod -Uri "$baseUrl/api/v1/organizations/current/retention" -Method Get -Headers $headers
Write-Host "Retention windows: conversations=$($retention.conversations_days)d, workflows=$($retention.workflow_runs_days)d, audits=$($retention.audit_logs_days)d" -ForegroundColor Green

Write-Section "5. Ingest, Multi-Turn Hybrid RAG, Contract Expiry Analysis & HITL Workflow"
try {
    $ingEn = Invoke-RestMethod -Uri "$baseUrl/api/v1/documents/$($enDoc.id)/ingest" -Method Post -Headers $headers
    $ingFa = Invoke-RestMethod -Uri "$baseUrl/api/v1/documents/$($faDoc.id)/ingest" -Method Post -Headers $headers
    Write-Host "Ingested EN chunks: $($ingEn.doc_metadata.chunk_count) | FA chunks: $($ingFa.doc_metadata.chunk_count)" -ForegroundColor Green

    $conv = Invoke-RestMethod -Uri "$baseUrl/api/v1/conversations" -Method Post -Headers $headers -ContentType "application/json" -Body "{}"
    $msgPayload = @{
        query          = "When does contract CNT-9042-IR expire?"
        top_k          = 5
        retrieval_mode = "hybrid"
        use_reranker   = $true
    } | ConvertTo-Json
    $ragResp = Invoke-RestMethod `
        -Uri "$baseUrl/api/v1/conversations/$($conv.id)/messages" `
        -Method Post `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $msgPayload
    Write-Host "Hybrid RAG Grounded: $($ragResp.grounded) | Mode: $($ragResp.retrieval_mode) | Prompt: $($ragResp.prompt_id)@$($ragResp.prompt_version)" -ForegroundColor Green
    Write-Host "Answer: $($ragResp.answer)"

    $expiryPayload = @{
        window_days    = 100
        reference_date = "2026-12-14"
    } | ConvertTo-Json
    $expiry = Invoke-RestMethod `
        -Uri "$baseUrl/api/v1/analysis/contracts/expiring" `
        -Method Post `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $expiryPayload
    Write-Host "Contract Expiry Scan: expiring=$($expiry.expiring_count) / scanned=$($expiry.total_documents_scanned)" -ForegroundColor Green

    $wfPayload = @{
        goal            = "Find expiring contracts, draft renewal email, and request approval to send."
        max_steps       = 6
        idempotency_key = "demo-wf-$runId"
    } | ConvertTo-Json
    $wfResp = Invoke-RestMethod `
        -Uri "$baseUrl/api/v1/workflows/runs" `
        -Method Post `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $wfPayload
    Write-Host "Workflow Run $($wfResp.id) status: $($wfResp.status)" -ForegroundColor Green
    if ($null -ne $wfResp.pending_approval) {
        Write-Host "HITL Approval Created: $($wfResp.pending_approval.id) | SHA-256: $($wfResp.pending_approval.payload_hash.Substring(0, 16))..." -ForegroundColor Yellow
    }
}
catch {
    Write-Host "Skipping live LLM/Embedding calls (configure LLM_API_KEY in .env to run full AI demo): $($_.Exception.Message)" -ForegroundColor Yellow
}

Write-Section "6. Verify Content-Free Audit Trail & Prometheus Metrics"
$audits = Invoke-RestMethod -Uri "$baseUrl/api/v1/organizations/current/audit-logs?limit=10" -Method Get -Headers $headers
Write-Host "Audit events recorded: $($audits.Count)" -ForegroundColor Green
$audits | Select-Object -First 5 | ForEach-Object {
    Write-Host " - $($_.action) ($($_.resource_type))"
}

$metricsText = Invoke-RestMethod -Uri "$baseUrl/metrics" -Method Get
$metricLines = ($metricsText -split "`n" | Where-Object { $_ -match "^(http_requests_total|rag_queries_total|workflow_runs_total)" } | Select-Object -First 5)
Write-Host "Sample Prometheus metrics:" -ForegroundColor Green
$metricLines | ForEach-Object { Write-Host " $_" }

Write-Host ""
Write-Host "Demo complete. Sign in to http://localhost:5173 with $email / $password (slug: $orgSlug)" -ForegroundColor Cyan
