<#
.SYNOPSIS
Reproducible end-to-end demonstration of the Enterprise AI Knowledge & Workflow Platform.

.DESCRIPTION
Verifies API health, registers a fresh demo organization, uploads bilingual (English and Persian)
documents, inspects MCP tool schemas, and — when an LLM/Embedding API key is configured — runs
document ingestion, grounded RAG queries with citations, and a LangGraph workflow check.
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

The Alpha Cloud support contract expires on 2027-01-15 with 30 days advance renewal notice.
"@

$faDoc = Upload-TextDocument -Token $token -Filename "contract_fa.txt" -Content @"
ماده ۱: مدت قرارداد

قرارداد پشتیبانی نرم‌افزاری شرکت پارس در تاریخ ۱۴۰۵/۱۲/۲۹ منقضی می‌شود و تمدید آن منوط به توافق کتبی طرفین است.
"@

Write-Host "Uploaded EN doc: $($enDoc.id) ($($enDoc.filename))" -ForegroundColor Green
Write-Host "Uploaded FA doc: $($faDoc.id) ($($faDoc.filename))" -ForegroundColor Green

Write-Section "4. Discover MCP-Compatible Tools"
$tools = Invoke-RestMethod -Uri "$baseUrl/api/v1/tools" -Method Get -Headers $headers
foreach ($tool in $tools) {
    Write-Host " - $($tool.name) [risk=$($tool.annotations.riskLevel), approval=$($tool.annotations.requiresApproval)]"
}

Write-Section "5. Ingest Documents & Execute Grounded RAG / Agent Workflow"
try {
    $ingEn = Invoke-RestMethod -Uri "$baseUrl/api/v1/documents/$($enDoc.id)/ingest" -Method Post -Headers $headers
    $ingFa = Invoke-RestMethod -Uri "$baseUrl/api/v1/documents/$($faDoc.id)/ingest" -Method Post -Headers $headers
    Write-Host "Ingested EN chunks: $($ingEn.doc_metadata.chunk_count) | FA chunks: $($ingFa.doc_metadata.chunk_count)" -ForegroundColor Green

    $ragPayload = @{
        query = "When does the Alpha Cloud support contract expire?"
        top_k = 5
    } | ConvertTo-Json
    $ragResp = Invoke-RestMethod `
        -Uri "$baseUrl/api/v1/rag/query" `
        -Method Post `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $ragPayload

    Write-Host "RAG Grounded: $($ragResp.grounded) | Citations: $($ragResp.citations.Count) | Cost: `$$($ragResp.usage.estimated_cost_usd)" -ForegroundColor Green
    Write-Host "Answer: $($ragResp.answer)"

    $wfPayload = @{
        goal      = "Check when the Alpha Cloud contract expires and open a renewal compliance ticket."
        max_steps = 5
    } | ConvertTo-Json
    $wfResp = Invoke-RestMethod `
        -Uri "$baseUrl/api/v1/workflows/runs" `
        -Method Post `
        -Headers $headers `
        -ContentType "application/json" `
        -Body $wfPayload

    Write-Host "Workflow Run $($wfResp.id) status: $($wfResp.status)" -ForegroundColor Green
    if ($null -ne $wfResp.pending_approval) {
        Write-Host "HITL Approval Created: $($wfResp.pending_approval.id) for tool '$($wfResp.pending_approval.tool_name)'" -ForegroundColor Yellow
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
