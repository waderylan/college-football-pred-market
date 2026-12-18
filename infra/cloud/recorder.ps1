param(
    [Parameter(Mandatory)][ValidateSet("dry-run", "start", "arm", "status", "pause", "resume", "stop", "teardown", "season")][string]$Action,
    [string]$Plan = "configs/cloud/pilot.example.json",
    [string]$Project,
    [string]$BillingAccount,
    [string]$ProviderConfig,
    [ValidateSet("synthetic", "provider")][string]$Mode = "synthetic",
    [string]$SeasonCutoff = "2027-01-26T08:00:00Z",
    [switch]$ExistingProject,
    [switch]$Approved,
    # Act on the per-game postseason dispatcher instead of the single-slate job.
    [switch]$Season,
    [string]$First,
    [string]$Last,
    [string[]]$Skip = @()
)

$ErrorActionPreference = "Stop"
$region = "us-central1"
$job = "satlab-recorder"
$registry = "satlab-recorder"
$repository = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path

function Invoke-External {
    param([string]$Binary, [string[]]$Arguments)
    & $Binary @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Binary failed on $($Arguments[0]) ($LASTEXITCODE)"
    }
}

$seasonJob = "satlab-season"
# Dispatch every 15 minutes in the hours capture windows open (UTC), Dec 18 - Jan 26.
$dispatchers = [ordered]@{
    "satlab-season-dec" = "*/15 0-2,15-23 18-31 12 *"
    "satlab-season-jan" = "*/15 0-2,15-23 1-26 1 *"
}

function Set-ScheduleState {
    param([ValidateSet("pause", "resume")][string]$Operation, [string]$Name = $job)
    $state = Invoke-External "gcloud" @("scheduler", "jobs", "describe", $Name, "--location=$region", "--project=$Project", "--format=value(state)")
    if (($Operation -eq "pause" -and $state -eq "PAUSED") -or
        ($Operation -eq "resume" -and $state -eq "ENABLED")) {
        return
    }
    Invoke-External "gcloud" @("scheduler", "jobs", $Operation, $Name, "--location=$region", "--project=$Project", "--quiet")
}

Push-Location $repository
try {
    $bounds = Invoke-External "uv" @("run", "--locked", "python", "-m", "satlab.cloud_worker", "dry-run", "--plan", $Plan) |
        ConvertFrom-Json
    if ($Action -eq "dry-run") {
        $bounds | ConvertTo-Json -Depth 6
        return
    }
    if ($Project -notmatch '^[a-z][a-z0-9-]{4,28}[a-z0-9]$' -or (
        -not $ExistingProject -and $Project -notmatch '^satlab-'
    )) {
        throw "Use the ID of a dedicated satlab- project."
    }
    $bucket = "$Project-satlab-captures"
    if ($Season -and $Action -in @("status", "pause", "resume", "stop")) {
        foreach ($name in $dispatchers.Keys) {
            if ($Action -eq "status") {
                Invoke-External "gcloud" @("scheduler", "jobs", "describe", $name, "--location=$region", "--project=$Project", "--format=table(name.basename(),state,schedule)")
            } elseif ($Action -eq "resume") {
                Set-ScheduleState resume $name
            } else {
                Set-ScheduleState pause $name
            }
        }
        if ($Action -eq "status") {
            Invoke-External "gcloud" @("run", "jobs", "executions", "list", "--job=$seasonJob", "--region=$region", "--project=$Project", "--limit=5")
        }
        if ($Action -eq "stop") {
            Invoke-External "uv" @("run", "--locked", "python", "-m", "satlab.cloud_worker", "stop-season", "--bucket", $bucket)
        }
        return
    }
    if ($Action -eq "season") {
        if (-not $Approved) { throw "Confirm the postseason allowance before arming the season." }
        if (-not $ProviderConfig -or -not (Test-Path -LiteralPath $ProviderConfig -PathType Leaf)) {
            throw "Supply the authorized base data-source config."
        }
        if (-not $First -or -not $Last) { throw "Supply -First and -Last postseason dates (YYYY-MM-DD)." }
        $image = "$region-docker.pkg.dev/$Project/$registry/recorder:season"
        # Build locally so the source submission never includes the data or credentials.
        Invoke-External "docker" @("build", "--platform", "linux/amd64", "-f", "infra/cloud/Dockerfile", "-t", $image, ".")
        Invoke-External "docker" @("push", $image)
        $imageDigest = Invoke-External "gcloud" @("artifacts", "docker", "images", "describe", $image, "--format=value(image_summary.fully_qualified_digest)", "--project=$Project")
        if ($imageDigest -notmatch '@sha256:[0-9a-f]{64}$') { throw "Unable to verify the deployed image digest." }
        $planArgs = @("run", "--locked", "python", "-m", "satlab.cloud_worker", "plan-season", "--bucket", $bucket,
            "--first", $First, "--last", $Last, "--cutoff", $SeasonCutoff, "--settings", (Resolve-Path -LiteralPath $ProviderConfig).Path)
        foreach ($id in $Skip) { $planArgs += @("--skip", $id) }
        Invoke-External "uv" $planArgs
        $worker = "satlab-worker@$Project.iam.gserviceaccount.com"
        $scheduler = "satlab-scheduler@$Project.iam.gserviceaccount.com"
        $envFile = [System.IO.Path]::GetTempFileName()
        try {
            [System.IO.File]::WriteAllText($envFile, (@{
                SATLAB_CLOUD_SEASON = "1"
                SATLAB_CLOUD_BUCKET = $bucket
                SATLAB_CLOUD_MODE = "provider"
            } | ConvertTo-Json))
            # Two tasks so games that open in the same tick each get a worker.
            Invoke-External "gcloud" @("run", "jobs", "deploy", $seasonJob, "--image=$imageDigest", "--region=$region",
                "--project=$Project", "--service-account=$worker", "--tasks=2", "--parallelism=2", "--cpu=1",
                "--memory=1Gi", "--task-timeout=16500s", "--max-retries=1", "--env-vars-file=$envFile", "--labels=workload=satlab-capture", "--quiet")
        } finally {
            Remove-Item -LiteralPath $envFile
        }
        Invoke-External "gcloud" @("run", "jobs", "add-iam-policy-binding", $seasonJob, "--project=$Project", "--region=$region",
            "--member=serviceAccount:$scheduler", "--role=roles/run.invoker", "--quiet")
        $existing = @(Invoke-External "gcloud" @("scheduler", "jobs", "list", "--location=$region", "--project=$Project", "--format=value(name.basename())"))
        foreach ($name in $dispatchers.Keys) {
            $verb = if ($existing -contains $name) { "update" } else { "create" }
            Invoke-External "gcloud" @("scheduler", "jobs", $verb, "http", $name, "--project=$Project", "--location=$region",
                "--schedule=$($dispatchers[$name])", "--time-zone=Etc/UTC", "--http-method=POST", "--max-retry-attempts=0",
                "--oauth-service-account-email=$scheduler", "--oauth-token-scope=https://www.googleapis.com/auth/cloud-platform",
                "--uri=https://run.googleapis.com/v2/projects/$Project/locations/$region/jobs/$($seasonJob):run", "--quiet")
        }
        Write-Output "Season dispatcher armed. Use -Season with pause, resume, stop or status."
        return
    }
    $slot = Get-Content -LiteralPath $Plan -Raw | ConvertFrom-Json
    if ($Action -eq "status") {
        Invoke-External "gcloud" @("scheduler", "jobs", "describe", $job, "--location=$region", "--project=$Project", "--format=table(state,schedule,scheduleTime)")
        Invoke-External "gcloud" @("run", "jobs", "executions", "list", "--job=$job", "--region=$region", "--project=$Project", "--limit=3")
        return
    }
    if ($Action -in @("pause", "stop")) {
        Set-ScheduleState pause
        if ($Action -eq "stop") {
            Invoke-External "uv" @("run", "--locked", "python", "-m", "satlab.cloud_worker", "stop", "--bucket", $bucket, "--id", $slot.recording)
        }
        return
    }
    if (-not $Approved) {
        throw "Confirm the pilot window, eligible credits and gross spend before start. Confirm preservation of the imported capture before teardown."
    }
    if ($Action -eq "teardown") {
        $base = if ($env:SATLAB_HOME) { $env:SATLAB_HOME } else { ".local" }
        $statePath = Join-Path $base "cloud-captures/$($slot.recording).json"
        if (-not (Test-Path -LiteralPath $statePath)) { throw "Import the capture before teardown." }
        $imported = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if (-not $imported.synced_at -or -not $imported.snapshot) { throw "Import the completed capture before teardown." }
        Invoke-External "uv" @("run", "--locked", "satlab", "replay", "verify", "--recording", $slot.recording, "--snapshot", $imported.snapshot)
        Invoke-External "gcloud" @("scheduler", "jobs", "delete", $job, "--location=$region", "--project=$Project", "--quiet")
        Invoke-External "gcloud" @("run", "jobs", "delete", $job, "--region=$region", "--project=$Project", "--quiet")
        Invoke-External "gcloud" @("artifacts", "repositories", "delete", $registry, "--location=$region", "--project=$Project", "--quiet")
        Write-Output "Compute and scheduler removed. The private bucket is retained for review."
        return
    }

    if ($Action -eq "start" -and $BillingAccount -notmatch '^[A-Z0-9]{6}(-[A-Z0-9]{6}){2}$') {
        throw "Supply the verified education billing account ID."
    }
    if ([datetimeoffset]::Parse($slot.expires_at) -gt [datetimeoffset]::Parse($SeasonCutoff)) {
        throw "Keep the entire capture window inside the approved postseason cutoff."
    }
    if ([datetimeoffset]::UtcNow -ge [datetimeoffset]::Parse($slot.start)) {
        throw "The scheduled start has passed. Select a new bounded window."
    }
    $utc = ([datetimeoffset]::Parse($slot.start)).UtcDateTime
    $cron = "$($utc.Minute) $($utc.Hour) $($utc.Day) $($utc.Month) *"
    if ($Action -eq "resume") {
        $scheduled = Invoke-External "gcloud" @("scheduler", "jobs", "describe", $job, "--location=$region", "--project=$Project", "--format=value(schedule)")
        if ($scheduled -ne $cron) { throw "This plan does not match the deployed schedule. Arm the new plan first." }
        Set-ScheduleState resume
        return
    }
    if ($Mode -eq "provider" -and (-not $ProviderConfig -or -not (Test-Path -LiteralPath $ProviderConfig -PathType Leaf))) {
        throw "Supply the private, authorized data-source config to record provider data."
    }
    $providerPath = if ($Mode -eq "provider") { (Resolve-Path -LiteralPath $ProviderConfig).Path } else { $null }
    if ($providerPath) {
        Invoke-External "uv" @("run", "--locked", "python", "-c",
            "import sys; from satlab.core.recording import Settings; cfg = Settings.load(sys.argv[1]); assert cfg.espn_permission.strip() and not cfg.retain_espn and cfg.disk_bytes <= 536870912",
            $providerPath)
    }
    $image = "$region-docker.pkg.dev/$Project/$registry/recorder:pilot"
    $worker = "satlab-worker@$Project.iam.gserviceaccount.com"
    $scheduler = "satlab-scheduler@$Project.iam.gserviceaccount.com"
    if ($Action -eq "start") {
        # Build locally so the source submission never includes the data or credentials.
        Invoke-External "docker" @("build", "--platform", "linux/amd64", "-f", "infra/cloud/Dockerfile", "-t", $image, ".")
        if ($ExistingProject) {
            $linked = Invoke-External "gcloud" @("billing", "projects", "describe", $Project, "--format=value(billingAccountName)")
            if ($linked -ne "billingAccounts/$BillingAccount") { throw "The chosen project is not linked to the selected Education account." }
        } else {
            Invoke-External "gcloud" @("projects", "create", $Project, "--name=Saturday Labs Capture", "--quiet")
            Invoke-External "gcloud" @("billing", "projects", "link", $Project, "--billing-account=$BillingAccount", "--quiet")
        }
        Invoke-External "gcloud" @("services", "enable", "run.googleapis.com", "storage.googleapis.com", "artifactregistry.googleapis.com", "cloudscheduler.googleapis.com", "cloudbilling.googleapis.com", "billingbudgets.googleapis.com", "iam.googleapis.com", "--project=$Project", "--quiet")
        $number = Invoke-External "gcloud" @("projects", "describe", $Project, "--format=value(projectNumber)")
        $budgetArgs = @("billing", "budgets", "create", "--billing-account=$BillingAccount", "--billing-project=$Project",
            "--display-name=Saturday Labs gross spend ($Project)", "--budget-amount=20USD",
            "--filter-projects=projects/$number", "--credit-types-treatment=exclude-all-credits",
            "--threshold-rule=percent=0.25", "--threshold-rule=percent=0.75", "--quiet")
        if ($ExistingProject) { $budgetArgs += "--filter-labels=workload=satlab-capture" }
        Invoke-External "gcloud" $budgetArgs
        foreach ($account in @("satlab-worker", "satlab-scheduler")) {
            Invoke-External "gcloud" @("iam", "service-accounts", "create", $account, "--project=$Project", "--quiet")
        }
        Invoke-External "gcloud" @("iam", "roles", "create", "satlabCaptureObjects", "--project=$Project",
            "--title=Saturday Labs capture objects", "--permissions=storage.objects.get,storage.objects.create,storage.objects.delete", "--stage=GA", "--quiet")
        Invoke-External "gcloud" @("artifacts", "repositories", "create", $registry, "--repository-format=docker", "--location=$region", "--project=$Project", "--quiet")
        Invoke-External "gcloud" @("storage", "buckets", "create", "gs://$bucket", "--location=$region", "--project=$Project", "--uniform-bucket-level-access", "--public-access-prevention", "--quiet")
        Invoke-External "gcloud" @("storage", "buckets", "update", "gs://$bucket", "--update-labels=workload=satlab-capture", "--quiet")
        Invoke-External "gcloud" @("storage", "buckets", "add-iam-policy-binding", "gs://$bucket", "--member=serviceAccount:$worker", "--role=projects/$Project/roles/satlabCaptureObjects", "--quiet")
        Invoke-External "gcloud" @("auth", "configure-docker", "$region-docker.pkg.dev", "--quiet")
        Invoke-External "docker" @("push", $image)
    } else {
        Set-ScheduleState pause
        $executions = Invoke-External "gcloud" @("run", "jobs", "executions", "list", "--job=$job", "--region=$region", "--project=$Project", "--format=json") |
            ConvertFrom-Json
        $active = $executions | Where-Object { -not $_.status.completionTime }
        if ($active) { throw "A capture is still running. Wait for it to finish before arming another slate." }
    }
    Invoke-External "uv" @("run", "--locked", "python", "-m", "satlab.cloud_worker", "reserve", "--bucket", $bucket, "--plan", $Plan)
    if ($providerPath) {
        Invoke-External "gcloud" @("storage", "cp", $providerPath, "gs://$bucket/captures/$($slot.recording)/settings.yaml", "--if-generation-match=0", "--quiet")
    }
    $imageDigest = Invoke-External "gcloud" @("artifacts", "docker", "images", "describe", $image, "--format=value(image_summary.fully_qualified_digest)", "--project=$Project")
    if ($imageDigest -notmatch '@sha256:[0-9a-f]{64}$') { throw "Unable to verify the deployed image digest." }
    $envFile = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllText($envFile, (@{
            SATLAB_CLOUD_PLAN = ($slot | ConvertTo-Json -Compress)
            SATLAB_CLOUD_BUCKET = $bucket
            SATLAB_CLOUD_MODE = $Mode
        } | ConvertTo-Json))
        Invoke-External "gcloud" @("run", "jobs", "deploy", $job, "--image=$imageDigest", "--region=$region",
            "--project=$Project", "--service-account=$worker", "--tasks=1", "--parallelism=1", "--cpu=1",
            "--memory=1Gi", "--task-timeout=$($bounds.timeout_seconds)s", "--max-retries=$($slot.max_retries)", "--env-vars-file=$envFile", "--labels=workload=satlab-capture", "--quiet")
    } finally {
        Remove-Item -LiteralPath $envFile
    }
    Invoke-External "gcloud" @("run", "jobs", "add-iam-policy-binding", $job, "--project=$Project", "--region=$region",
        "--member=serviceAccount:$scheduler", "--role=roles/run.invoker", "--quiet")
    $scheduleAction = if ($Action -eq "start") { "create" } else { "update" }
    Invoke-External "gcloud" @("scheduler", "jobs", $scheduleAction, "http", $job, "--project=$Project", "--location=$region",
        "--schedule=$cron", "--time-zone=Etc/UTC", "--http-method=POST", "--max-retry-attempts=0",
        "--oauth-service-account-email=$scheduler", "--oauth-token-scope=https://www.googleapis.com/auth/cloud-platform",
        "--uri=https://run.googleapis.com/v2/projects/$Project/locations/$region/jobs/$($job):run", "--quiet")
    if ($Action -eq "arm") {
        Write-Output "New slate configured. Run the resume action when ready to enable it."
    }
} finally {
    Pop-Location
}
