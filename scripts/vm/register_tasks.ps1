<#
.SYNOPSIS
    Registers the daily custom-loss LSTM submissions in the Windows Task Scheduler.

.DESCRIPTION
    Six daily tasks. All times are Europe/Berlin (the Energy Arena deadlines):

      06:30  --slot d1_0700                      deadline D-1 07:00
      07:30  --slot d1_0800                      deadline D-1 08:00
      08:30  --slot d1_0900                      deadline D-1 09:00
      09:30  --slot d1_1000                      deadline D-1 10:00
      10:30  --slot d1_1100                      deadline D-1 11:00
      11:15  --slot d3_1200 d2_1200 d1_1200      deadlines 12:00 (D+3, D+2, D+1)

    The VM may run in any time zone (e.g. Pacific Time). The Task Scheduler
    fires in local time, and the difference to Berlin is not constant: the US
    and the EU switch daylight saving time on different dates (Pacific is 9 h
    behind Berlin, but only 8 h for about two weeks in March and one week in
    October/November). Each trigger is therefore set to the EARLIEST local
    equivalent of its Berlin time over the year, and run_slot.py --start-at
    waits until the exact Berlin time (0 or 60 minutes). No re-registration
    is needed when the clocks change.

    The noon task replaces the former `run_pipeline.py --lstm-cl-daily` task
    (same models and challenges 2/8 for D-1 12:00); the script warns if such
    a task still exists.

    Run once in a normal PowerShell (no admin rights needed) from the repository:
        powershell -ExecutionPolicy Bypass -File scripts\vm\register_tasks.ps1
    Show the computed times without registering:
        powershell -ExecutionPolicy Bypass -File scripts\vm\register_tasks.ps1 -WhatIf
    Remove the tasks again:
        powershell -ExecutionPolicy Bypass -File scripts\vm\register_tasks.ps1 -Unregister

.PARAMETER Python
    Full path to the python.exe of the pipeline environment. If omitted, the
    script looks for forecast\, .venv\ or venv\ in the repository and then for
    python/py on PATH. The choice is stored in scripts\vm\python_path.txt,
    which the tasks read.

.PARAMETER LogonType
    Interactive (default): runs while the user is logged on (a disconnected
    RDP session counts as logged on; signing out stops the tasks). Needs no
    admin rights.
    Password: runs whether or not the user is logged on; asks once in the
    console for the Windows password, which the Task Scheduler stores. Needs the right
    "Log on as a batch job" (usually granted to normal users).
    S4U: runs whether or not the user is logged on without storing a
    password; needs an elevated (administrator) shell.

.PARAMETER TaskPath
    Task Scheduler folder. Default "\" (root, like EPF_Daily_LSTM_CL), because
    creating a subfolder can require administrator rights.
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$RepoRoot = "",
    [string]$TaskPath = "\",
    [string]$Python = "",
    [ValidateSet("Interactive", "Password", "S4U")]
    [string]$LogonType = "Interactive",
    [switch]$Unregister
)
$ErrorActionPreference = "Stop"

# Windows PowerShell 5.1 leaves $PSScriptRoot empty in parameter defaults when
# the script is started with `powershell -File`; resolve the repository here.
if (-not $RepoRoot) {
    $scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
    $RepoRoot = (Resolve-Path (Join-Path $scriptDir "..\..")).Path
}

# Berlin start times; Minutes = execution limit incl. a possible 60-minute DST wait.
$jobs = @(
    @{ Name = "EPF_LSTM_D1_0700"; Berlin = "06:30"; Args = "--slot d1_0700"; Minutes = 90 },
    @{ Name = "EPF_LSTM_D1_0800"; Berlin = "07:30"; Args = "--slot d1_0800"; Minutes = 90 },
    @{ Name = "EPF_LSTM_D1_0900"; Berlin = "08:30"; Args = "--slot d1_0900"; Minutes = 90 },
    @{ Name = "EPF_LSTM_D1_1000"; Berlin = "09:30"; Args = "--slot d1_1000"; Minutes = 90 },
    @{ Name = "EPF_LSTM_D1_1100"; Berlin = "10:30"; Args = "--slot d1_1100"; Minutes = 90 },
    @{ Name = "EPF_LSTM_NOON_D3_D2_D1"; Berlin = "11:15"; Args = "--slot d3_1200 d2_1200 d1_1200"; Minutes = 105 }
)

if ($Unregister) {
    foreach ($job in $jobs) {
        Unregister-ScheduledTask -TaskName $job.Name -TaskPath $TaskPath -Confirm:$false -ErrorAction SilentlyContinue
    }
    Write-Host "Removed the EPF LSTM tasks from $TaskPath."
    return
}

$berlinZone = [System.TimeZoneInfo]::FindSystemTimeZoneById("W. Europe Standard Time")
$localZone = [System.TimeZoneInfo]::Local

function Get-EarliestLocalTrigger([string]$berlinTime) {
    # Earliest local time of day that corresponds to $berlinTime on any day of the next year.
    $parts = $berlinTime.Split(":")
    $minOffset = [double]::MaxValue
    $maxOffset = [double]::MinValue
    $day = (Get-Date).Date
    for ($i = 0; $i -lt 366; $i++) {
        $d = $day.AddDays($i)
        $berlin = New-Object DateTime ($d.Year, $d.Month, $d.Day, [int]$parts[0], [int]$parts[1], 0, [DateTimeKind]::Unspecified)
        $utc = [System.TimeZoneInfo]::ConvertTimeToUtc($berlin, $berlinZone)
        $local = [System.TimeZoneInfo]::ConvertTimeFromUtc($utc, $localZone)
        $offset = ($local - $berlin).TotalMinutes
        if ($offset -lt $minOffset) { $minOffset = $offset }
        if ($offset -gt $maxOffset) { $maxOffset = $offset }
    }
    $trigger = (Get-Date).Date.AddHours([int]$parts[0]).AddMinutes([int]$parts[1] + $minOffset)
    return @{ At = $trigger; MaxWait = $maxOffset - $minOffset }
}

$wrapper = Join-Path $RepoRoot "scripts\vm\run_slot_task.cmd"
foreach ($path in @($wrapper, (Join-Path $RepoRoot "run_slot.py"), (Join-Path $RepoRoot ".env"))) {
    if (-not (Test-Path $path)) { throw "Missing $path (is -RepoRoot the repository folder?)" }
}

# Python interpreter of the pipeline environment.
if (-not $Python) {
    $candidates = @("forecast", ".venv", "venv") | ForEach-Object { Join-Path $RepoRoot "$_\Scripts\python.exe" }
    $Python = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $Python) {
    foreach ($name in @("python", "py")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) {
            $Python = (& $command.Source -c "import sys; print(sys.executable)").Trim()
            break
        }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "No Python found. Pass it explicitly: -Python 'C:\path\to\python.exe'"
}
$Python = (Resolve-Path $Python).Path
# Smoke test: the slot runner must import. cfgrib is deliberately not imported
# on its own: on some Windows VMs a bare `import cfgrib` fails to load the
# ecCodes DLL although it works inside the pipeline (where other packages have
# loaded the MSVC runtime first). Native stderr must not abort the script
# (Windows PowerShell 5.1 turns it into an error under "Stop").
$previousPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
Push-Location $RepoRoot
try {
    $check = & $Python -c "import entsoe, pyarrow, xarray, pandas, numpy, pipeline.operational.slot_runner; print('ok')" 2>&1
    $checkCode = $LASTEXITCODE
} finally {
    Pop-Location
    $ErrorActionPreference = $previousPreference
}
if ($checkCode -ne 0) {
    throw "$Python cannot import the pipeline: $($check | Select-Object -Last 3 | Out-String)"
}
Write-Host "Python: $Python"
if (-not $WhatIfPreference) {
    Set-Content -Path (Join-Path $RepoRoot "scripts\vm\python_path.txt") -Value $Python -Encoding ASCII -NoNewline
}

# Warn about an old scheduled D-1 12:00 run that would submit twice.
foreach ($task in Get-ScheduledTask) {
    $commands = ($task.Actions | ForEach-Object { "$($_.Execute) $($_.Arguments)" }) -join " "
    if ($commands -match "lstm-cl-daily") {
        Write-Warning "Task '$($task.TaskPath)$($task.TaskName)' still runs --lstm-cl-daily. The noon task now covers D-1 12:00; disable the old one: Disable-ScheduledTask -TaskPath '$($task.TaskPath)' -TaskName '$($task.TaskName)'"
    }
}

Write-Host "VM time zone: $($localZone.Id)"
$user = "$env:USERDOMAIN\$env:USERNAME"
$taskPassword = $null
$principal = $null
if ($LogonType -eq "Password") {
    if (-not $WhatIfPreference) {
        # Console prompt instead of Get-Credential: the credential dialog does
        # not appear in every remote session.
        $secure = Read-Host -AsSecureString "Windows password of $user (stored by the Task Scheduler)"
        $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try {
            $taskPassword = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
        if (-not $taskPassword) { throw "No password entered; nothing was registered." }
    }
} else {
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType $LogonType -RunLevel Limited
}
$plan = @()
foreach ($job in $jobs) {
    $trigger = Get-EarliestLocalTrigger $job.Berlin
    $arguments = "--start-at $($job.Berlin) $($job.Args)"
    $plan += [pscustomobject]@{
        Task          = $job.Name
        "Berlin"      = $job.Berlin
        "Local start" = $trigger.At.ToString("HH:mm")
        "DST wait"    = "0-$([int]$trigger.MaxWait) min"
        Command       = "run_slot.py $arguments"
    }
    if ($PSCmdlet.ShouldProcess($job.Name, "Register daily at $($trigger.At.ToString('HH:mm')) local")) {
        $action = New-ScheduledTaskAction -Execute $wrapper -Argument $arguments -WorkingDirectory $RepoRoot
        $daily = New-ScheduledTaskTrigger -Daily -At $trigger.At
        $settings = New-ScheduledTaskSettingsSet `
            -StartWhenAvailable `
            -MultipleInstances IgnoreNew `
            -ExecutionTimeLimit (New-TimeSpan -Minutes $job.Minutes) `
            -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
        $common = @{
            TaskName    = $job.Name
            TaskPath    = $TaskPath
            Action      = $action
            Trigger     = $daily
            Settings    = $settings
            Description = "EPF custom-loss LSTM (Berlin $($job.Berlin)): run_slot.py $arguments"
            Force       = $true
        }
        if ($LogonType -eq "Password") {
            Register-ScheduledTask @common -User $user -Password $taskPassword | Out-Null
        } else {
            Register-ScheduledTask @common -Principal $principal | Out-Null
        }
    }
}
$plan | Format-Table -AutoSize

if (-not $WhatIfPreference) {
    Get-ScheduledTask -TaskPath $TaskPath | Where-Object { $_.TaskName -in ($jobs | ForEach-Object { $_.Name }) } |
        Select-Object TaskName, State, @{ Name = "Next run (local)"; Expression = { (Get-ScheduledTaskInfo $_).NextRunTime } } |
        Format-Table -AutoSize
}
Write-Host "Console output: $RepoRoot\output\operational\logs\scheduled_tasks.log"
