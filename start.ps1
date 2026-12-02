param([switch]$EngineOnly, [switch]$NoOpen, [string]$Config = 'config/local.json')
. (Join-Path $PSScriptRoot 'scripts/common.ps1')
Initialize-LocalEnvironment
$cfg = Read-LocalConfig $Config
$kvDType = 'rk4v4'
if ($cfg.PSObject.Properties['KVDType']) { $kvDType = [string]$cfg.KVDType }
if ($kvDType -notin @('nvfp4', 'rk4v4', 'rk8v4')) { throw 'KVDType must be nvfp4, rk4v4, or rk8v4. See docs/INSTALL.md.' }
$overlapPredecessor = $true
if ($cfg.PSObject.Properties['OverlapPredecessor']) {
    if ($cfg.OverlapPredecessor -isnot [bool]) { throw 'OverlapPredecessor must be a JSON boolean.' }
    $overlapPredecessor = $cfg.OverlapPredecessor
}
$penaltyScope = 'answer'
if ($cfg.PSObject.Properties['AnswerPenaltyScope']) { $penaltyScope = [string]$cfg.AnswerPenaltyScope }
if ($penaltyScope -notin @('answer', 'carry-over')) { throw 'AnswerPenaltyScope must be answer or carry-over. See docs/ANSWER_PENALTY_SCOPE.md.' }
$visionCPU = $false
if ($cfg.PSObject.Properties['VisionCPU']) {
    if ($cfg.VisionCPU -isnot [bool]) { throw 'VisionCPU must be a JSON boolean.' }
    $visionCPU = $cfg.VisionCPU
}
$visionGPU = $false
if ($cfg.PSObject.Properties['VisionGPU']) {
    if ($cfg.VisionGPU -isnot [bool]) { throw 'VisionGPU must be a JSON boolean.' }
    $visionGPU = $cfg.VisionGPU
}
if ($visionCPU -and $visionGPU) { throw 'Choose only one of VisionCPU or VisionGPU.' }
$draftTokens = 3
if ($cfg.PSObject.Properties['DraftTokens']) {
    if ($cfg.DraftTokens -isnot [int] -and $cfg.DraftTokens -isnot [long]) { throw 'DraftTokens must be an integer between 1 and 16.' }
    $draftTokens = [int]$cfg.DraftTokens
    if ($draftTokens -lt 1 -or $draftTokens -gt 16) { throw 'DraftTokens must be between 1 and 16.' }
}
$exl3Int8Mode = 'auto'
if ($cfg.PSObject.Properties['Exl3Int8Mode']) { $exl3Int8Mode = [string]$cfg.Exl3Int8Mode }
if ($exl3Int8Mode -notin @('auto', '0', '1', '2')) { throw 'Exl3Int8Mode must be auto, 0, 1, or 2.' }
$embeddingHost = $false
if ($cfg.PSObject.Properties['EmbeddingHost']) {
    if ($cfg.EmbeddingHost -isnot [bool]) { throw 'EmbeddingHost must be a JSON boolean.' }
    $embeddingHost = $cfg.EmbeddingHost
}
$wddmEvictableBudget = $false
if ($cfg.PSObject.Properties['WddmEvictableBudget']) {
    if ($cfg.WddmEvictableBudget -isnot [bool]) { throw 'WddmEvictableBudget must be a JSON boolean.' }
    $wddmEvictableBudget = $cfg.WddmEvictableBudget
}
$prefillChunk = 128
if ($cfg.PSObject.Properties['PrefillChunk']) {
    if ($cfg.PrefillChunk -isnot [int] -and $cfg.PrefillChunk -isnot [long]) { throw 'PrefillChunk must be a multiple of 128.' }
    $prefillChunk = [int]$cfg.PrefillChunk
    if ($prefillChunk -lt 128 -or ($prefillChunk % 128) -ne 0 -or $prefillChunk -gt 4096) { throw 'PrefillChunk must be a multiple of 128 between 128 and 4096.' }
}
$postThinkingSampler = 'temp=0.7,top_p=0.95,presence=1.0'
if ($cfg.PSObject.Properties['PostThinkingSampler']) {
    $postThinkingSampler = [string]$cfg.PostThinkingSampler
    if ([string]::IsNullOrWhiteSpace($postThinkingSampler)) { throw 'PostThinkingSampler must not be empty.' }
}
$engine = Resolve-ProjectPath $cfg.EnginePath
$model = Resolve-ProjectPath $cfg.ModelPath
if (-not (Test-Path -LiteralPath $engine) -or -not (Test-Path -LiteralPath $model)) { throw 'Engine/model missing. Run setup.ps1 first.' }
$launchMutex = Enter-LaunchMutex
$previousPenaltyScope = [Environment]::GetEnvironmentVariable('NINFER_POST_THINKING_PENALTY_SCOPE', 'Process')
$previousExl3Int8Mode = [Environment]::GetEnvironmentVariable('NINFER_EXL3_INT8_MODE', 'Process')
$anchorDefaults = @{ NINFER_C2_ROLLING_ANCHOR = '1'; NINFER_C2_CONSUME_ANCHOR = '1'; NINFER_KV_DEMOTE_BATCH = '32' }
$previousAnchors = @{}
foreach ($name in $anchorDefaults.Keys) { $previousAnchors[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
try {
$oldState = @(Get-DeploymentState | Where-Object { $_ -and (Test-OwnedProcess $_) })
if ($oldState.Count) { throw 'This checkout already has running processes. Use stop.cmd before restarting.' }
Assert-PortFree $cfg.EnginePort
if (-not $EngineOnly) { Assert-PortFree $cfg.GuardPort; Assert-PortFree $cfg.WebPort }
$records = New-Object 'System.Collections.Generic.List[object]'
try {
    $env:CUDA_MODULE_LOADING='LAZY'
    $env:NINFER_POST_THINKING_PENALTY_SCOPE=$penaltyScope
    if ($exl3Int8Mode -ne 'auto') { $env:NINFER_EXL3_INT8_MODE=$exl3Int8Mode }
    $env:NINFER_KVMEM_INDEX_HOST='1'
    $env:NINFER_KV_RING='1'
    $env:NINFER_KV_WINDOW=[string]$cfg.RecentTokens
    $env:NINFER_KV_RETRIEVE=[string]$cfg.RetrieveTokens
    $env:NINFER_KV_SINK=[string]$cfg.SinkTokens
    $env:NINFER_KV_REUSE_HOSTBACKED='1'
    $env:NINFER_HOST_PAGEABLE='1'
    $env:NINFER_KV_LEASE_RING='1'
    $env:NINFER_KVMEM_HARVEST_TEXT='1'
    # v1.1.0: complete-query-gated predecessor fill. Set OverlapPredecessor=false
    # (or NINFER_KVMEM_OVERLAP_PREDECESSOR=0) to restore v1.0.0 selection.
    $env:NINFER_KVMEM_OVERLAP_PREDECESSOR = if ($overlapPredecessor) { '1' } else { '0' }
    # Qualified semantic-history repairs. Explicit 0 remains available for diagnosis.
    if (-not $env:NINFER_KVMEM_INDEX_DECODE) { $env:NINFER_KVMEM_INDEX_DECODE='1' }
    if (-not $env:NINFER_KVMEM_CACHE_QUERY) { $env:NINFER_KVMEM_CACHE_QUERY='1' }
    foreach ($name in $anchorDefaults.Keys) {
        if (-not [Environment]::GetEnvironmentVariable($name, 'Process')) {
            [Environment]::SetEnvironmentVariable($name, $anchorDefaults[$name], 'Process')
        }
    }
    $engineArgs=@($model,'--model-id',$cfg.ModelId,'--chat-template',(Join-Path $PSScriptRoot 'templates/chat_template_qwen3.8-enhanced.jinja'),
        '--max-context',[string]$cfg.MaxContext,'--kv-capacity',[string]$cfg.DeviceKV,'--max-concurrency','1','--max-shared-prefixes','0',
        '--kv-dtype',$kvDType,'--host-kv-mib',[string]$cfg.HostKVMiB,'--cuda-graph-allowance-mib','64','--prefill-chunk',[string]$prefillChunk,
        '--spec','mtp','--draft-tokens',[string]$draftTokens,'--default-max-tokens','0','--kv-lease-growth',
        '--default-reasoning-effort',$cfg.ReasoningEffort,'--presence-penalty','1.0','--post-thinking-sampler',$postThinkingSampler,
        '--recover-invariant-failures','--context-cache-policy','rolling','--release-diverged-checkpoints','--recency-eviction',
        '--host-state-slots','8','--auto-long-anchors','--long-anchor-spacing','49152','--max-long-anchors-per-continuation','2',
        '--device-state-slots','0','--no-webui','--log-stats-interval-ms','5000','--host','127.0.0.1','--port',[string]$cfg.EnginePort)
    if ($visionCPU) { $engineArgs += @('--vision-cpu','--vision-max-merged','256') }
    if ($visionGPU) { $engineArgs += @('--vision','--vision-max-merged','256') }
    if ($embeddingHost) { $engineArgs += @('--embedding-host') }
    if ($wddmEvictableBudget) { $engineArgs += @('--wddm-evictable-budget') }
    $records.Add((Start-OwnedProcess 'engine' $engine $engineArgs $model (Split-Path $engine -Parent)))
    Write-LocalJson (Join-Path $script:RuntimeRoot 'processes.json') @($records.ToArray())
    Write-Host 'Loading model and CUDA graphs ...'
    $ready=$false
    $deadline=[datetime]::UtcNow.AddSeconds(300)
    while ([datetime]::UtcNow -lt $deadline) {
        if (-not (Test-OwnedProcess $records[0])) { throw 'Engine exited. See runtime/logs/engine.stderr.log.' }
        try { $health=Invoke-RestMethod -Uri ('http://127.0.0.1:'+$cfg.EnginePort+'/health') -TimeoutSec 2; $ready=$true; break } catch {}
        Start-Sleep -Seconds 1
    }
    if (-not $ready) { throw 'Engine startup timed out. See runtime/logs/engine.stderr.log.' }
    Write-Host ('API ready: http://127.0.0.1:'+$cfg.EnginePort+'/v1')
    if (-not $EngineOnly) {
        $node=(Get-Command node.exe -ErrorAction Stop).Source
        $dshDir=Join-Path $PSScriptRoot 'integrations/dsh'
        $dshEntry=Join-Path $dshDir 'node_modules/@deepseek-ai/dsh/lib/bin.js'
        if (-not (Test-Path -LiteralPath $dshEntry)) { throw 'Run setup.ps1 without -SkipDsh first.' }
        & $node (Join-Path $PSScriptRoot 'scripts/configure-dsh.mjs')
        if ($LASTEXITCODE -ne 0) { throw 'dsh configuration failed.' }
        $env:GUARD_PORT=[string]$cfg.GuardPort
        $env:GUARD_UPSTREAM='http://127.0.0.1:'+$cfg.EnginePort
        $env:GUARD_LOG=Join-Path $script:LogRoot 'cache_guard.log'
        $env:GUARD_MAX_TOKENS='210000'
        $env:GUARD_STRICT='1'
        $env:DSH_PRUNE_AT_OCCURRENCE='1'
        $guard=Join-Path $PSScriptRoot 'integrations/cache_guard.mjs'
        $records.Add((Start-OwnedProcess 'guard' $node @($guard) $guard $dshDir))
        $records.Add((Start-OwnedProcess 'dsh' $node @($dshEntry,'web','--no-open','--port',[string]$cfg.WebPort) $dshEntry $dshDir))
        Write-LocalJson (Join-Path $script:RuntimeRoot 'processes.json') @($records.ToArray())
        $webUrl=$null
        $deadline=[datetime]::UtcNow.AddSeconds(120)
        while ([datetime]::UtcNow -lt $deadline) {
            if (-not (Test-OwnedProcess $records[2])) { throw 'dsh exited. See runtime/logs/dsh.stderr.log.' }
            $log=[string](Get-Content -LiteralPath (Join-Path $script:LogRoot 'dsh.stdout.log') -Raw -ErrorAction SilentlyContinue)
            if ($log) {
                $m=[regex]::Match($log,('(?m)^dsh web: (http://127\.0\.0\.1:'+$cfg.WebPort+'/\?token=[A-Za-z0-9_-]+)'))
                if ($m.Success) {
                    try { $null=Invoke-WebRequest -Uri $m.Groups[1].Value -UseBasicParsing -TimeoutSec 2; $webUrl=$m.Groups[1].Value; break } catch {}
                }
            }
            Start-Sleep -Seconds 1
        }
        if (-not $webUrl) { throw 'dsh did not announce a working login URL. See runtime/logs.' }
        if (-not $NoOpen) { Start-Process -FilePath $webUrl | Out-Null }
        Write-Host ('Agent ready: http://127.0.0.1:'+$cfg.WebPort+' (private login URL is in runtime/logs/dsh.stdout.log)')
    }
    Write-Host 'Use stop.cmd to close only the processes started by this checkout.'
} catch {
    for ($i=$records.Count-1;$i -ge 0;$i--) { Stop-OwnedProcess $records[$i] }
    Write-LocalJson (Join-Path $script:RuntimeRoot 'processes.json') @()
    throw
}
} finally {
    [Environment]::SetEnvironmentVariable('NINFER_POST_THINKING_PENALTY_SCOPE', $previousPenaltyScope, 'Process')
    [Environment]::SetEnvironmentVariable('NINFER_EXL3_INT8_MODE', $previousExl3Int8Mode, 'Process')
    foreach ($name in $previousAnchors.Keys) { [Environment]::SetEnvironmentVariable($name, $previousAnchors[$name], 'Process') }
    $launchMutex.ReleaseMutex()
    $launchMutex.Dispose()
}
