[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $SdkArchive,
    [Parameter(Mandatory)] [string] $OfficialBaselines,
    [Parameter(Mandatory)] [string] $OutputTar,
    [string] $Tag = 'zhixun-harness:1.0.4-v12'
)

$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$sdk = (Resolve-Path -LiteralPath $SdkArchive).Path
$baselines = (Resolve-Path -LiteralPath $OfficialBaselines).Path
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputTar)
$expected = '7AFD282D6B5FD889D64D0515A67D169806970E36200689B18D2040026167A4AF'
if ((Get-FileHash -LiteralPath $sdk -Algorithm SHA256).Hash -ne $expected) { throw 'Official SDK archive SHA-256 mismatch.' }
if (Test-Path -LiteralPath $output) { throw "Output already exists: $output" }
if (!(Test-Path -LiteralPath (Split-Path -Parent $output) -PathType Container)) { throw 'Output directory does not exist.' }

$nonce = [guid]::NewGuid().ToString('N')
$stage = Join-Path ([System.IO.Path]::GetTempPath()) "contest-build-$nonce"
$sdkContext = Join-Path $stage 'sdk'
$baselineContext = Join-Path $stage 'baselines'
$partial = "$output.$nonce.partial"
$packs = @('cpu-a-guide-20261110-v1', 'cpu-b-rul-20261110-v1', 'cpu-c-guide-20261110-v1')
$modules = @('__init__.py', 'data.py', 'model.py', 'train.py', 'predict.py')
try {
    New-Item -ItemType Directory -Path $sdkContext -Force | Out-Null
    Copy-Item -LiteralPath $sdk -Destination (Join-Path $sdkContext 'contest-harness-sdk-1.0.4.tar.gz')
    foreach ($pack in $packs) {
        $packSource = Join-Path $baselines "$pack/baselines"
        $packTarget = Join-Path $baselineContext "$pack/baselines"
        New-Item -ItemType Directory -Path (Join-Path $packTarget 'configs') -Force | Out-Null
        foreach ($module in $modules) { Copy-Item -LiteralPath (Join-Path $packSource $module) -Destination $packTarget }
        foreach ($task in @('A', 'B', 'C')) {
            Copy-Item -LiteralPath (Join-Path $packSource "configs/$task.json") -Destination (Join-Path $packTarget 'configs')
        }
        Copy-Item -LiteralPath (Join-Path $baselines "$pack/checkpoint.npz") -Destination (Join-Path $baselineContext "$pack/checkpoint.npz")
    }

    docker buildx build --load --platform linux/amd64 --provenance=false --sbom=false `
        --build-context "contest_sdk=$sdkContext" --build-context "official_baselines=$baselineContext" `
        --file (Join-Path $PSScriptRoot 'Dockerfile') --tag $Tag $source
    if ($LASTEXITCODE -ne 0) { throw 'Docker build failed.' }
    $identity = docker image inspect $Tag --format '{{.Os}}/{{.Architecture}}'
    if ($LASTEXITCODE -ne 0 -or $identity -ne 'linux/amd64') { throw "Unexpected image platform: $identity" }
    $description = docker run --rm --network none --read-only $Tag python3 /app/harness.py describe
    if ($LASTEXITCODE -ne 0) { throw 'Contest SDK describe failed.' }
    $manifest = $description | ConvertFrom-Json
    if ($manifest.protocol -ne 'contest.harness.workspace.v2' -or $manifest.model_access -ne 'host_gateway_rpc' `
        -or 'classification' -notin $manifest.tasks -or 'regression' -notin $manifest.tasks) {
        throw 'Contest SDK describe returned an unexpected protocol, model access, or task list.'
    }
    $description
    docker image save --output $partial $Tag
    if ($LASTEXITCODE -ne 0) { throw 'docker image save failed.' }
    Move-Item -LiteralPath $partial -Destination $output
    Get-FileHash -LiteralPath $output -Algorithm SHA256
} finally {
    if (Test-Path -LiteralPath $partial -PathType Leaf) { Remove-Item -LiteralPath $partial }
    $tempRoot = (Resolve-Path -LiteralPath ([System.IO.Path]::GetTempPath())).Path.TrimEnd('\','/')
    if (Test-Path -LiteralPath $stage -PathType Container) {
        $resolvedStage = (Resolve-Path -LiteralPath $stage).Path
        if ((Split-Path -Parent $resolvedStage) -eq $tempRoot -and (Split-Path -Leaf $resolvedStage) -eq "contest-build-$nonce") {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}
