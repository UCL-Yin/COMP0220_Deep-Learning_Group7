param([switch]$EvaluateTest)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
$entrypoint = Join-Path $projectRoot 'run.py'
$matrix = Get-Content -LiteralPath (Join-Path $projectRoot 'configs\experiments.json') -Raw | ConvertFrom-Json
foreach ($configuration in $matrix.configurations) {
    foreach ($seed in $matrix.seeds) {
        $runArguments = @($entrypoint, 'train', '--root', $projectRoot, '--task', $configuration.task,
            '--architecture', $configuration.architecture, '--text-encoder', $configuration.text_encoder,
            '--loss', $configuration.loss, '--seed', [string]$seed, '--run-type', 'final', '--epochs', '20')
        if ($EvaluateTest) { $runArguments += '--evaluate-test' }
        & $projectPython @runArguments
        if ($LASTEXITCODE -ne 0) { throw "Training failed; inspect the preserved environment log before retrying." }
    }
}
$majorityArguments = @($entrypoint, 'train', '--root', $projectRoot, '--task', 'A', '--architecture', 'majority', '--seed', '0', '--run-type', 'final')
if ($EvaluateTest) { $majorityArguments += '--evaluate-test' }
& $projectPython @majorityArguments
if ($LASTEXITCODE -ne 0) { throw 'Majority baseline failed.' }
