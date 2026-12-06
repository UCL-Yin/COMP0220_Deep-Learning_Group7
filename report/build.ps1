[CmdletBinding()]
param(
    [string]$OutputDirectory = $PSScriptRoot,
    [string]$TectonicPath
)

$ErrorActionPreference = 'Stop'
if (-not $TectonicPath) {
    $command = Get-Command tectonic -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { $TectonicPath = $command.Source }
}
if (-not $TectonicPath -and (Get-Command Get-AppxPackage -ErrorAction SilentlyContinue)) {
    $packages = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | Sort-Object Version -Descending
    foreach ($package in $packages) {
        $candidate = Join-Path $package.InstallLocation 'dependencies/native/tectonic/tectonic.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $TectonicPath = $candidate; break }
    }
}
if (-not $TectonicPath) {
    throw 'Supply -TectonicPath with the location of the installed Tectonic executable.'
}
$TectonicPath = (Resolve-Path -LiteralPath $TectonicPath).Path
$archive = Join-Path $PSScriptRoot 'vendor/tex-support-v33.zip'
$expectedHash = '9441fd40a951f3d8d931b8a01b5513c4a4d56328f445336f3f435545c05f0824'
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expectedHash) {
    throw "The TeX support archive has an unexpected SHA-256 digest: $archive"
}
$output = [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)).FullName
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar)
$tmp = [IO.Path]::Combine($tempRoot, 'crisismmd-tex-' + [guid]::NewGuid().ToString('N'))
$oldCache = $env:TECTONIC_CACHE_DIR
try {
    [void] [IO.Directory]::CreateDirectory($tmp)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $tmp)
    $env:TECTONIC_CACHE_DIR = Join-Path $tmp 'cache'
    $class = Join-Path $tmp 'class'
    $source = Join-Path $PSScriptRoot 'report.tex'
    & $TectonicPath --only-cached --outdir $output -Z "search-path=$class" $source
    if ($LASTEXITCODE -ne 0) { throw "Tectonic exited with status $LASTEXITCODE." }
    Write-Output (Join-Path $output 'report.pdf')
} finally {
    $env:TECTONIC_CACHE_DIR = $oldCache
    $resolved = [IO.Path]::GetFullPath($tmp)
    if ([IO.Path]::GetDirectoryName($resolved) -eq $tempRoot -and
        [IO.Path]::GetFileName($resolved) -match '^crisismmd-tex-[a-f0-9]{32}$' -and
        (Test-Path -LiteralPath $resolved -PathType Container)) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
