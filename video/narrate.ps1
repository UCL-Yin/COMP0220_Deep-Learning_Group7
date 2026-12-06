[CmdletBinding()]
param(
    [string]$TextFile,
    [string]$WaveFile,
    [string]$WorkDirectory,
    [int]$Rate = 0
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq 'en' })
    if ($voices.Count -eq 0) { throw 'An English Windows desktop speech voice is required.' }
    $preferred = $voices | Where-Object { $_.VoiceInfo.Name -match 'Zira' } | Select-Object -First 1
    if (-not $preferred) { $preferred = $voices[0] }
    $synth.SelectVoice($preferred.VoiceInfo.Name)
    $synth.Rate = $Rate
    if ($WorkDirectory) {
        $keys = Get-Content -LiteralPath (Join-Path $WorkDirectory 'speech_order.json') -Raw | ConvertFrom-Json
        foreach ($key in $keys) {
            if ($key -notmatch '^\d{2}-\d{2}-\d{2}$') { throw 'Invalid speech segment key.' }
            $source = Join-Path $WorkDirectory ($key + '.txt')
            $target = Join-Path $WorkDirectory ($key + '.wav')
            $synth.SetOutputToWaveFile($target)
            $synth.Speak([IO.File]::ReadAllText($source))
            $synth.SetOutputToNull()
        }
    } else {
        $synth.SetOutputToWaveFile($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($WaveFile))
        $synth.Speak([IO.File]::ReadAllText((Resolve-Path -LiteralPath $TextFile)))
    }
} finally {
    $synth.Dispose()
}
