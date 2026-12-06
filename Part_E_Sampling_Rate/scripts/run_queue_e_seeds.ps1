# Seeds 1502 and 1503 for the Part E sampling-rate sweep with CNN+GRU. The 1 kHz
# and 500 Hz runs go first because their gap to 2 kHz is the smallest.
# Progress goes to run_queue_status.txt.
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
$common = @("user=single_user", "trainer.max_epochs=40", "trainer.accelerator=gpu", "trainer.devices=1", "model=cnn_gru_ctc")

$settings = @(
    @{ tag = "1khz";        args = @("transforms=log_spectrogram_1khz", "module.in_features=272") },
    @{ tag = "500hz";       args = @("transforms=log_spectrogram_500hz", "module.in_features=144") },
    @{ tag = "250hz";       args = @("transforms=log_spectrogram_250hz", "module.in_features=80") },
    @{ tag = "500hz_alias"; args = @("transforms=log_spectrogram_500hz_alias", "module.in_features=144") }
)
$runs = foreach ($s in $settings) { foreach ($seed in 1502, 1503) {
    @{ name = "cnn_gru_$($s.tag)_seed$($seed)_40ep"; args = $s.args + @("seed=$seed") } } }

foreach ($r in $runs) {
    "$(Get-Date -Format s) START $($r.name)" | Add-Content run_queue_status.txt
    # Go through cmd so the log is plain text (PowerShell 5.1's *> writes UTF-16).
    $cmdline = "$py -m emg2qwerty.train $($common -join ' ') $($r.args -join ' ') > $($r.name).log 2>&1"
    cmd /c $cmdline
    "$(Get-Date -Format s) END   $($r.name) exit=$LASTEXITCODE" | Add-Content run_queue_status.txt
}
"$(Get-Date -Format s) QUEUE E SEEDS DONE" | Add-Content run_queue_status.txt
