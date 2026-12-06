# Part E sampling-rate sweep with CNN+GRU, seed 1501. The 2 kHz reference is the
# cnn_gru_40ep run from run_queue.ps1. Waits for run_queue.ps1 to finish so only one job
# uses the GPU, then runs one after another. Progress goes to run_queue_status.txt.
Set-Location $PSScriptRoot
while (-not (Select-String -Path run_queue_status.txt -Pattern "QUEUE DONE" -Quiet -ErrorAction SilentlyContinue)) {
    Start-Sleep -Seconds 60
}

$py = ".venv\Scripts\python.exe"
$common = @("user=single_user", "trainer.max_epochs=40", "trainer.accelerator=gpu", "trainer.devices=1", "model=cnn_gru_ctc")

$runs = @(
    @{ name = "cnn_gru_1khz_40ep";        args = @("transforms=log_spectrogram_1khz", "module.in_features=272") },
    @{ name = "cnn_gru_500hz_40ep";       args = @("transforms=log_spectrogram_500hz", "module.in_features=144") },
    @{ name = "cnn_gru_250hz_40ep";       args = @("transforms=log_spectrogram_250hz", "module.in_features=80") },
    @{ name = "cnn_gru_500hz_alias_40ep"; args = @("transforms=log_spectrogram_500hz_alias", "module.in_features=144") }
)

foreach ($r in $runs) {
    "$(Get-Date -Format s) START $($r.name)" | Add-Content run_queue_status.txt
    # Go through cmd so the log is plain text (PowerShell 5.1's *> writes UTF-16).
    $cmdline = "$py -m emg2qwerty.train $($common -join ' ') $($r.args -join ' ') > $($r.name).log 2>&1"
    cmd /c $cmdline
    "$(Get-Date -Format s) END   $($r.name) exit=$LASTEXITCODE" | Add-Content run_queue_status.txt
}
"$(Get-Date -Format s) QUEUE E DONE" | Add-Content run_queue_status.txt
