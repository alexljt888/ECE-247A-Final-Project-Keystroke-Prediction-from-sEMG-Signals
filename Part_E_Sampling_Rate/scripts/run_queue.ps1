# Runs experiments one after another (one GPU). Each run logs to <name>.log in
# the repo root; Hydra outputs/checkpoints go to logs/<date>/<time>/ as usual.
# Progress is appended to run_queue_status.txt.
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
$common = @("user=single_user", "trainer.max_epochs=40", "trainer.accelerator=gpu", "trainer.devices=1")

$runs = @(
    @{ name = "cnn_gru_40ep";        args = @("model=cnn_gru_ctc") },
    # Param-matched unidirectional GRU (~4.4M params, like BiGRU's 4.40M)
    @{ name = "gru_uni_h448_40ep";   args = @("model=gru_ctc", "module.bidirectional=false", "module.hidden_size=448") },
    @{ name = "tds_seed1502_40ep";   args = @("seed=1502") },
    @{ name = "gru_seed1502_40ep";   args = @("model=gru_ctc", "seed=1502") },
    @{ name = "cnn_gru_seed1502_40ep"; args = @("model=cnn_gru_ctc", "seed=1502") },
    @{ name = "tds_seed1503_40ep";   args = @("seed=1503") },
    @{ name = "gru_seed1503_40ep";   args = @("model=gru_ctc", "seed=1503") },
    @{ name = "cnn_gru_seed1503_40ep"; args = @("model=cnn_gru_ctc", "seed=1503") }
)

foreach ($r in $runs) {
    "$(Get-Date -Format s) START $($r.name)" | Add-Content run_queue_status.txt
    # Go through cmd so the log is plain UTF-8/ANSI text (PowerShell 5.1's *> writes UTF-16).
    $cmdline = "$py -m emg2qwerty.train $($common -join ' ') $($r.args -join ' ') > $($r.name).log 2>&1"
    cmd /c $cmdline
    "$(Get-Date -Format s) END   $($r.name) exit=$LASTEXITCODE" | Add-Content run_queue_status.txt
}
"$(Get-Date -Format s) QUEUE DONE" | Add-Content run_queue_status.txt
