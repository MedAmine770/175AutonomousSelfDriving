$ErrorActionPreference = "Stop"

$curricula = @(
    "fixed_hard",
    "density_then_aggression",
    "aggression_then_density",
    "density_only"
)

$seeds = @(0, 1, 2)
$steps = 98304
$block = 8192
$blocks = 12

foreach ($curriculum in $curricula) {

    foreach ($seed in $seeds) {

        $run = ".\runs\$curriculum\seed_$seed"

        Write-Host ""
        Write-Host "===================================="
        Write-Host "TRAINING: $curriculum | Seed $seed"
        Write-Host "===================================="

        for ($i = 0; $i -lt $blocks; $i++) {

            $end = ($i + 1) * $block
            $checkpoint = "$run\checkpoint_$end.zip"

            if (Test-Path $checkpoint) {
                Write-Host "Skipping completed block $i"
                continue
            }

            python -m src.train.train `
                --curriculum $curriculum `
                --seed $seed `
                --steps $steps `
                --block $block `
                --index $i

            if ($LASTEXITCODE -ne 0) {
                throw "Training failed: $curriculum seed $seed block $i"
            }
        }
    }
}

Write-Host "ALL EXPERIMENTAL TRAINING COMPLETE"
