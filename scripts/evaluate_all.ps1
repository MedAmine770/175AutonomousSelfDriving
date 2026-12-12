param(
    [int]$Episodes = 20
)

$curricula = @(
    "fixed_hard",
    "density_then_aggression",
    "aggression_then_density",
    "density_only"
)

$scenarios = @("T4", "T5", "T3", "T6", "T1")

foreach ($scenario in $scenarios) {

    foreach ($seed in @(0, 1, 2)) {

        foreach ($agent in $curricula) {

            python -m src.eval.evaluate `
                --agent $agent `
                --seed $seed `
                --scenario $scenario `
                --episodes $Episodes

            if ($LASTEXITCODE -ne 0) {
                throw "Evaluation failed"
            }
        }
    }

    python -m src.eval.evaluate `
        --agent rule_based `
        --seed 0 `
        --scenario $scenario `
        --episodes $Episodes

    if ($LASTEXITCODE -ne 0) {
        throw "Baseline evaluation failed"
    }
}

Write-Host "STANDARD EVALUATION COMPLETE"
