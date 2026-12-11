param(
    [string]$MeasuredExport = "",
    [string]$OutputRoot = "",
    [string]$MobilityVehicle = "CA_cf0b2128878148fd",
    [string]$MobilitySourceStart = "2020-01-18 00:00:00",
    [string]$MobilityAnchorLabel = "CAL56_17, 2020-01-19 21:00",
    [int]$MobilityHistoryDays = 23,
    [ValidateSet("error", "inferred")][string]$MissingSocDepletionPolicy = "error",
    [double]$BatteryReplacementCostPerKwh = 119.0,
    [ValidateSet("early_life", "linear")][string]$PlantDegradationModel = "early_life",
    [ValidateRange(0.000001, 1.0)][double]$InitialSOH = 1.0,
    [string]$StudyLabel = "earlylife",
    [ValidateSet("auto", "distance")][string]$TripDemandModel = "auto",
    [double]$DischargeLimitKw = 9.6,
    [string]$ComparisonFolder = "study_comparison",
    [ValidateRange(0.0,1.0)][double]$InitialSOC,
    [switch]$ExcludeCvx
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$hemsRoot = Split-Path $repoRoot -Parent
$python = Join-Path $hemsRoot ".venv\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "run_measured_ev.py"
$analysis = Join-Path $PSScriptRoot "analyze_measured_ev_study.py"
if (-not $MeasuredExport) {
    $MeasuredExport = Join-Path $hemsRoot "measured_load_exports\electrical_20261107_20261207_20261207_181452.csv"
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $PSScriptRoot "outputs"
}

$cases = [ordered]@{
    "baseline"           = "study_${StudyLabel}_baseline"
    "charge-heuristic"   = "study_${StudyLabel}_charge_heuristic"
    "v2h-heuristic"      = "study_${StudyLabel}_v2h_heuristic"
    "deterministic-milp" = "study_${StudyLabel}_deterministic_milp"
    "scenario-milp"      = "study_${StudyLabel}_scenario_milp"
    "deterministic-cvx"  = "study_${StudyLabel}_deterministic_cvx"
    "scenario-cvx"       = "study_${StudyLabel}_scenario_cvx"
    "oracle-milp"        = "study_${StudyLabel}_oracle_milp"
    "oracle-cvx"         = "study_${StudyLabel}_oracle_cvx"
}

$runOptions = @()
$analysisOptions = @()
if ($PSBoundParameters.ContainsKey('InitialSOC')) {
    $runOptions = @('--initial-soc', $InitialSOC.ToString([cultureinfo]::InvariantCulture))
}
if ($ExcludeCvx) { $analysisOptions = @('--exclude-cvx') }
foreach ($case in $cases.GetEnumerator()) {
    if ($ExcludeCvx -and $case.Key.EndsWith('-cvx')) { continue }
    $output = Join-Path $OutputRoot $case.Value
    if (Test-Path -LiteralPath $output) {
        throw "Output already exists: $output"
    }
    Write-Host "Running $($case.Key)..."
    & $python $runner --measured-export $MeasuredExport --output-directory $output --run --case $case.Key `
        --mobility-vehicle $MobilityVehicle --mobility-source-start $MobilitySourceStart `
        --mobility-anchor-label $MobilityAnchorLabel --mobility-history-days $MobilityHistoryDays `
        --missing-soc-depletion-policy $MissingSocDepletionPolicy `
        --battery-replacement-cost-per-kwh $BatteryReplacementCostPerKwh `
        --plant-degradation-model $PlantDegradationModel --initial-soh $InitialSOH `
        --trip-demand-model $TripDemandModel --discharge-limit-kw $DischargeLimitKw @runOptions
    if ($LASTEXITCODE -ne 0) {
        throw "$($case.Key) failed with exit code $LASTEXITCODE"
    }
}

& $python $analysis --study-root $OutputRoot --output-directory (Join-Path $OutputRoot $ComparisonFolder) `
    --case-prefix "study_$StudyLabel" @analysisOptions
if ($LASTEXITCODE -ne 0) {
    throw "Study analysis failed with exit code $LASTEXITCODE"
}
Write-Host "All controller runs and comparative analysis completed."
