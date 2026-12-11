$ErrorActionPreference = 'Stop'
$study = @{
    OutputRoot = Join-Path $PSScriptRoot 'outputs/deployment_studies_linear_170_soh925/original_cal56_17_soc80'
    MobilityVehicle = 'CA_cf0b2128878148fd'
    MobilitySourceStart = '2020-01-18 00:00:00'
    MobilityAnchorLabel = 'CAL56_17 (CA_cf0b2128878148fd), 2020-01-19 21:00 anchor'
    MobilityHistoryDays = 23
    MissingSocDepletionPolicy = 'error'
    BatteryReplacementCostPerKwh = 170.0
    PlantDegradationModel = 'linear'
    InitialSOH = 0.925
    InitialSOC = 0.80
    StudyLabel = 'linear_soh925_distance'
    TripDemandModel = 'distance'
    DischargeLimitKw = 9.6
    ComparisonFolder = 'study_comparison_distance'
    ExcludeCvx = $true
}
& (Join-Path $PSScriptRoot 'run_measured_ev_study.ps1') @study
