param(
    [int]$Limit = 0,
    [string]$Suffix = "full8677",
    [string]$BaseModel = "models/hf/Qwen2.5-3B-Instruct",
    [string]$AdapterPath = "models/qwen25-3b-sentiment-qlora-final",
    [string]$CondaEnv = "nlp_course"
)

$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

& "$PSScriptRoot\eval_base_sft.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -CondaEnv $CondaEnv
& "$PSScriptRoot\eval_base_prompts.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -CondaEnv $CondaEnv
& "$PSScriptRoot\eval_base_reflection.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -CondaEnv $CondaEnv
& "$PSScriptRoot\eval_finetuned_sft.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -AdapterPath $AdapterPath -CondaEnv $CondaEnv
& "$PSScriptRoot\eval_finetuned_prompts.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -AdapterPath $AdapterPath -CondaEnv $CondaEnv
& "$PSScriptRoot\eval_finetuned_reflection.ps1" -Limit $Limit -Suffix $Suffix -BaseModel $BaseModel -AdapterPath $AdapterPath -CondaEnv $CondaEnv

Write-Host "[eval] Done. Suffix: $Suffix"



