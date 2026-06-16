param(
    [int]$Limit = 0,
    [string]$Suffix = "full8677",
    [string]$BaseModel = "models/hf/Qwen2.5-3B-Instruct",
    [string]$CondaEnv = "nlp_course"
)

. "$PSScriptRoot\eval_common.ps1"
Initialize-EvalWorkspace -ScriptRoot $PSScriptRoot

Write-Host "[eval] Base reflection -> results/hf_reflection_eval_base_$Suffix"
Invoke-NlpPython -CondaEnv $CondaEnv scripts/evaluate_hf_reflection.py `
  --base-model $BaseModel `
  --prompt p3_few_shot `
  --limit $Limit `
  --out-dir "results/hf_reflection_eval_base_$Suffix"



