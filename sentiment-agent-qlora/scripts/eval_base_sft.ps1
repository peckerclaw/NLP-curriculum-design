param(
    [int]$Limit = 0,
    [string]$Suffix = "full8677",
    [string]$BaseModel = "models/hf/Qwen2.5-3B-Instruct",
    [string]$CondaEnv = "nlp_course"
)

. "$PSScriptRoot\eval_common.ps1"
Initialize-EvalWorkspace -ScriptRoot $PSScriptRoot

Write-Host "[eval] Base SFT-style baseline -> results/base_sft_eval_$Suffix"
Invoke-NlpPython -CondaEnv $CondaEnv scripts/evaluate_finetuned.py `
  --base-model $BaseModel `
  --adapter-path none `
  --limit $Limit `
  --out-dir "results/base_sft_eval_$Suffix"



