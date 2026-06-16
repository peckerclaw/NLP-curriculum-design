param(
    [int]$Limit = 0,
    [string]$Suffix = "full8677",
    [string]$BaseModel = "models/hf/Qwen2.5-3B-Instruct",
    [string]$AdapterPath = "models/qwen25-3b-sentiment-qlora-final",
    [string]$CondaEnv = "nlp_course"
)

. "$PSScriptRoot\eval_common.ps1"
Initialize-EvalWorkspace -ScriptRoot $PSScriptRoot

Write-Host "[eval] Fine-tuned prompt templates -> results/hf_prompt_eval_finetuned_$Suffix"
Invoke-NlpPython -CondaEnv $CondaEnv scripts/evaluate_hf_prompts.py `
  --base-model $BaseModel `
  --adapter-path $AdapterPath `
  --limit $Limit `
  --out-dir "results/hf_prompt_eval_finetuned_$Suffix"



