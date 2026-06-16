param(
    [int]$Limit = 3000,
    [string]$Suffix = "test3000_v3",
    [string]$BaseModel = "models/hf/Qwen2.5-3B-Instruct",
    [string]$CondaEnv = "nlp_course"
)

. "$PSScriptRoot\eval_common.ps1"
Initialize-EvalWorkspace -ScriptRoot $PSScriptRoot

$OutDir = "results/hf_prompt_eval_base_$Suffix"

Write-Host "[eval] Base prompt remaining templates p3/p4 -> $OutDir"
Invoke-NlpPython -CondaEnv $CondaEnv scripts/evaluate_hf_prompts.py `
  --base-model $BaseModel `
  --prompt p3_few_shot `
  --prompt p4_hidden_cot_json `
  --limit $Limit `
  --out-dir $OutDir

Write-Host "[eval] Rebuild prompt summary from all available per-prompt metrics -> $OutDir/summary.json"
Invoke-NlpPython -CondaEnv $CondaEnv scripts/rebuild_prompt_summary.py `
  --out-dir $OutDir `
  --base-model $BaseModel `
  --adapter-path none `
  --require-all

