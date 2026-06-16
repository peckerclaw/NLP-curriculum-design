param()

function Initialize-EvalWorkspace {
    param(
        [string]$ScriptRoot
    )
    $ErrorActionPreference = "Stop"
    Set-Location (Split-Path -Parent $ScriptRoot)
}

function Invoke-NlpPython {
    param(
        [string]$CondaEnv = "",
        [Parameter(ValueFromRemainingArguments = $true)][string[]]$PythonArgs
    )
    if ([string]::IsNullOrWhiteSpace($CondaEnv)) {
        python @PythonArgs
    } else {
        conda run -n $CondaEnv python @PythonArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code ${LASTEXITCODE}: $($PythonArgs -join ' ')"
    }
}

