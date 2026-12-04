param($lista, $log)
Set-Location $PSScriptRoot
foreach ($nb in $lista.Split(",")) {
  $f = (Get-ChildItem "$nb-*.ipynb").Name
  $t0 = Get-Date
  python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $f 2> "saidas\_$nb.err" | Out-Null
  "$nb exit=$LASTEXITCODE $([int]((Get-Date)-$t0).TotalMinutes) min $(Get-Date -Format HH:mm)" | Add-Content $log
}
"FIM" | Add-Content $log
