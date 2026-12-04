Set-Location 'C:\Users\lael_\OneDrive\Documentos\UFAL\TCC\experimentos\versao-25-11-deepmind-1'
$t0 = Get-Date
& 'C:\Users\lael_\.venvs\tcc-e11\Scripts\python.exe' -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=tcc-e11 E11-Modelos-pequenas-amostras.ipynb 2> saidas\_E11.err | Out-Null
"E11 exit=$LASTEXITCODE $([int]((Get-Date)-$t0).TotalMinutes) min $(Get-Date -Format HH:mm)" | Add-Content saidas\_fila_e11.log
"FIM" | Add-Content saidas\_fila_e11.log
