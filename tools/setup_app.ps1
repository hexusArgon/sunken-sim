# Ставит приложение Sunken City sims: убирает старых Discord-ботов и их автозагрузку, создаёт ярлыки, открывает приложение.
# Трогает только то, что запускает фарм-ботов этого репозитория (start_farm / run_farm.py). Остальная автозагрузка только
# записывается в список sunken-sim-runs\app\autostart.txt.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$runs = Join-Path (Split-Path -Parent $repo) 'sunken-sim-runs\app'
New-Item -ItemType Directory -Force -Path $runs | Out-Null
$isBot = 'start_farm\.(cmd|vbs)|run_farm\.py'
$list = New-Object System.Collections.Generic.List[string]
$shell = New-Object -ComObject WScript.Shell

Write-Host 'Discord-боты'
$bots = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $isBot -and $_.ProcessId -ne $PID })
foreach ($p in $bots) {
    cmd.exe /c "taskkill /PID $($p.ProcessId) /T /F >nul 2>nul"
}
Write-Host ('  остановлено процессов: ' + $bots.Count)

Write-Host 'Автозагрузка'
$removed = 0
foreach ($place in 'Startup', 'CommonStartup') {
    $dir = [Environment]::GetFolderPath($place)
    if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { continue }
    foreach ($f in Get-ChildItem -LiteralPath $dir -File -Force) {
        if ($f.Name -eq 'desktop.ini') { continue }
        if ($f.Extension -eq '.lnk') { $s = $shell.CreateShortcut($f.FullName); $what = $s.TargetPath + ' ' + $s.Arguments }
        elseif ($f.Extension -in '.cmd', '.bat', '.vbs', '.ps1', '.js') { $what = (Get-Content -LiteralPath $f.FullName -Raw) }
        else { $what = $f.FullName }
        if (($f.Name + ' ' + $what) -match $isBot) {
            Remove-Item -LiteralPath $f.FullName -Force
            Write-Host ('  удалено: ' + $f.Name); $removed++
        } else { $list.Add("Папка автозагрузки | $($f.Name) | " + (("$what" -replace '\s+', ' ').Trim())) }
    }
}
foreach ($key in 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run') {
    if (-not (Test-Path $key)) { continue }
    $k = Get-Item $key
    foreach ($name in $k.GetValueNames()) {
        $what = [string]$k.GetValue($name)
        if ($what -match $isBot) {
            try { Remove-ItemProperty -Path $key -Name $name; Write-Host ('  удалено: ' + $name); $removed++ }
            catch { Write-Host ('  не удалось удалить (нужны права администратора): ' + $name) }
        } else { $list.Add("Реестр | $name | $what") }
    }
}
foreach ($t in Get-ScheduledTask -ErrorAction SilentlyContinue) {
    $what = ($t.Actions | ForEach-Object { "$($_.Execute) $($_.Arguments)" }) -join '; '
    if ($what -match $isBot) {
        try { Unregister-ScheduledTask -TaskName $t.TaskName -TaskPath $t.TaskPath -Confirm:$false; Write-Host ('  удалено: ' + $t.TaskName); $removed++ }
        catch { Write-Host ('  не удалось удалить (нужны права администратора): ' + $t.TaskName) }
    } elseif ($t.TaskPath -notlike '\Microsoft\*' -and $t.State -ne 'Disabled') { $list.Add("Планировщик | $($t.TaskName) | $what") }
}
if (-not $removed) { Write-Host '  записей ботов нет' }
$list | Set-Content -LiteralPath (Join-Path $runs 'autostart.txt') -Encoding UTF8

Write-Host 'Приложение'
$python = Join-Path $repo '.venv-dml\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "нет Python: $python" }
# библиотеки ботов и старого расчёта через DirectML; numpy и .gpu-deps остаются
$old = 'torch-directml torchvision torch sympy mpmath networkx fsspec filelock jinja2 MarkupSafe pillow discord.py aiohttp aiohappyeyeballs aiosignal attrs frozenlist multidict propcache yarl idna'
$pip = Join-Path $repo '.venv-dml\Scripts\python.exe'
if (Test-Path -LiteralPath (Join-Path $repo '.venv-dml\Lib\site-packages\torch')) {
    Write-Host '  убираю старые библиотеки, это может занять пару минут'
    cmd.exe /c "`"$pip`" -m pip uninstall -y $old >nul 2>nul"
}
foreach ($place in 'Desktop', 'Programs') {
    $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($place)) 'Sunken City sims.lnk'))
    $link.TargetPath = $python
    $link.Arguments = '-B -m app'
    $link.WorkingDirectory = $repo
    $link.IconLocation = (Join-Path $repo 'app\static\icon.ico')
    $link.Description = 'Прогоны и сборки Sunken City'
    $link.Save()
}
Write-Host '  ярлык: рабочий стол и меню «Пуск»'
Start-Process -FilePath $python -ArgumentList '-B', '-m', 'app' -WorkingDirectory $repo
Write-Host 'Готово, приложение открывается.'
