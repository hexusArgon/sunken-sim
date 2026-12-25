# Sets up the Sunken City sims app: removes the old Discord bots and their autostart, makes the shortcuts, opens the app.
# Touches only what starts this repository's farm bots (start_farm / run_farm.py). Other autostart entries are only
# listed in sunken-sim-runs\app\autostart.txt.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$runs = Join-Path (Split-Path -Parent $repo) 'sunken-sim-runs\app'
New-Item -ItemType Directory -Force -Path $runs | Out-Null
$isBot = 'start_farm\.(cmd|vbs)|run_farm\.py'
$list = New-Object System.Collections.Generic.List[string]
$shell = New-Object -ComObject WScript.Shell

Write-Host 'Discord bots'
$bots = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match $isBot -and $_.ProcessId -ne $PID })
foreach ($p in $bots) {
    cmd.exe /c "taskkill /PID $($p.ProcessId) /T /F >nul 2>nul"
}
Write-Host ('  processes stopped: ' + $bots.Count)

Write-Host 'Autostart'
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
            Write-Host ('  removed: ' + $f.Name); $removed++
        } else { $list.Add("Startup folder | $($f.Name) | " + (("$what" -replace '\s+', ' ').Trim())) }
    }
}
foreach ($key in 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run') {
    if (-not (Test-Path $key)) { continue }
    $k = Get-Item $key
    foreach ($name in $k.GetValueNames()) {
        $what = [string]$k.GetValue($name)
        if ($what -match $isBot) {
            try { Remove-ItemProperty -Path $key -Name $name; Write-Host ('  removed: ' + $name); $removed++ }
            catch { Write-Host ('  not removed (administrator rights are needed): ' + $name) }
        } else { $list.Add("Registry | $name | $what") }
    }
}
foreach ($t in Get-ScheduledTask -ErrorAction SilentlyContinue) {
    $what = ($t.Actions | ForEach-Object { "$($_.Execute) $($_.Arguments)" }) -join '; '
    if ($what -match $isBot) {
        try { Unregister-ScheduledTask -TaskName $t.TaskName -TaskPath $t.TaskPath -Confirm:$false; Write-Host ('  removed: ' + $t.TaskName); $removed++ }
        catch { Write-Host ('  not removed (administrator rights are needed): ' + $t.TaskName) }
    } elseif ($t.TaskPath -notlike '\Microsoft\*' -and $t.State -ne 'Disabled') { $list.Add("Scheduler | $($t.TaskName) | $what") }
}
if (-not $removed) { Write-Host '  no bot entries' }
$list | Set-Content -LiteralPath (Join-Path $runs 'autostart.txt') -Encoding UTF8

Write-Host 'App'
$python = Join-Path $repo '.venv-dml\Scripts\pythonw.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "no Python: $python" }
# libraries of the bots and of the old DirectML path; numpy and .gpu-deps stay
$old = 'torch-directml torchvision torch sympy mpmath networkx fsspec filelock jinja2 MarkupSafe pillow discord.py aiohttp aiohappyeyeballs aiosignal attrs frozenlist multidict propcache yarl idna'
$pip = Join-Path $repo '.venv-dml\Scripts\python.exe'
if (Test-Path -LiteralPath (Join-Path $repo '.venv-dml\Lib\site-packages\torch')) {
    Write-Host '  removing old libraries, this can take a couple of minutes'
    cmd.exe /c "`"$pip`" -m pip uninstall -y $old >nul 2>nul"
}
if (-not (Test-Path -LiteralPath (Join-Path $repo '.venv-dml\Lib\site-packages\ziglang'))) {
    # the compiler behind "Use the processor too" (farm/hybrid/cpu.py); without it the card counts alone
    Write-Host '  getting the compiler for the processor, about 100 MB'
    cmd.exe /c "`"$pip`" -m pip install --disable-pip-version-check ziglang >nul 2>nul"
    if ($LASTEXITCODE) { Write-Host '  not installed: runs will use the graphics card only' }
}
foreach ($place in 'Desktop', 'Programs') {
    $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($place)) 'Sunken City sims.lnk'))
    $link.TargetPath = $python
    $link.Arguments = '-B -m app'
    $link.WorkingDirectory = $repo
    $link.IconLocation = (Join-Path $repo 'app\static\icon.ico')
    $link.Description = 'Sunken City sim runs and builds'
    $link.Save()
}
Write-Host '  shortcut: desktop and Start menu'
Start-Process -FilePath $python -ArgumentList '-B', '-m', 'app' -WorkingDirectory $repo
Write-Host 'Done, the app is opening.'
