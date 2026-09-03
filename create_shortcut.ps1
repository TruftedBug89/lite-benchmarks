$WshShell = New-Object -ComObject WScript.Shell
$RepoDir = "c:\Users\lavvo\Documents\lite-benchmarks"
$ShortcutPath = Join-Path $RepoDir "Lite-Bench Fast Recorder.lnk"
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = "C:\Users\lavvo\AppData\Local\Programs\Python\Launcher\pyw.exe"
$Shortcut.Arguments = "fast_recorder.py"
$Shortcut.WorkingDirectory = $RepoDir
$Shortcut.Description = "Lite-Benchmarks Fast Recorder & Live Visualizer"
$Shortcut.IconLocation = "shell32.dll, 220"
$Shortcut.Save()
Write-Host "Shortcut created: $ShortcutPath"

# Also create Desktop shortcut if desktop exists
$DesktopDir = [System.Environment]::GetFolderPath([System.Environment+SpecialFolder]::Desktop)
if (Test-Path $DesktopDir) {
    $DesktopShortcutPath = Join-Path $DesktopDir "Lite-Bench Fast Recorder.lnk"
    $DesktopShortcut = $WshShell.CreateShortcut($DesktopShortcutPath)
    $DesktopShortcut.TargetPath = "C:\Users\lavvo\AppData\Local\Programs\Python\Launcher\pyw.exe"
    $DesktopShortcut.Arguments = "fast_recorder.py"
    $DesktopShortcut.WorkingDirectory = $RepoDir
    $DesktopShortcut.Description = "Lite-Benchmarks Fast Recorder & Live Visualizer"
    $DesktopShortcut.IconLocation = "shell32.dll, 220"
    $DesktopShortcut.Save()
    Write-Host "Desktop shortcut created: $DesktopShortcutPath"
}
