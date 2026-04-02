import subprocess
from typing import Dict, Any, Tuple

# allowlist hard (además de policy.json)
ALLOWED_EXE = {"chrome.exe", "code.exe", "discord.exe", "spotify.exe", "steam.exe"}

def _ps_quote(s: str) -> str:
    # PowerShell single-quote escape: ' -> ''
    return "'" + s.replace("'", "''") + "'"

def build_command(action_type: str, targets: Dict[str, Any]) -> str:
    exe = str((targets or {}).get("exe", "")).strip()
    exe_l = exe.lower()

    # Ruta absoluta opcional (útil para VSCode si no abre por nombre)
    path = (targets or {}).get("path")
    if path is not None:
        path = str(path).strip()

    if exe_l not in ALLOWED_EXE:
        raise ValueError(f"exe not allowed: {exe}")

    if action_type == "open_app":
        # Si hay ruta, usamos esa. Si no, intentamos por nombre.
        if path:
            return f"Start-Process -FilePath {_ps_quote(path)}"
        return f"Start-Process -FilePath {_ps_quote(exe_l)}"

    if action_type == "close_app":
        proc_name = exe_l.replace(".exe", "")
        return (
            f"$p = Get-Process -Name {_ps_quote(proc_name)} -ErrorAction SilentlyContinue; "
            "if ($null -eq $p) { Write-Output 'NOT_RUNNING'; exit 0 } "
            "$p | ForEach-Object { $_.CloseMainWindow() | Out-Null }; "
            "Start-Sleep -Seconds 2; "
            f"$p2 = Get-Process -Name {_ps_quote(proc_name)} -ErrorAction SilentlyContinue; "
            "if ($null -eq $p2) { Write-Output 'CLOSED'; exit 0 } "
            "Write-Output 'STILL_RUNNING'; exit 0"
        )

    raise ValueError(f"action not supported: {action_type}")

def run(ps_command: str) -> Tuple[int, str, str]:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_command],
        capture_output=True,
        text=True
    )
    return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
