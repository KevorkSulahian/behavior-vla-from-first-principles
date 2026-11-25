# =============================================================================
# Windows-native BEHAVIOR simulator env (split execution, Module 26).
# WHY: Isaac Sim's RTX renderer needs NVIDIA Vulkan; WSL2 ships no NVIDIA Vulkan ICD (C-SIM-004).
# DERIVED FROM: BEHAVIOR-1K/setup.ps1 @ 684a83050ddd398de231e6aa7fc605bc34458d4b
#   (-NewEnv -OmniGibson -BDDL -Joylo -Eval), with dependency resolution pinned to 2025-12-01
#   to avoid the drift documented in C-SIM-003.
# SCOPE: user-level only. No admin, no PATH/registry change, no global git config.
#   Miniforge -> %USERPROFILE%\miniforge3 ; repo -> C:\b1k\BEHAVIOR-1K ; env 'behavior'.
# =============================================================================
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # Invoke-WebRequest is extremely slow with the progress bar
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$Root = "C:\b1k"
$Repo = "$Root\BEHAVIOR-1K"
$Conda = "$env:USERPROFILE\miniforge3"
$Py = "$Conda\envs\behavior\python.exe"
$Cutoff = "2025-12-01T00:00:00Z"
New-Item -ItemType Directory -Force "$Root\installers" | Out-Null

if (-not (Test-Path "$Conda\Scripts\conda.exe")) {
    Write-Host "== Installing Miniforge (JustMe, no PATH, no registration)"
    $exe = "$Root\installers\Miniforge3-Windows-x86_64.exe"
    Invoke-WebRequest -Uri "https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/Miniforge3-24.11.3-0-Windows-x86_64.exe" -OutFile $exe -UseBasicParsing
    Start-Process -Wait -FilePath $exe -ArgumentList "/S", "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/D=$Conda"
}
if (-not (Test-Path $Py)) {
    Write-Host "== conda create -n behavior python=3.10"
    & "$Conda\Scripts\conda.exe" create -n behavior python=3.10 -c conda-forge -y
}
Write-Host "== numpy/setuptools/torch (exact pins from setup.ps1)"
& $Py -m pip install "numpy<2" "setuptools<=79" uv
& $Py -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

Write-Host "== bddl, OmniGibson[eval], joylo (time-pinned)"
Set-Location $Repo
& $Py -m uv pip install --python $Py --exclude-newer $Cutoff -e "$Repo\bddl" -e "$Repo\OmniGibson[eval]" -e "$Repo\joylo" "numpy<2" av

$have = & $Py -c "import importlib.util;print(importlib.util.find_spec('isaacsim') is not None)"
if ($have -ne "True") {
    Write-Host "== Isaac Sim 4.5.0 wheels (win_amd64)"
    $packages = @("omniverse_kit-106.5.0.162521", "isaacsim_kernel-4.5.0.0", "isaacsim_app-4.5.0.0",
        "isaacsim_core-4.5.0.0", "isaacsim_gui-4.5.0.0", "isaacsim_utils-4.5.0.0", "isaacsim_storage-4.5.0.0",
        "isaacsim_asset-4.5.0.0", "isaacsim_sensor-4.5.0.0", "isaacsim_robot_motion-4.5.0.0", "isaacsim_robot-4.5.0.0",
        "isaacsim_benchmark-4.5.0.0", "isaacsim_code_editor-4.5.0.0", "isaacsim_ros1-4.5.0.0", "isaacsim_cortex-4.5.0.0",
        "isaacsim_example-4.5.0.0", "isaacsim_replicator-4.5.0.0", "isaacsim_rl-4.5.0.0", "isaacsim_robot_setup-4.5.0.0",
        "isaacsim_ros2-4.5.0.0", "isaacsim_template-4.5.0.0", "isaacsim_test-4.5.0.0", "isaacsim-4.5.0.0",
        "isaacsim_extscache_physics-4.5.0.0", "isaacsim_extscache_kit-4.5.0.0", "isaacsim_extscache_kit_sdk-4.5.0.0")
    $wheelDir = "$Root\installers\isaac_wheels"
    New-Item -ItemType Directory -Force $wheelDir | Out-Null
    $files = @()
    foreach ($pkg in $packages) {
        $parts = $pkg -split "-"
        $name = ($parts[0..($parts.Length - 2)] -join "-").Replace("_", "-")
        $fn = "$pkg-cp310-none-win_amd64.whl"
        $fp = Join-Path $wheelDir $fn
        if (-not (Test-Path $fp)) { Write-Host "  downloading $fn"; & curl.exe -sSfL -o $fp "https://pypi.nvidia.com/$name/$fn"; if ($LASTEXITCODE -ne 0) { throw "download failed: $fn" } }
        $files += $fp
    }
    & $Py -m pip install $files
}
Write-Host "== torch-cluster"
& $Py -m pip install torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
Write-Host "== MSVCP140 preload (C-SIM-005)"
# omni\msvcp140.dll (14.29) is loaded first by Kit; newer native modules then crash in std::mutex.
# Preload the env's own (newer) runtime at interpreter start. Env-local; delete the .pth to revert.
Copy-Item "$PSScriptRoot\zz_b1k_msvcp_preload.pth" "$Conda\envs\behavior\Lib\site-packages\" -Force
Write-Host "== verify"
Set-Location $Root  # NOT $Repo: the repo-level bddl\ folder would shadow the package (namespace pkg, __file__=None)
& $Py -c "import numpy, scipy.special, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, torch.cuda.is_available()); import omnigibson; print('omnigibson OK')"
Write-Host "SETUP_WINDOWS_SIM DONE"
