# Build a clean copy of the project in _github_export\ for publishing.
# Copied: source code, docs, text results, reports, and the Kvasir-Capsule subset used by the experiments.
# Not copied: model weights (*.pt, *.pth, *.h5, ...), CADICA, the original dataset archives, pretrained models,
#             the 2026-10-08 meeting notes, and archive folders other than original_project / original_experiments.
# In the copy, personal machine paths (C:\Users\<name>) are replaced by <HOME>. The working tree is not modified.
# Re-run before each commit made from _github_export\.
$ErrorActionPreference = 'Stop'
$src = Split-Path $PSScriptRoot -Parent
$dst = Join-Path $src '_github_export'
New-Item -ItemType Directory -Force $dst | Out-Null

# Remove everything from a previous export except the git repository itself.
$empty = Join-Path $env:TEMP ('empty_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force $empty | Out-Null
robocopy $empty $dst /MIR /XD .git /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "could not clean $dst ($LASTEXITCODE)" }
[IO.Directory]::Delete($empty)

$weights = '*.pt', '*.pth', '*.h5', '*.npz', '*.npy', '*.tar', '*.pack', '*.idx', '*.pyc', '.DS_Store'
function Copy-Tree($rel, [string[]]$xf = @()) {
    $cmd = @((Join-Path $src $rel), (Join-Path $dst $rel), '/MIR', '/NFL', '/NDL', '/NJH', '/NJS', '/NP', '/R:1', '/W:1',
             '/XD', '.git', '__pycache__', '/XF') + $weights + $xf
    robocopy @cmd | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed for $rel ($LASTEXITCODE)" }
}

Copy-Tree 'src'
Copy-Tree 'docs' @('pip-freeze.txt')
Copy-Tree 'tools'
Copy-Tree 'experiments'
Copy-Tree 'reports' @('2026-10-08_meeting-summary.pdf', '2026-10-08_meeting-figure.png')
Copy-Tree 'archive\original_project'
Copy-Tree 'archive\original_experiments'
Copy-Tree 'datasets\kvasir_capsule\prepared'
Copy-Tree 'datasets\kvasir_capsule\normal_subset'
foreach ($f in 'README.md', 'requirements.txt', 'run.ps1') {
    Copy-Item -LiteralPath (Join-Path $src $f) -Destination (Join-Path $dst $f) -Force
}
Copy-Item -LiteralPath (Join-Path $src 'datasets\README.md') -Destination (Join-Path $dst 'datasets\README.md') -Force

# Replace personal machine paths in the text files of the copy.
$utf8 = New-Object Text.UTF8Encoding($false)
$patterns = '(?i)C:\\\\Users\\\\[^\\"/<>|\s]+', '(?i)C:\\Users\\[^\\"/<>|\s]+', '(?i)C:/Users/[^/"\\<>|\s]+'
# Old working folders under the home directory are collapsed to <WORKSPACE>.
$sep = '(?:\\\\|\\|/)'
$workspace = '<HOME>' + $sep + 'Documents' + $sep + '[A-Za-z]+' + $sep + '\d{4}-\d{2}-\d{2}' + $sep + '[^\\/"\s]+(?:' + $sep + 'work)?'
$changed = 0
Get-ChildItem $dst -Recurse -File -Include *.md, *.json, *.txt, *.log, *.tex, *.html, *.csv, *.py, *.ps1 |
    Where-Object { $_.FullName -notmatch '\\\.git\\' -and $_.Name -ne 'export_github.ps1' } | ForEach-Object {
        $text = [IO.File]::ReadAllText($_.FullName)
        $new = $text
        foreach ($p in $patterns) { $new = [regex]::Replace($new, $p, '<HOME>') }
        $new = [regex]::Replace($new, $workspace, '<WORKSPACE>')
        if ($new -ne $text) { [IO.File]::WriteAllText($_.FullName, $new, $utf8); $changed++ }
    }

@'
# Model weights and cached features (reproducible by re-running the scripts)
*.pt
*.pth
*.h5
*.npz
*.npy
*.tar
__pycache__/
*.pyc
.DS_Store
.venv/
# Data and pretrained models not distributed here (see datasets/README.md)
datasets/cadica/
datasets/kvasir_capsule/original_archives/
models/pretrained/
'@ | Set-Content -LiteralPath (Join-Path $dst '.gitignore') -Encoding ascii

$files = Get-ChildItem $dst -Recurse -File | Where-Object { $_.FullName -notmatch '\\\.git\\' }
"Export: {0} files, {1:N0} MB; personal paths replaced in {2} files" -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB), $changed
"Largest file: {0:N1} MB" -f (($files | Sort-Object Length -Descending | Select-Object -First 1).Length / 1MB)
