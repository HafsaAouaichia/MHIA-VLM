# run_queue_official.ps1 : split officiel L4S (3794/245/800), 22 canaux (dropout 0.3) et 14 canaux, 3 graines. Depuis la racine.
New-Item -ItemType Directory -Force outputs\logs | Out-Null
$py = "C:\Users\msi\miniconda3\envs\mhia-vlm\python.exe"
if (-not (Test-Path $py)) { Write-Host "Python introuvable : $py"; exit 1 }
function Run-Train($name, $cmd, $result) {
  if (Test-Path $result) { Write-Host "SAUTE (deja fait) : $name"; return }
  Write-Host ">>> $name  $(Get-Date -Format HH:mm)"
  $cmd = $cmd -replace "^python ", "& '$py' "
  Invoke-Expression "$cmd 2>&1 | Out-File outputs\logs\$name.log -Encoding utf8"
}
$res = "outputs\results"
foreach ($s in 0,1,2) { Run-Train "off_seg22_s$s" "python train_landslide_seeded.py --split official --arch segformer --input 22 --dropout 0.3 --seed $s" "$res\landslide_seeded_segformer22_d30_off_s$s.json" }
foreach ($s in 0,1,2) { Run-Train "off_seg14_s$s" "python train_landslide_seeded.py --split official --arch segformer --input 14 --dropout 0.0 --seed $s" "$res\landslide_seeded_segformer14_d0_off_s$s.json" }
Write-Host "TERMINE"
