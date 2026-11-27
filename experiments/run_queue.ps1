# run_queue.ps1 : file d'attente (depuis la racine du projet). Saute les entrainements dont le resultat existe deja.
New-Item -ItemType Directory -Force outputs\logs | Out-Null
# Python de l'environnement mhia-vlm (chemin complet : ne depend pas de l'activation conda)
$py = "C:\Users\msi\miniconda3\envs\mhia-vlm\python.exe"
if (-not (Test-Path $py)) { Write-Host "Python introuvable : $py"; exit 1 }
& $py -c "import transformers,torch;print('python OK | transformers',transformers.__version__,'| torch',torch.__version__)"
function Run-Train($name, $cmd, $result) {
  if (Test-Path $result) { Write-Host "SAUTE (deja fait) : $name"; return }
  Write-Host ">>> $name  $(Get-Date -Format HH:mm)"
  $cmd = $cmd -replace "^python ", "& '$py' "
  Invoke-Expression "$cmd 2>&1 | Out-File outputs\logs\$name.log -Encoding utf8"
}
$res = "outputs\results"

# 0. patches 14 canaux (deja faits ; ce bloc ne s'execute que s'ils manquent)
if (-not (Test-Path data\l4s_patches\l4s_patches_14ch.npy)) { python rebuild_l4s_14ch.py; if ($LASTEXITCODE -ne 0) { Write-Host "ARRET"; exit 1 } }

# 1. SegFormer 22 canaux (dropout 0.3) et 14 canaux natif (sans dropout), 3 graines
foreach ($s in 0,1,2) { Run-Train "ls_seg22_d30_s$s" "python train_landslide_seeded.py --arch segformer --input 22 --dropout 0.3 --seed $s" "$res\landslide_seeded_segformer22_d30_s$s.json" }
foreach ($s in 0,1,2) { Run-Train "ls_seg14_d0_s$s"  "python train_landslide_seeded.py --arch segformer --input 14 --dropout 0.0 --seed $s" "$res\landslide_seeded_segformer14_d0_s$s.json" }

# 1b. Graines flood (SegFormer 22 canaux avec dropout ; SegFormer SAR dedie), seeds 1 et 2 (la graine 0 existe)
foreach ($s in 1,2) { Run-Train "flood_fixedmask_s$s" "python train_flood_dropout_fixedmask.py $s" "$res\results_flood_dropout_fixedmask_s$s.json" }
foreach ($s in 1,2) { Run-Train "flood_sar_dedicated_s$s" "python train_flood_sar_dedicated.py $s" "$res\results_flood_sar_dedicated_s$s.json" }

# 2. U-Net (memes entrees 22 canaux)
foreach ($s in 0,1,2) { Run-Train "ls_unet22_d30_s$s" "python train_landslide_seeded.py --arch unet --input 22 --dropout 0.3 --seed $s" "$res\landslide_seeded_unet22_d30_s$s.json" }
Run-Train "flood_unet_s0" "python train_flood_unet.py 0" "$res\results_flood_unet_b32_s0.json"

# 3. (optionnel) 22 canaux sans dropout
foreach ($s in 0,1,2) { Run-Train "ls_seg22_d0_s$s" "python train_landslide_seeded.py --arch segformer --input 22 --dropout 0.0 --seed $s" "$res\landslide_seeded_segformer22_d0_s$s.json" }
Write-Host "TERMINE"