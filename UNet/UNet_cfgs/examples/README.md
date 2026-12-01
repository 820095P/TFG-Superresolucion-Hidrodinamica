# Configuración de ejemplo U-Net 20 a 10 m

`Unet_20to10.example.txt` evalúa el checkpoint `exp5` (`DO_TRAINING=False`).
Las rutas de datos y modelos son relativas a la raíz del repositorio. Las
profundidades sintéticas están en `h_coarse20` y `h_fine10`; el caso real,
en sus carpetas `h_coarse20_real_case` y `h_fine10_real_case`. El MDT y
Manning se leen como dos canales, en ese orden, desde las carpetas indicadas
por `TOPO_DATA_PATHS`.

## Preparar MDT y Manning

Desde la raíz del repositorio, crea los TXT sin cabecera que espera el
lector. El ASC del MDT tiene seis líneas de cabecera; el archivo de Manning
ya es una matriz sin cabecera, así que se copia completo. Los valores
`NoData` se conservan en ambos archivos.

```powershell
$demDir = 'UNet\UNet_data_txt\topo_fine10\dem_fine10'
$mannDir = 'UNet\UNet_data_txt\topo_fine10\mann_fine10'
New-Item -ItemType Directory -Force -Path $demDir, $mannDir | Out-Null
Get-Content -Encoding ascii 'TRITON\TRITON_data\DEM_BM_10m.asc' |
    Select-Object -Skip 6 |
    Set-Content -Encoding ascii "$demDir\DEM_BM_10m.txt"
Copy-Item 'TRITON\TRITON_data\MANN_BM_10m.asc' "$mannDir\MANN_BM_10m.txt"
```

El primer canal de `TOPO_DATA_PATHS` es el MDT y el segundo Manning. El
ejemplo reutiliza las carpetas de datos y los artefactos `exp5` existentes;
las figuras se guardan bajo `UNet/UNet_resultados/examples/Unet_20to10_exp5`
y, para el caso real, en la ruta con sufijo `_RealCase`.

Ejecuta desde la raíz del repositorio:

```bash
python UNet/codigo_UNet/main.py --config UNet/UNet_cfgs/examples/Unet_20to10.example.txt
```
