# Configuración de ejemplo para TRITON

`sim_res10_Real2023.example.cfg` conserva los parámetros del caso real a
10 m. Sus cinco entradas corresponden a archivos existentes en
`TRITON/TRITON_data/`: el MDT `DEM_BM_10m.asc`, Manning `MANN_BM_10m.asc`,
escorrentía `BM_real.roff`, mapa de lluvia `RAIN_BM_10m.rmap` y condiciones
de contorno `BM_10m.extbc`.

El ejecutable de TRITON y su código no están incluidos en este repositorio,
por lo que no se pudo confirmar cómo resuelve rutas relativas ni la carpeta
raíz de salida. Por eso las cinco rutas de entrada usan el marcador
`/ABSOLUTE/PATH/TO/REPO`: sustitúyelo por la ruta absoluta de tu clon antes
de ejecutar. El `output_folder` sigue comentado, como en el CFG original;
`outfile_pattern` conserva el patrón de nombres.

Ejecuta desde la raíz del repositorio, reemplazando también la ruta al
ejecutable:

```bash
cd /ABSOLUTE/PATH/TO/REPO
/ABSOLUTE/PATH/TO/TRITON/build/triton.exe \
  "$PWD/TRITON/TRITON_cfgs/examples/sim_res10_Real2023.example.cfg"
```

El lanzador `scripts/run_job_triton.sh` tampoco cambia el directorio de
trabajo y usa una ruta fija para el ejecutable y los logs; la ubicación
exacta de las salidas debe confirmarse con la versión instalada de TRITON.
