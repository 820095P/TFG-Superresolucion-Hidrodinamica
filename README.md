# Superresolución de simulaciones hidrodinámicas mediante U-Net

Este Trabajo de Fin de Grado de Pedro Benito Serrano, en la Universidad de Zaragoza, estudia cómo reconstruir campos de profundidad del agua a **10 m** a partir de simulaciones a **20 m** o **40 m**. Las referencias hidrodinámicas se generan con **TRITON**; la U-Net combina la profundidad de baja resolución con el modelo digital del terreno (MDT) y el coeficiente de rugosidad de Manning. El estudio abarca escenarios sintéticos y el episodio de 2023 en el Barranco de la Muerte, Zaragoza.

[Consultar la memoria del TFG](Memoria/TFG_Pedro_Benito.pdf)

## Empezar

- **Evaluar U-Net de 20 m a 10 m:** consulta la [guía del ejemplo de U-Net](UNet/UNet_cfgs/examples/README.md). Usa el checkpoint y los parámetros de normalización de `exp5`; la guía también describe cómo preparar el MDT y Manning.
- **Simular el caso real con TRITON:** consulta la [guía del ejemplo de TRITON](TRITON/TRITON_cfgs/examples/README.md). Se necesita un ejecutable de TRITON y hay que sustituir los marcadores de la configuración por rutas absolutas.

Desde la raíz del repositorio y con el entorno de PyTorch preparado, ejecuta la evaluación de U-Net:

```bash
python UNet/codigo_UNet/main.py --config UNet/UNet_cfgs/examples/Unet_20to10.example.txt
```

## Estructura del repositorio

- [`Memoria/`](Memoria/): memoria y figuras del TFG.
- [`TRITON/TRITON_cfgs/`](TRITON/TRITON_cfgs/): configuraciones para 10, 20 y 40 m, con escenarios sintéticos y el caso real.
- [`TRITON/TRITON_data/`](TRITON/TRITON_data/): MDT, Manning, datos de escorrentía y condiciones de contorno.
- [`UNet/codigo_UNet/`](UNet/codigo_UNet/): punto de entrada, preparación de datos, modelo, evaluación y visualización.
- [`UNet/UNet_cfgs/`](UNet/UNet_cfgs/): configuraciones de 20 a 10 m, de 40 a 10 m y evaluaciones con resoluciones intercambiadas.
- [`UNet/UNet_data_txt/`](UNet/UNet_data_txt/): campos de profundidad en TXT y registro de su postprocesado.
- [`UNet/UNet_models/`](UNet/UNet_models/): checkpoints y parámetros de normalización por ejecución.
- [`UNet/UNet_resultados/`](UNet/UNet_resultados/): predicciones, métricas y comparativas exportadas.
- [`dominio_de_recorte/`](dominio_de_recorte/): shapefile del dominio del Barranco de la Muerte.
- [`scripts/`](scripts/): utilidades de postprocesado y visualización, además de lanzadores para Dalton.

## Postprocesado y figuras

- [`postprocesar_unet.py`](scripts/postprocesado_unet/postprocesar_unet.py) procesa copias de los campos de profundidad TXT, pone a cero las celdas exteriores al dominio válido del MDT y registra los cambios.
- [`visualize_asc.py`](scripts/visualize_asc.py) genera fotogramas PNG y GIF a partir de cuadrículas ASCII de TRITON.
- [`aplicar_mascara_tfg.py`](scripts/aplicar_mascara_tfg.py) aplica el recorte espacial a matrices de resultados y exporta TXT y PNG.
- [`aplicar_mascara_tfg_comparativas.py`](scripts/aplicar_mascara_tfg_comparativas.py) reúne en un panel la entrada gruesa, la referencia, la predicción y el error.
- [`comparar_metodos_tfg.py`](scripts/comparar_metodos_tfg.py) regenera las figuras de comparación de U-Net, interpolación bicúbica y subgrid para el instante 89.

Desde la raíz del repositorio, este comando regenera las dos figuras de comparación en `UNet/UNet_resultados/comparativas/`:

```bash
python scripts/comparar_metodos_tfg.py
```

## Lanzadores de Dalton

Los CFG originales conservan las rutas del servidor donde se realizaron los experimentos. Los lanzadores [`run_job_UNet.sh`](scripts/run_job_UNet.sh) y [`run_job_triton.sh`](scripts/run_job_triton.sh) están configurados específicamente para **Dalton**. Para ejecutar los ejemplos en otro entorno, consulta las guías enlazadas al principio.