import numpy as np
import os
import glob
import re
import torch.distributed as dist
import torch
import ast
import psutil
from dataclasses import dataclass
from typing import Optional, Any, Dict



# ================================================================
# ===== CONFIGURACIÓN DEL MODELO =====
# ================================================================
@dataclass(frozen=True)
class ModelConfig:
    """Configuración inmutable del entrenamiento, evaluación y rutas de datos."""
    DO_TRAINING: bool = False

    TOPO_DATA_PATHS: Any = None
    Z_FINE_PATH: Optional[str] = None
    H_COARSE_DATA_PATH: Optional[str] = None
    H_FINE_DATA_PATH: Optional[str] = None
    WSE_COARSE_DATA_PATH: Optional[str] = None
    WSE_FINE_DATA_PATH: Optional[str] = None
    H_COARSE_REAL_CASE_DATA_PATH: Optional[str] = None
    H_FINE_REAL_CASE_DATA_PATH: Optional[str] = None

    FIRST_LAYER: str = "SG"
    HOTSTART: bool = False

    MODEL_SAVE_PATH: str = "models/Model.pth"
    NORM_PARAMS_SAVE_PATH: str = "models/norm_params.pt"
    VISUALIZATION_SAVE_PATH: str = "results/Model/Model"
    HISTORY_SAVE_PATH: str = "results/Model/Model"

    THRESHOLD: float = 0.001
    TOTAL_PIXELS_TO_CROP_ON_EACH_DIM: Optional[int] = None
    CELLSIZE_FINE: Optional[float] = None
    CELLSIZE_RATIO: Optional[int] = None
    CELLSIZE_RATIO_TRAIN: Optional[int] = None
    CELLSIZE_RATIO_REAL_CASE: Optional[int] = None
    GROUPING_PARAMETER_FOR_SUBGRID_ROWS: int = 1
    GROUPING_PARAMETER_FOR_SUBGRID_COLS: int = 1

    SEED: int = 795236
    CLIP_VALUE_MIN: Optional[float] = None
    CLIP_VALUE_MAX: Optional[float] = None

    LAST_ACTIVATION_FUNCTION: str = "nn.ReLU"
    ALPHA_FOR_LEAKY_RELU: float = 0.01

    BATCH_SIZE: int = 64
    EPOCHS: int = 1000
    INITIAL_LEARNING_RATE: float = 0.0001
    EARLY_STOPPING_PATIENCE: int = 25

    MASK_FINE_MAP_TO_THRESHOLD: bool = False
    REPRODUCIBILITY: bool = False
    LOG1P_EXP1M_TRANSFORM: bool = False

    SAVE_PREDICTIONS: bool = False
    PREDICTIONS_OF_REAL_CASE: bool = False
    VISUALIZE_PREDICTIONS: bool = False
    EVALUATION_DOMAIN_DEM_PATH: Optional[str] = None
    EVALUATION_DOMAIN_NODATA: Optional[float] = None

    WHICH_LOSS: str = "MAEMassConservationAndWetDryLoss"
    ALPHA_CSI: float = 0.0
    BETA_MASS: float = 0.1
    LAMBDA_DRY: float = 5.0
    ALPHA_CSI_MSE: float = 0.0
    OMEGA_MSE: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        """Crea una configuración a partir de las claves conocidas.

        Args:
            d: Diccionario con valores leídos del archivo de configuración.

        Returns:
            Instancia de ``ModelConfig`` con valores por defecto para claves
            ausentes; las claves desconocidas se ignoran.
        """
        fields = cls.__dataclass_fields__.keys()
        filtered = {k: d.get(k, getattr(cls, k)) for k in fields}
        return cls(**filtered)



def natural_key(s):
    """Convierte una ruta en claves para ordenarla de forma natural.

    Args:
        s (str): Cadena o ruta cuyo nombre base contiene números.

    Returns:
        list: Componentes numéricos y textuales comparables.
    """
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

def load_info_model(config_path):
    """Lee un archivo de configuración ``CLAVE=VALOR``.

    Los valores se interpretan con ``ast.literal_eval`` cuando es posible;
    las líneas vacías y los comentarios que empiezan por ``#`` se ignoran.

    Args:
        config_path (str): Ruta del archivo de configuración.

    Returns:
        dict: Claves y valores de configuración.

    Raises:
        (OSError, ValueError): Si el archivo no puede abrirse o una línea no
            contiene el separador ``=`` esperado.
    """
    config = {}
    with open(config_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith('#'):
                continue  # Pasamos de líneas vacías o comentarios
            key, value = line.split('=', 1)
            key = key.strip()
            value = value.strip()
            try:
                config[key] = ast.literal_eval(value)
            except Exception:
                config[key] = value  # Si no se puede evaluar (ej. string sin comillas), se guarda tal cual
    return config

def load_evaluation_domain_mask(dem_path=None, fine_dem_path=None, nodata_override=None):
    """Construye una máscara booleana 2D para el dominio de evaluación.

    ``dem_path`` tiene prioridad y apunta a un MDT ASCII Grid con cabecera
    de seis líneas. Si no se proporciona, ``fine_dem_path`` apunta a un TXT
    del MDT fino o a una carpeta de archivos TXT. ``True`` indica una
    elevación finita y distinta del valor NoData.

    Args:
        dem_path (str | None): Ruta opcional del MDT ASCII Grid original.
        fine_dem_path (str | None): Ruta de un TXT del MDT fino o carpeta
            con archivos TXT, usada solo si ``dem_path`` no se proporciona.
        nodata_override (float | None): Valor NoData que prevalece sobre el
            valor de la cabecera o sobre ``-9999``.

    Returns:
        numpy.ndarray: Máscara booleana con forma ``(H, W)``.

    Raises:
        ValueError: Si faltan rutas, la cabecera o las dimensiones son
            incompatibles, no se encuentra NoData en los TXT, las máscaras
            difieren o la máscara está vacía.
    """
    used_path = dem_path

    if dem_path is not None:
        if not os.path.isfile(dem_path):
                raise ValueError(f"Evaluation-domain DEM not found: {dem_path}")

        with open(dem_path, "r") as f:
                lines = f.readlines()
        if len(lines) < 6:
                raise ValueError(f"Evaluation-domain DEM has no valid six-line header: {dem_path}")

        header = {}
        for line in lines[:6]:
                parts = line.strip().split()
                if len(parts) >= 2:
                    header[parts[0].lower()] = parts[1]

        try:
                ncols = int(header["ncols"])
                nrows = int(header["nrows"])
        except KeyError as exc:
                raise ValueError(f"Evaluation-domain DEM header is missing ncols/nrows: {dem_path}") from exc

        nodata_key = next((k for k in header if k == "nodata_value"), None)
        nodata = float(nodata_override) if nodata_override is not None else (
                float(header[nodata_key]) if nodata_key is not None else None
        )
        if nodata is None:
                raise ValueError(
                    f"NODATA desconocido para la máscara geográfica; falta NODATA_value "
                    f"en la cabecera y EVALUATION_DOMAIN_NODATA no está configurado: {dem_path}"
                )

        dem = np.loadtxt(lines[6:], dtype=np.float64)
        if dem.shape != (nrows, ncols):
                raise ValueError(
                    f"Tamaño incompatible en la máscara geográfica: matriz {dem.shape}, "
                    f"cabecera {nrows} filas x {ncols} columnas ({dem_path})"
                )
        mask = np.isfinite(dem) & (dem != nodata)
    else:
        if not fine_dem_path:
                raise ValueError(
                    "No se puede activar la máscara geográfica: configura "
                    "EVALUATION_DOMAIN_DEM_PATH o proporciona fine_dem_path."
                )
        used_path = fine_dem_path
        files = []
        if os.path.isdir(fine_dem_path):
                files = glob.glob(os.path.join(fine_dem_path, "*.txt"))
                files.sort(key=natural_key)
        elif os.path.isfile(fine_dem_path):
                files = [fine_dem_path]

        if not files:
                raise ValueError(
                    f"fine_dem_path no contiene archivos TXT utilizables para inferir la máscara: {fine_dem_path}"
                )

        nodata = float(nodata_override) if nodata_override is not None else -9999.0
        found_nodata = False
        masks = []
        dimensions = None
        for file in files:
                dem = np.loadtxt(file, dtype=np.float64)
                if dem.shape == dimensions and dimensions is not None:
                    pass
                elif dimensions is None:
                    dimensions = dem.shape
                elif dem.shape != dimensions:
                    raise ValueError(
                        f"Tamaño incompatible dentro de fine_dem_path: {file} tiene "
                        f"{dem.shape}, pero se esperaba {dimensions}"
                    )
                if np.any(dem == nodata):
                    found_nodata = True
                masks.append(np.isfinite(dem) & (dem != nodata))

        if not found_nodata:
                raise ValueError(
                    f"No se encontró el valor NoData {nodata} en los TXT de "
                    f"{fine_dem_path}; no se puede confirmar automáticamente "
                    "el contorno. Configura EVALUATION_DOMAIN_DEM_PATH con la ruta al MDT original."
                )

        reference = masks[0]
        for i, candidate in enumerate(masks[1:], start=1):
                if not np.array_equal(candidate, reference):
                    raise ValueError(
                        f"Las máscaras de fine_dem_path no coinciden: el primer MDT difiere "
                        f"del archivo {files[i]}"
                    )
        mask = reference
        nrows, ncols = dimensions

    if mask.ndim != 2:
        raise ValueError(f"La máscara geográfica debe ser 2D; se recibió {mask.shape}")
    valid_count = int(mask.sum())
    if valid_count == 0:
        raise ValueError(f"La máscara geográfica está vacía (0 celdas válidas): {used_path}")
    nrows, ncols = mask.shape
    print(
        f"Dominio de evaluación: máscara geográfica | ruta usada: {used_path} | "
        f"dimensiones: {nrows} filas x {ncols} columnas | "
        f"celdas válidas por campo: {valid_count}"
    )
    return mask

# ================================================================
# ===== CARGA Y PARTICIÓN DE DATOS SINTÉTICOS =====
# ================================================================
def load_coarse_simulation_data(filepath):
    """
    Carga y apila los archivos de simulación de profundidad gruesa.
    
    Args:
        filepath (str): Carpeta con archivos ``.txt`` de profundidad gruesa.
        
    Returns:
        torch.Tensor: Tensor ``(N, H_coarse, W_coarse, 1)`` en ``float32``.

    Raises:
        ValueError: Si la carpeta no contiene archivos o sus matrices no tienen
            dimensiones compatibles.
    """
    files = glob.glob(os.path.join(filepath, "*.txt"))
    files.sort(key=natural_key) # orden natural

    data_list = []
    
    for file in files:
        data = np.loadtxt(file, dtype=np.float32) # Ensure float32 for PyTorch compatibility
        data = np.expand_dims(data, axis=-1) # Add channel dimension (H, W) -> (H, W, 1)
        data_list.append(data)
    
    data_array = np.stack(data_list, axis=0) # (N_coarse, H, W, 1)
    
    print(f"Coarse simulation data shape: {data_array.shape}")
    return torch.from_numpy(data_array).float() # Convert to PyTorch Tensor

def load_fine_simulation_data(filepath):
    """
    Carga y apila los archivos de simulación de profundidad fina.
    
    Args:
        filepath (str): Carpeta con archivos ``.txt`` de profundidad fina.
        
    Returns:
        torch.Tensor: Tensor ``(N, H_fine, W_fine, 1)`` en ``float32``.
    """
    files = glob.glob(os.path.join(filepath, "*.txt"))
    files.sort(key=natural_key) # orden natural
    
    data_list = []
    
    for file in files:
        data = np.loadtxt(file, dtype=np.float32)
        data = np.expand_dims(data, axis=-1) # Add channel dimension (H_fine, W_fine) -> (H_fine, W_fine, 1)
        data_list.append(data)
    
    data_array = np.stack(data_list, axis=0) # (N_fine, H_fine, W_fine, 1)
    
    print(f"Fine simulation data shape: {data_array.shape}")
    return torch.from_numpy(data_array).float() # Convert to PyTorch Tensor

    
def load_fine_topographic_features(filepaths_list):
    """
    Carga y combina los canales topográficos de la malla fina.
    
    Args:
        filepaths_list (list): Carpetas, una por cada canal topográfico.
        
    Returns:
        torch.Tensor: Tensor ``(N, H_topo, W_topo, C_topo)`` en ``float32``.
    """
    all_channels_data = []
    
    for channel_idx, filepath in enumerate(filepaths_list):
        files = glob.glob(os.path.join(filepath, "*.txt"))
        files.sort(key=natural_key) # orden natural

        channel_data = []
        
        for file in files:
            data = np.loadtxt(file, dtype=np.float32)
            channel_data.append(data)
        
        channel_array = np.stack(channel_data, axis=0) # (N_topo, H_topo, W_topo)
        all_channels_data.append(channel_array)
    
    # Stack all channels: (N_topo_channels, N_topo, H_topo, W_topo)
    all_data = np.stack(all_channels_data, axis=0)
    
    # Reorganize to (N_topo, H_topo, W_topo, N_topo_channels)
    all_data = np.transpose(all_data, (1, 2, 3, 0))
    
    print(f"Fine topographic features shape: {all_data.shape}")
    return torch.from_numpy(all_data).float() # Convert to PyTorch Tensor


def get_files_sorted(folder):
    """Devuelve los TXT de una carpeta ordenados por nombre natural.

    Args:
        folder (str): Carpeta que contiene los archivos de datos.

    Returns:
        list[str]: Rutas de los archivos ``.txt`` ordenadas.
    """
    files = glob.glob(os.path.join(folder, "*.txt"))
    files.sort(key=natural_key)
    return files

def _index_synthetic_paths(folder, label):
    """Indexa rutas sintéticas por escenario, salida y instante temporal.

    Args:
        folder (str): Carpeta cuyos nombres siguen
            ``Sint<escenario>_H_<salida>_<instante>.txt``.
        label (str): Etiqueta usada en los mensajes de error.

    Returns:
        dict[tuple[int, int, int], str]: Mapa de clave sintética a ruta.

    Raises:
        ValueError: Si hay nombres no válidos, escenarios desconocidos o
            claves duplicadas.
    """
    paths_by_key = {}
    filename_pattern = re.compile(r"^Sint(\d+)_H_(\d+)_(\d+)\.txt$")

    for path in get_files_sorted(folder):
        basename = os.path.basename(path)
        match = filename_pattern.fullmatch(basename)
        if match is None:
            raise ValueError(f"Unexpected synthetic filename in {label}: {path}")

        scenario, output, timestep = map(int, match.groups())
        if scenario not in {1, 2, 3, 4, 5}:
            raise ValueError(
                f"Unexpected scenario Sint{scenario} in {label}: {path}"
            )

        key = (scenario, output, timestep)
        if key in paths_by_key:
            raise ValueError(
                f"Duplicate synthetic key Sint{scenario}_H_{output}_{timestep} "
                f"in {label}: {paths_by_key[key]} and {path}"
            )
        paths_by_key[key] = path

    return paths_by_key


# ================================================================
# ===== PARTICIÓN DISTRIBUIDA Y CARGA LOCAL =====
# ================================================================
#! Pass only data paths, not loaded data, to avoid overloading GPUs.
def load_and_split_all_data_paths(coarse_folder, fine_folder, topo_folders):
    """Valida y divide rutas LR/HR por escenarios sin cargar datos en GPU.

    Args:
        coarse_folder (str): Carpeta de simulaciones de baja resolución.
        fine_folder (str): Carpeta de simulaciones de alta resolución.
        topo_folders (list[str]): Carpetas de canales topográficos.

    Returns:
        tuple[dict, dict]: Índices ``train``/``val``/``test`` y diccionario de
        rutas emparejadas para ``load_split``.

    Raises:
        ValueError: Si faltan pares LR/HR, escenarios o nombres válidos.
    """
    # Indexar los archivos LR y HR por una clave común: (escenario, salida, paso temporal)
    coarse_by_key = _index_synthetic_paths(coarse_folder, "LR")
    fine_by_key = _index_synthetic_paths(fine_folder, "HR")

    # Comprobar en ambos sentidos que cada archivo LR tiene su pareja HR
    missing_fine_keys = sorted(coarse_by_key.keys() - fine_by_key.keys())
    if missing_fine_keys:
        scenario, output, timestep = missing_fine_keys[0]
        raise ValueError(
            f"No HR file for key Sint{scenario}_H_{output}_{timestep}; "
            f"LR file: {coarse_by_key[missing_fine_keys[0]]}"
        )


    missing_coarse_keys = sorted(fine_by_key.keys() - coarse_by_key.keys())
    if missing_coarse_keys:
        scenario, output, timestep = missing_coarse_keys[0]
        raise ValueError(
            f"No LR file for key Sint{scenario}_H_{output}_{timestep}; "
            f"HR file: {fine_by_key[missing_coarse_keys[0]]}"
        )

    # Verificar que están presentes los cinco escenarios del experimento
    expected_scenarios = {1, 2, 3, 4, 5}
    for label, folder, paths_by_key in (
        ("LR", coarse_folder, coarse_by_key),
        ("HR", fine_folder, fine_by_key),
    ):
        present_scenarios = {key[0] for key in paths_by_key}
        missing_scenarios = sorted(expected_scenarios - present_scenarios)
        if missing_scenarios:
            raise ValueError(
                f"Missing scenarios in {label} directory {folder}: "
                f"{', '.join(f'Sint{scenario}' for scenario in missing_scenarios)}"
            )

    # Usar el mismo orden en LR y HR para que cada índice identifique el mismo par
    ordered_keys = sorted(coarse_by_key)
    paired_paths = [
        (coarse_by_key[key], fine_by_key[key])
        for key in ordered_keys
    ]
    coarse_paths = [coarse_path for coarse_path, _ in paired_paths]
    fine_paths = [fine_path for _, fine_path in paired_paths]

    # Asignar simulaciones completas para que sus instantes queden en un solo conjunto
    scenario_splits = {
        "train": {1, 2, 5},  # Sint1, Sint2 y Sint5 para entrenamiento
        "val": {4}, # Sint4 para validación
        "test": {3}, # Sint3 para prueba
    }

    # Convertir la asignación por escenario en índices de las listas de rutas
    splits = {
        split_name: np.asarray(
            [index for index, key in enumerate(ordered_keys) if key[0] in scenarios],
            dtype=np.int64,
        )
        for split_name, scenarios in scenario_splits.items()
    }

    # Registrar cuántos pares entran en cada conjunto y qué archivos se emparejaron
    print("Validated LR/HR pairs by split and scenario:")
    for split_name, scenarios in scenario_splits.items():
        split_keys = {ordered_keys[index] for index in splits[split_name]}
        for scenario in sorted(scenarios):
            scenario_keys = [
                key for key in ordered_keys if key[0] == scenario and key in split_keys
            ]
            print(f"  {split_name} / Sint{scenario}: {len(scenario_keys)} pairs")
            for key in scenario_keys:
                print(
                    f"    {os.path.basename(coarse_by_key[key])} -> "
                    f"{os.path.basename(fine_by_key[key])}"
                )

    paths = {
        'coarse_paths': coarse_paths,
        'fine_paths': fine_paths,
        'topo_folders': topo_folders,
    }

    return splits, paths

def load_split(split_indices, paths, world_size, rank):
    """Carga la parte de una partición asignada al rank distribuido.

    Args:
        split_indices (array-like): Índices globales de la partición.
        paths (dict): Rutas producidas por ``load_and_split_all_data_paths``.
        world_size (int): Número total de procesos.
        rank (int): Rank actual.

    Returns:
        tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]: Entradas
        ``(coarse, topo)`` y objetivo fino, todos con primer eje local.
    """
    local_idx = np.array_split(split_indices, world_size)[rank]
    coarse, topo, y = load_local_data(paths, local_idx)
    return (coarse, topo), y

def load_local_data(paths, indices, dtype=torch.float32, device="cpu"):
    """
    Carga datos dinámicos y topográficos de dominio completo para un subconjunto.
    
    Args:
        paths (dict): Rutas ``coarse_paths``, ``fine_paths`` y
            ``topo_folders``.
        indices (array-like): Índices de muestras que debe cargar este rank.
        dtype (torch.dtype): Tipo de dato de los tensores resultantes.
        device (str | torch.device): Dispositivo de destino.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            coarse: Campos de baja resolución, con forma
                (N_local, H_coarse, W_coarse, 1).
            topo: Capas topográficas, con forma
                (N_local, H_topo, W_topo, C_topo).
            fine: Campos de referencia de alta resolución, con forma
                (N_local, H_fine, W_fine, 1).

        N_local es el número de muestras cargadas. Cuando se proporciona
        topo_folders, C_topo es el número de archivos topográficos cargados.
        Los mapas se apilan por orden de carpeta y, dentro de cada carpeta,
        por orden natural del nombre de archivo. El mismo conjunto de mapas
        se repite para cada muestra. En el TFG se cargan dos capas: MDT y Manning.

        Si topo_folders falta o vale None, topo contiene dos canales de ceros
        con las dimensiones espaciales de fine.
    Raises:
        ValueError: Si alguna carpeta topográfica no contiene archivos.
    """

    def natural_key(s):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(s))]

    # CARGA DE DATOS DINÁMICOS
    # Usar el mismo índice en ambas listas para mantener cada par LR/HR.
    local_coarse_paths = [paths['coarse_paths'][i] for i in indices]
    local_fine_paths   = [paths['fine_paths'][i]   for i in indices]

    coarse_np = [np.loadtxt(p) for p in local_coarse_paths]
    fine_np   = [np.loadtxt(p) for p in local_fine_paths]

    # Apilar los campos por muestra y añadir un canal de profundidad.
    coarse_np = np.stack(coarse_np, axis=0)[..., np.newaxis] 
    fine_np   = np.stack(fine_np,   axis=0)[..., np.newaxis] 

    coarse = torch.tensor(coarse_np, dtype=dtype, device=device)
    fine   = torch.tensor(fine_np,   dtype=dtype, device=device)

    N_local, H, W, _ = fine.shape
    
    # Respaldo si topo_folders falta o es None: dos canales de ceros.
    topo_tensor = torch.zeros((N_local, H, W, 2), dtype=dtype, device=device)

    if 'topo_folders' in paths and paths['topo_folders'] is not None:
        # Cargar todas las rutas de topo
        paths_by_feature = []
        for folder in paths['topo_folders']:
            files = glob.glob(os.path.join(folder, "*.txt"))
            if not files: raise ValueError(f"No se encontraron archivos en {folder}")
            paths_by_feature.append(sorted(files, key=natural_key))
            
        # Cargar los mapas completos en orden de canal y repetirlos para cada muestra.
        topo_list = []
        for feat_paths in paths_by_feature:
            for tp in feat_paths:
                topo_list.append(np.loadtxt(tp))

        topo_np = np.stack(topo_list, axis=-1)
        topo_tensor = torch.tensor(
            np.stack([topo_np] * N_local, axis=0),
            dtype=dtype,
            device=device,
        )

    return coarse, topo_tensor, fine




def print_memory_usage(tag, global_rank, device):
    """Imprime el uso de RAM y, si existe, memoria de la GPU.

    Args:
        tag (str): Etiqueta del punto de medición.
        global_rank (int): Rank que realiza la medición.
        device (torch.device): Dispositivo cuya memoria CUDA se consulta.

    Returns:
        None. Solo muestra información por salida estándar.
    """
    process = psutil.Process(os.getpid())
    mem = process.memory_info().rss / (1024 ** 3)  # GB
    print(f"[Rank {global_rank}] {tag}: CPU RAM = {mem:.2f} GB", flush=True)
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        print(f"[Rank {global_rank}] {tag}: GPU mem allocated = {allocated:.2f} GB, reserved = {reserved:.2f} GB", flush=True)

def diagnose_all_data(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Diagnostica problemas comunes en tensores PyTorch durante DDP.

    Cada rank calcula sus estadísticas; el rank 0 imprime la vista global.
    ``X_*`` son tuplas ``(X_coarse, X_topo)`` y ``y_*`` tienen forma
    ``(N, H, W, 1)``.

    Returns:
        None. Imprime rangos, medias, varianzas y presencia de NaN/Inf.
    """

    def compute_stats(Xc, Xt, y):
        stats = {}

        # NaN / Inf
        stats['nan'] = torch.isnan(Xc).any() or torch.isnan(Xt).any() or torch.isnan(y).any()
        stats['inf'] = torch.isinf(Xc).any() or torch.isinf(Xt).any() or torch.isinf(y).any()

        # Ranges
        stats['Xc_range'] = (Xc.min().item(), Xc.max().item())
        stats['Xt_range'] = [(Xt[:, :, :, c].min().item(), Xt[:, :, :, c].max().item()) for c in range(Xt.shape[3])]
        stats['y_range']  = (y.min().item(), y.max().item())

        # Variances
        stats['Xc_var'] = torch.var(Xc).item()
        stats['Xt_var'] = [torch.var(Xt[:, :, :, c]).item() for c in range(Xt.shape[3])]
        stats['y_var'] = torch.var(y).item()

        # Means
        stats['Xc_mean'] = torch.mean(Xc).item()
        stats['Xt_mean'] = [torch.mean(Xt[:, :, :, c]).item() for c in range(Xt.shape[3])]
        stats['y_mean'] = torch.mean(y).item()

        # Sizes
        stats['N'] = Xc.shape[0]

        return stats

    # Compute stats locally per rank
    local_stats = {
        'train': compute_stats(X_train[0], X_train[1], y_train),
        'val':   compute_stats(X_val[0], X_val[1], y_val),
        'test':  compute_stats(X_test[0], X_test[1], y_test)
    }

    # Gather all stats to rank 0
    if dist.is_initialized():
        all_stats = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_stats, local_stats)
    else:
        all_stats = [local_stats]

    # Only rank 0 prints
    if not dist.is_initialized() or dist.get_rank() == 0:
        print("\n🔬 DATA DIAGNOSIS (GLOBAL VIEW)")
        print("=" * 60)
        for r, stats in enumerate(all_stats):
            print(f"\n--- Rank {r} ---")
            if stats is None:
                # In some environments all_gather_object may leave entries as None if not received;
                # skip these to avoid "None is not subscriptable" errors.
                print(f"No stats available for rank {r} (None). Skipping.")
                continue
            for split in ['train', 'val', 'test']:
                s = stats.get(split)
                if s is None:
                    print(f"No '{split}' stats for rank {r}.")
                    continue
                print(f"\n📊 {split.upper()} STATISTICS:")
                print(f"Samples: {s['N']}")
                print(f"NaN present: {s['nan']}, Inf present: {s['inf']}")
                print(f"X_coarse range: {s['Xc_range']}, mean: {s['Xc_mean']:.6f}, var: {s['Xc_var']:.6f}")
                for c, (rmin, rmax) in enumerate(s['Xt_range']):
                    print(f"X_topo channel {c} range: [{rmin:.6f}, {rmax:.6f}], mean: {s['Xt_mean'][c]:.6f}, var: {s['Xt_var'][c]:.6f}")
                print(f"y range: {s['y_range']}, mean: {s['y_mean']:.6f}, var: {s['y_var']:.6f}")
        print("=" * 60)

def coerce_normalization_parameters(parameters):
    """Normaliza el formato de parámetros de normalización guardados.

    Args:
        parameters (Sequence | None): Secuencia con seis parámetros actuales
            o con ocho parámetros de un archivo legado.

    Returns:
        tuple | None: Los seis parámetros esperados, o ``None`` si la entrada
        es ``None``.

    Raises:
        ValueError: Si la secuencia no tiene seis ni ocho elementos.
    """
    if parameters is None:
        return None
    if len(parameters) in (6, 8):
        return tuple(parameters[:6])
    raise ValueError(
        f"Expected 6 normalization parameters (or 8 from a legacy file), got {len(parameters)}"
    )


# ================================================================
# ===== NORMALIZACIÓN Y ESTADÍSTICAS DISTRIBUIDAS =====
# ================================================================
def normalize_all_datasets_minmax(X_train_coarse, X_train_topo, y_train_fine,
                                   X_val_coarse, X_val_topo, y_val_fine,
                                   X_test_coarse, X_test_topo, y_test_fine,
                                   device,
                                   log1p_exp1m_transform=False,
                                   normalization_parameters=None):
    """
    Aplica normalización min-max a entrenamiento, validación y prueba.

    Calcula los límites a partir del conjunto de entrenamiento o reutiliza
    los parámetros guardados si se proporcionan. En ejecución distribuida,
    combina los extremos de los datos de entrenamiento de todos los procesos.

    La topografía se normaliza por canal. Las celdas marcadas con -9999
    se excluyen del cálculo de los límites y se rellenan con cero al final.

    Args:
        X_train_coarse, X_val_coarse, X_test_coarse (torch.Tensor): Entradas
            gruesas con forma ``(N, Hc, Wc, C)``.
        X_train_topo, X_val_topo, X_test_topo (torch.Tensor): Canales
            topográficos con forma ``(N, Hf, Wf, C)``.
        y_train_fine, y_val_fine, y_test_fine (torch.Tensor): Objetivos finos.
        device (torch.device): Dispositivo usado para reducciones distribuidas.
        log1p_exp1m_transform (bool): Aplica ``log1p`` a profundidades si es
            ``True``.
        normalization_parameters (Sequence | None): Parámetros previamente
            guardados; si se proporcionan, no se recalculan.

    Returns:
        tuple: Nueve tensores normalizados y una tupla
        ``(Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max)``.
    """
    normalization_parameters = coerce_normalization_parameters(normalization_parameters)

    # Aplicar log1p a las profundidades gruesas y finas antes del min-max
    if log1p_exp1m_transform: 
        X_train_coarse = torch.log1p(X_train_coarse)
        X_val_coarse   = torch.log1p(X_val_coarse)
        X_test_coarse  = torch.log1p(X_test_coarse)
        y_train_fine = torch.log1p(y_train_fine)
        y_val_fine   = torch.log1p(y_val_fine)  
        y_test_fine  = torch.log1p(y_test_fine)

    # Calcular los límites con entrenamiento o recuperar los ya guardados
    if normalization_parameters is None:
        Xc_min, Xc_max = compute_global_minmax_distributed(X_train_coarse, device=device)
        Xt_min, Xt_max = compute_global_minmax_distributed(
            X_train_topo,
            dim=(0, 1, 2),
            device=device,
            nodata_value=-9999
        )
        y_min,  y_max  = compute_global_minmax_distributed(y_train_fine, device=device)
    else:
        Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max = normalization_parameters

    # Place each pair on the device of the tensor it will normalize.
    Xc_min, Xc_max = Xc_min.to(X_train_coarse.device), Xc_max.to(X_train_coarse.device)
    Xt_min, Xt_max = Xt_min.to(X_train_topo.device), Xt_max.to(X_train_topo.device)
    y_min, y_max = y_min.to(y_train_fine.device), y_max.to(y_train_fine.device)

    # Coarse
    X_train_coarse = (X_train_coarse - Xc_min) / (Xc_max - Xc_min + 1e-8)
    X_val_coarse   = (X_val_coarse - Xc_min.to(X_val_coarse.device)) / (Xc_max.to(X_val_coarse.device) - Xc_min.to(X_val_coarse.device) + 1e-8)
    X_test_coarse  = (X_test_coarse - Xc_min.to(X_test_coarse.device)) / (Xc_max.to(X_test_coarse.device) - Xc_min.to(X_test_coarse.device) + 1e-8)

    # Marcar las celdas sin datos antes de normalizar para rellenarlas con cero después.
    
    X_train_topo_mask = X_train_topo == -9999
    X_train_topo = (X_train_topo - Xt_min) / (Xt_max - Xt_min + 1e-8)
    X_train_topo = torch.where(X_train_topo_mask, torch.zeros_like(X_train_topo), X_train_topo)

    X_val_topo_mask = X_val_topo == -9999
    X_val_topo = (X_val_topo - Xt_min.to(X_val_topo.device)) / (Xt_max.to(X_val_topo.device) - Xt_min.to(X_val_topo.device) + 1e-8)
    X_val_topo = torch.where(X_val_topo_mask, torch.zeros_like(X_val_topo), X_val_topo)

    X_test_topo_mask = X_test_topo == -9999
    X_test_topo = (X_test_topo - Xt_min.to(X_test_topo.device)) / (Xt_max.to(X_test_topo.device) - Xt_min.to(X_test_topo.device) + 1e-8)
    X_test_topo = torch.where(X_test_topo_mask, torch.zeros_like(X_test_topo), X_test_topo)

    # Fine (output)
    y_train_fine = (y_train_fine - y_min) / (y_max - y_min + 1e-8)
    y_val_fine   = (y_val_fine - y_min.to(y_val_fine.device)) / (y_max.to(y_val_fine.device) - y_min.to(y_val_fine.device) + 1e-8)
    y_test_fine  = (y_test_fine - y_min.to(y_test_fine.device)) / (y_max.to(y_test_fine.device) - y_min.to(y_test_fine.device) + 1e-8)

    if dist.get_rank() == 0:  # Solo rank 0 imprime
        print("Normalization parameters:")
        print(f"Xc_min: {Xc_min.item():.6f}, Xc_max: {Xc_max.item():.6f}")
        print("Xt_min por canal:", Xt_min.flatten().tolist())
        print("Xt_max por canal:", Xt_max.flatten().tolist())
        print(f"y_min:  {y_min.item():.6f}, y_max:  {y_max.item():.6f}")

    return (
        X_train_coarse, X_train_topo, y_train_fine,
        X_val_coarse, X_val_topo, y_val_fine,
        X_test_coarse, X_test_topo, y_test_fine,
        # Return min/max values for inverse transformation later if needed for denormalization
        (Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max)
    )

def compute_global_minmax_distributed(tensor, dim=None, device=None, nodata_value=None):
    """
    Calcula mínimos y máximos globales de un tensor entre todos los ranks.
    
    Args:
        tensor (torch.Tensor): Tensor local del rank actual.
        dim (tuple | None): Dimensiones de reducción local; ``None`` reduce todo
            el tensor.
        device (torch.device | None): Dispositivo para ``all_reduce``.
        nodata_value (float | None): Valor que se excluye de min/max.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Mínimo y máximo globales en CPU.

    Raises:
        ValueError: Si no hay valores válidos en algún canal.
    """
    # Min y max locales
    if nodata_value is None:
        local_min = tensor.amin(dim=dim, keepdim=True) if dim is not None else torch.min(tensor)
        local_max = tensor.amax(dim=dim, keepdim=True) if dim is not None else torch.max(tensor)
    else:
        # Sustituir NoData por +inf para el mínimo y -inf para el máximo
        valid_mask = tensor != nodata_value
        tensor_for_min = torch.where(
            valid_mask,
            tensor,
            torch.full_like(tensor, float("inf"))
        )
        tensor_for_max = torch.where(
            valid_mask,
            tensor,
            torch.full_like(tensor, float("-inf"))
        )
        local_min = tensor_for_min.amin(dim=dim, keepdim=True) if dim is not None else torch.min(tensor_for_min)
        local_max = tensor_for_max.amax(dim=dim, keepdim=True) if dim is not None else torch.max(tensor_for_max)

    # Mover a la GPU del rank actual
    local_min = local_min.to(device)
    local_max = local_max.to(device)

    if dist.is_available() and dist.is_initialized():
        global_min = local_min.clone()
        global_max = local_max.clone()
        dist.all_reduce(global_min, op=dist.ReduceOp.MIN)
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
        
        # Validar tras combinar los extremos: otro proceso puede tener datos válidos
        if nodata_value is not None and (torch.isinf(global_min).any() or torch.isinf(global_max).any()):
            raise ValueError("No hay valores válidos para al menos un canal tras la reducción distribuida.")
        # Devolver al host (CPU) para guardarlos o imprimir
        return global_min.cpu(), global_max.cpu()
    else:
        
        if nodata_value is not None and (torch.isinf(local_min).any() or torch.isinf(local_max).any()):
            raise ValueError("No hay valores válidos para al menos un canal.")
        return local_min.cpu(), local_max.cpu()

# ================================================================
# ===== PREPARACIÓN DEL CASO REAL =====
# ================================================================
def prepare_real_case_inputs(
    H_COARSE_REAL_CASE_DATA_PATH,
    TOPO_DATA_PATHS,
    norm_params,
    device,
    H_FINE_REAL_CASE_DATA_PATH=None,
    LOG1P_EXP1M_TRANSFORM=False
):
    """
    Carga, normaliza y prepara los datos de un caso real para evaluación.

    ``X_real_case`` es ``(Xc_real_case, Xt_real_case)`` con tensores en
    formato ``(N, H, W, C)``. El objetivo fino es opcional, por lo que puede
    devolverse ``None``.

    Args:
        H_COARSE_REAL_CASE_DATA_PATH (str): Carpeta de profundidad gruesa.
        TOPO_DATA_PATHS (list[str]): Carpetas de canales topográficos finos.
        norm_params (Sequence): Parámetros de normalización guardados.
        device (torch.device): Dispositivo de salida.
        H_FINE_REAL_CASE_DATA_PATH (str | None): Carpeta opcional del objetivo
            fino.
        LOG1P_EXP1M_TRANSFORM (bool): Aplica ``log1p`` a profundidades.

    Returns:
        tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        Entradas normalizadas y objetivo fino normalizado, si se proporcionó.
    """
    norm_params = coerce_normalization_parameters(norm_params)
    
    # Cargar y normalizar la profundidad gruesa del caso real
    Xc_min, Xc_max = norm_params[0], norm_params[1]
    
    Xc_real_case = load_coarse_simulation_data(H_COARSE_REAL_CASE_DATA_PATH)
    Xc_min, Xc_max = Xc_min.to(Xc_real_case.device), Xc_max.to(Xc_real_case.device)
    if LOG1P_EXP1M_TRANSFORM:
        Xc_real_case = torch.log1p(Xc_real_case)
    Xc_real_case = (Xc_real_case - Xc_min) / (Xc_max - Xc_min + 1e-8)
    Xc_real_case = Xc_real_case.to(device)

    # Cargar y normalizar la referencia fina si está disponible
    y_real_case = None
    if H_FINE_REAL_CASE_DATA_PATH is not None:
        y_min, y_max = norm_params[4], norm_params[5]
        y_real_case = load_fine_simulation_data(H_FINE_REAL_CASE_DATA_PATH)
        y_min, y_max = y_min.to(y_real_case.device), y_max.to(y_real_case.device)
        if LOG1P_EXP1M_TRANSFORM:
            y_real_case = torch.log1p(y_real_case)
        y_real_case = (y_real_case - y_min) / (y_max - y_min + 1e-8)
        y_real_case = y_real_case.to(device)

    # Normalizar MDT y Manning por canal y poner a cero las celdas sin dato
    Xt_min, Xt_max = norm_params[2], norm_params[3]
    Xt_real_case = load_fine_topographic_features(TOPO_DATA_PATHS)
    Xt_min, Xt_max = Xt_min.to(Xt_real_case.device), Xt_max.to(Xt_real_case.device)
    Xt_real_case_mask = Xt_real_case == -9999
    Xt_real_case = (Xt_real_case - Xt_min) / (Xt_max - Xt_min + 1e-8)
    Xt_real_case = torch.where(
        Xt_real_case_mask,
        torch.zeros_like(Xt_real_case),
        Xt_real_case
    )
    Xt_real_case = Xt_real_case.to(device)

    print(
        "Real case normalized ranges: "
        f"DEM=[{Xt_real_case[..., 0].min().item():.6f}, {Xt_real_case[..., 0].max().item():.6f}], "
        f"MANN=[{Xt_real_case[..., 1].min().item():.6f}, {Xt_real_case[..., 1].max().item():.6f}]"
    )

    # --- Expand topo to match coarse length ---
    num_groups = Xc_real_case.shape[0] // Xt_real_case.shape[0]
    Xt_real_case = Xt_real_case.repeat(num_groups, 1, 1, 1)

    # --- Package inputs X---
    X_real_case = (Xc_real_case, Xt_real_case)

    return X_real_case, y_real_case
