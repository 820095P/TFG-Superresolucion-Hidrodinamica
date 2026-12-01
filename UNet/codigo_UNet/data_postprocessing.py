import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, TensorDataset

from data_preparation import coerce_normalization_parameters
from unet_model import ResizeWithBicubic, ResizeWithClassicalSubGrid


# ============================================================================
# Visualización de predicciones
# ============================================================================

def visualize_predictions(model, X_test, y_test,
                                  save_path, total_pixels_to_crop_on_each_dim, cell_size_ratio,
                                  log1p_exp1m_transform=False,
                                  normalization_parameters=None,
                                  n_samples=5, cmap='terrain', seed=42,
                                  device='cpu', clip_value_min=None, clip_value_max=None,
                                  error_threshold=0.01,
                                  grouping_parameter_for_subgrid_rows=1,
                                  grouping_parameter_for_subgrid_cols=1,
                                  specific_indices=None,
                                  evaluation_mask=None,
                                  evaluation_mask_path=None
                                  ):
    """Guarda comparaciones de U-Net, bicúbica, subgrid y referencia.

    Las muestras usan ejes NHWC; las figuras aplican el recorte central y,
    si se indica, enmascaran las celdas fuera del dominio válido.

    Args:
        save_path: Prefijo de los archivos PNG y TXT generados.
        evaluation_mask: Máscara booleana 2D del dominio válido.

    Returns:
        Predicciones seleccionadas como array ``(N, H, W, C)``.
    """
    cmap_reds = plt.cm.viridis.copy()
    cmap_reds.set_bad(color='white')  # para fijar el color con el que marcar los píxeles < error_threshold

    np.random.seed(seed)
    model.eval()
    model.to(device)

    X_coarse, X_topo = X_test
    N_total_entries = X_coarse.shape[0]

    # 1. Selección directa de muestras del conjunto de dominio completo.
    max_index = N_total_entries

    if specific_indices is not None:
        indices = np.array(specific_indices)
        if np.any(indices >= max_index) or np.any(indices < 0):
            raise ValueError(f"Índices fuera de rango [0, {max_index-1}]")
        n_samples = len(indices)
        print(f"Visualizando {n_samples} muestras específicas: {indices}")
    else:
        n_samples = min(n_samples, max_index)
        indices = np.random.choice(max_index, n_samples, replace=False)
        print(f"Visualizando {n_samples} muestras aleatorias: {indices}")

    # 2. Preparación del batch con índices directos de muestras.
    Xc_sub = X_coarse[indices].to(device)
    Xt_sub = X_topo[indices].to(device)
    y_sub = y_test[indices].to(device)

    # 3. Predicción y recorte central.
    with torch.no_grad():
        pred = model(Xc_sub, Xt_sub)

    # Desnormaliza antes de invertir la transformación logarítmica.
    if normalization_parameters is not None:
        normalization_parameters = coerce_normalization_parameters(normalization_parameters)
        Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max = normalization_parameters
        Xc_min, Xc_max = Xc_min.to(Xc_sub.device), Xc_max.to(Xc_sub.device)
        Xt_min, Xt_max = Xt_min.to(Xt_sub.device), Xt_max.to(Xt_sub.device)
        y_min, y_max = y_min.to(pred.device), y_max.to(pred.device)

        Xc_sub = Xc_sub * (Xc_max - Xc_min + 1e-8) + Xc_min
        Xt_sub = Xt_sub * (Xt_max - Xt_min + 1e-8) + Xt_min
        pred = pred * (y_max - y_min + 1e-8) + y_min
        y_sub = y_sub * (y_max - y_min + 1e-8) + y_min

    if log1p_exp1m_transform: # inverse transform
        pred = torch.expm1(pred)
        y_sub = torch.expm1(y_sub)
        Xc_sub = torch.expm1(Xc_sub)

    # Recorta la referencia al tamaño de salida, centrando diferencias impares.
    H_pred, W_pred = pred.shape[1:3]
    H_true, W_true = y_sub.shape[1:3]
    crop_h = (H_true - H_pred) // 2
    crop_w = (W_true - W_pred) // 2
    y_sub_cropped = y_sub[:, crop_h:crop_h + H_pred, crop_w:crop_w + W_pred, :]

    # Recorta las entradas gruesa y topográfica para alinearlas con la salida.
    crop_coarse = (total_pixels_to_crop_on_each_dim // cell_size_ratio) // 2
    if crop_coarse == 0:
        Xc_sub_cropped = Xc_sub
    else:
        Xc_sub_cropped = Xc_sub[
            :, crop_coarse:-crop_coarse, crop_coarse:-crop_coarse, :
        ]
    crop_topo = total_pixels_to_crop_on_each_dim // 2
    if crop_topo == 0:
        Xt_sub_cropped = Xt_sub
    else:
        Xt_sub_cropped = Xt_sub[
            :, crop_topo:-crop_topo, crop_topo:-crop_topo, :
        ]

    # Bicubic resize
    target_h_resize, target_w_resize = y_sub_cropped.shape[1], y_sub_cropped.shape[2] 
    resize_layer_bicubic = ResizeWithBicubic(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        bicubic = resize_layer_bicubic(Xc_sub_cropped[:, :, :, :1])  # Only the first channel, already cropped (coarse input)

    # Classical Subgrid resize
    target_h_resize, target_w_resize = y_sub.shape[1], y_sub.shape[2] #! Usamos dimensiones ANTES del cropeo para que se haga correctamente el algoritmo de subgrid
    resize_layer_subgrid = ResizeWithClassicalSubGrid(target_h_resize, target_w_resize).to(device)
    with torch.no_grad():
        classical_subgrid = resize_layer_subgrid(
            coarse_depth=Xc_sub[:, :, :, :1],   # Coarse depth map (sin crop)
            fine_dem=Xt_sub[:, :, :, :1],       # Fine DEM (sin crop)
            group_size_rows=grouping_parameter_for_subgrid_rows, 
            group_size_cols=grouping_parameter_for_subgrid_cols
        )
    classical_subgrid = classical_subgrid[:, crop_h:crop_h + H_pred, crop_w:crop_w + W_pred, :]

    n_samples = len(indices) if specific_indices is not None else n_samples
    # Clip values if specified
    if clip_value_min is not None:
        pred = torch.clamp(pred, min=clip_value_min)
        bicubic = torch.clamp(bicubic, min=clip_value_min)
        classical_subgrid = torch.clamp(classical_subgrid, min=clip_value_min)
    if clip_value_max is not None:
        pred = torch.clamp(pred, max=clip_value_max)
        bicubic = torch.clamp(bicubic, max=clip_value_max)
        classical_subgrid = torch.clamp(classical_subgrid, max=clip_value_max)

    pred_np = pred.cpu().numpy()
    bicubic_np = bicubic.cpu().numpy()
    classical_subgrid_np = classical_subgrid.cpu().numpy()
    coarse_cropped_np = Xc_sub_cropped.cpu().numpy()
    topo_cropped_np = Xt_sub_cropped.cpu().numpy()
    y_np = y_sub_cropped.cpu().numpy()

    # La máscara se valida y recorta para excluir NoData de mapas y métricas.
    if evaluation_mask is not None:
        if evaluation_mask.ndim != 2:
            raise ValueError(
                f"La máscara geográfica debe ser 2D; se recibió shape {tuple(evaluation_mask.shape)}"
            )
        H_pred, W_pred = y_np.shape[1:3]
        full_reference_shape = y_sub.shape[1:3]
        if tuple(evaluation_mask.shape) != full_reference_shape:
            raise ValueError(
                f"Tamaño incompatible de máscara en visualización: máscara "
                f"{evaluation_mask.shape}, referencia completa {full_reference_shape}"
            )
        plot_domain = np.asarray(
            evaluation_mask[
                crop_h:crop_h + H_pred,
                crop_w:crop_w + W_pred,
            ],
            dtype=bool,
        )
        if plot_domain.shape != (H_pred, W_pred):
            raise ValueError(
                f"Tamaño incompatible tras recortar la máscara: máscara "
                f"{plot_domain.shape}, arrays exportados {(H_pred, W_pred)}"
            )
    else:
        plot_domain = None

    def fine_visible(array2d):
        if plot_domain is None:
            return array2d
        masked = np.array(array2d, copy=True)
        masked[~plot_domain] = np.nan
        return masked

    if save_path.endswith("_RealCase"):
        for i, timestep in enumerate(indices):
            np.savez_compressed(
                f"{save_path}_comparacion_t{int(timestep):02d}.npz",
                coarse=coarse_cropped_np[i, :, :, 0].astype(np.float32),
                gt=y_np[i, :, :, 0].astype(np.float32),
                unet=pred_np[i, :, :, 0].astype(np.float32),
                bicubic=bicubic_np[i, :, :, 0].astype(np.float32),
                subgrid=classical_subgrid_np[i, :, :, 0].astype(np.float32),
                domain_mask=plot_domain if plot_domain is not None else np.ones(
                    y_np.shape[1:3], dtype=bool
                ),
            )

    # Error relativo medio sobre todos los píxeles (dry & wet)
    if plot_domain is not None:
        relative_domain = np.broadcast_to(
            plot_domain[None, :, :],
            y_np.shape[:3],
        )
        y_relative = y_np[..., 0][relative_domain]
        unet_relative = pred_np[..., 0][relative_domain]
        bicubic_relative = bicubic_np[..., 0][relative_domain]
        subgrid_relative = classical_subgrid_np[..., 0][relative_domain]
    else:
        y_relative = y_np[..., 0].ravel()
        unet_relative = pred_np[..., 0].ravel()
        bicubic_relative = bicubic_np[..., 0].ravel()
        subgrid_relative = classical_subgrid_np[..., 0].ravel()

    rel_error_unet = np.mean(np.abs((y_relative - unet_relative) / (y_relative + 1e-3))) * 100
    rel_error_bicubic = np.mean(np.abs((y_relative - bicubic_relative) / (y_relative + 1e-3))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_relative - subgrid_relative) / (y_relative + 1e-3))) * 100
    print(f"ERROR RELATIVO PROMEDIO (MAE denormalized) DE TODOS LOS PÍXELES (DRY & WET) SOBRE LAS {n_samples} samples:")
    print(f"UNet:         : {rel_error_unet:.2f}%")
    print(f"Bicubic:     : {rel_error_bicubic:.2f}%")
    print(f"Classical Subgrid: {rel_error_classical_subgrid:.2f}%\n")

    # Error relativo medio sólo sobre píxeles húmedos (donde h_true > threshold)
    mask = (np.abs(y_relative) > error_threshold)
    rel_error_unet = np.mean(np.abs((y_relative - unet_relative)[mask] / (y_relative[mask] + 1e-3))) * 100
    rel_error_bicubic = np.mean(np.abs((y_relative - bicubic_relative)[mask] / (y_relative[mask] + 1e-3))) * 100
    rel_error_classical_subgrid = np.mean(np.abs((y_relative - subgrid_relative)[mask] / (y_relative[mask] + 1e-3))) * 100

    print(f"ERROR RELATIVO PROMEDIO (MAE denormalized) DE SOLAMENTE LOS PÍXELES WET (EN LA REALIDAD) SOBRE LAS {n_samples} samples:")
    print(f"UNet:         : {rel_error_unet:.2f}%")
    print(f"Bicubic:     : {rel_error_bicubic:.2f}%")
    print(f"Classical Subgrid: {rel_error_classical_subgrid:.2f}%")

    # For plotting
    err_abs_signed = y_np - pred_np
    gt_binary = (np.abs(y_np) > error_threshold).astype(int)
    pred_binary = (np.abs(pred_np) > error_threshold).astype(int)
    diff_binary = pred_binary - gt_binary # 0 = Acierto (TN/TP); 1 = FP; -1 = FN

    output_dir = os.path.dirname(save_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")


    _, axes = plt.subplots(n_samples, 8, figsize=(25, 3 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(n_samples):
        # --- 1. Definir TODAS las imágenes a escalar juntas ---
        
        # Ground Truth (para la col 2)
        gt_img = y_np[i, :, :, 0]
        gt_masked = np.where(np.abs(gt_img) > error_threshold, gt_img, np.nan)
        gt_masked = fine_visible(gt_masked)

        # Bicubic Resize (para la col 3)
        bicubic_img = bicubic_np[i, :, :, 0]
        bicubic_masked = np.where(np.abs(bicubic_img) > error_threshold, bicubic_img, np.nan)
        bicubic_masked = fine_visible(bicubic_masked)

        # Classical Subgrid (para la col 4)
        classical_subgrid_img = classical_subgrid_np[i, :, :, 0]
        classical_subgrid_masked = np.where(np.abs(classical_subgrid_img) > error_threshold, classical_subgrid_img, np.nan)
        classical_subgrid_masked = fine_visible(classical_subgrid_masked)

        # Predicción UNet (para la col 5)
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        pred_np_masked = fine_visible(pred_np_masked)
        # --- 2. Calcular límites comunes para esas 4 imágenes ---
        images_to_scale = [gt_masked, bicubic_masked, classical_subgrid_masked, pred_np_masked]
        
        try:
            # Usamos nanmin/nanmax para ignorar los NaN
            vmin = np.nanmin([np.nanmin(img) for img in images_to_scale])
            vmax = np.nanmax([np.nanmax(img) for img in images_to_scale])
        except ValueError: # Ocurre si todo es NaN
            vmin = 0
            vmax = 1

        # --- 3. Pintar todas las columnas ---

        # Col 0: Coarse Input (escala propia) (!! USA LÍMITES COMUNES !!)
        coarse_img = coarse_cropped_np[i, :, :, 0]
        coarse_masked = np.where(np.abs(coarse_img) > error_threshold, coarse_img, np.nan)
        axes[i, 0].imshow(coarse_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 0].set_title(f"Coarse Input Cropped {indices[i]}")
        
        # Col 1: Topographic (escala propia)
        axes[i, 1].imshow(topo_cropped_np[i, :, :, 0], cmap=cmap)
        axes[i, 1].set_title("Topographic Input Cropped")
        
        # Col 2: Ground Truth (!! USA LÍMITES COMUNES !!)
        axes[i, 2].imshow(gt_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 2].set_title("Ground Truth")

        # Col 3: Bicubic Resize (!! USA LÍMITES COMUNES !!)
        axes[i, 3].imshow(bicubic_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 3].set_title("Bicubic Resize")

        # Col 4: Classical Subgrid Resize (!! USA LÍMITES COMUNES !!)
        axes[i, 4].imshow(classical_subgrid_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 4].set_title("Classical Subgrid Resize")

        # Col 5: UNet Prediction (!! USA LÍMITES COMUNES !!)
        axes[i, 5].imshow(pred_np_masked, cmap=cmap, vmin=vmin, vmax=vmax)
        axes[i, 5].set_title("UNet Prediction")

        diff_binary_img = diff_binary[i, :, :, 0]
        diff_binary_img = np.where(plot_domain, diff_binary_img, np.nan) if plot_domain is not None else diff_binary_img
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red']) # Orden de valores: -1 (Azul), 0 (Blanco), 1 (Rojo)       
        axes[i, 6].imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        axes[i, 6].set_title(f"Bin Err: Blue=FN, Red=FP")

        err_unet = err_abs_signed[i, :, :, 0]
        err_unet_masked = np.where(np.abs(err_unet) > error_threshold, err_unet, np.nan)
        err_unet_masked = fine_visible(err_unet_masked)
        axes[i, 7].imshow(err_unet_masked, cmap=cmap_reds)
        axes[i, 7].set_title(f"UNet Abs Err (>{error_threshold})")

        for j in range(8):
            axes[i, j].axis("off")

    # Guarda mapas y matrices por muestra usando save_path como prefijo.
    for i in range(n_samples):
        _, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(topo_cropped_np[i, :, :, 0], cmap='YlOrRd')
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("DEM", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_DEM_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved individual DEM map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_DEM_{i+1}.txt"
        np.savetxt(txt_output_path, topo_cropped_np[i, :, :, 0], fmt="%.6f")
        print(f"Saved individual DEM array to: {txt_output_path}")

        _, ax = plt.subplots(figsize=(4, 4))
        err_img = err_abs_signed[i, :, :, 0]
        err_img_masked = np.where(np.abs(err_img) > error_threshold, err_img, np.nan)
        err_img_masked = fine_visible(err_img_masked)
        im = ax.imshow(err_img_masked, cmap=cmap_reds)
        ax.set_title(f"GT err abs signed (>{error_threshold}) — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Error Abs", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_abs_err_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved individual signed abs error map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_abs_err_{i+1}.txt"
        np.savetxt(txt_output_path, err_img_masked, fmt="%.6f")
        print(f"Saved individual signed abs error array to: {txt_output_path}")

        _, ax = plt.subplots(figsize=(4, 4))
        GT_img = y_np[i, :, :, 0]
        GT_img_masked = np.where(np.abs(GT_img) > error_threshold, GT_img, np.nan)
        GT_img_masked = fine_visible(GT_img_masked)
        im = ax.imshow(GT_img_masked, cmap='winter')
        ax.set_title(f"GT — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("GT", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_GT_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved GT map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_GT_{i+1}.txt"
        np.savetxt(txt_output_path, GT_img_masked, fmt="%.6f")
        print(f"Saved individual GT array to: {txt_output_path}")
        _, ax = plt.subplots(figsize=(4, 4))
        diff_binary_img = diff_binary[i, :, :, 0]
        diff_binary_img = np.where(plot_domain, diff_binary_img, np.nan) if plot_domain is not None else diff_binary_img
        cmap_binary = mcolors.ListedColormap(['blue', 'white', 'red']) # Orden de valores: -1 (Azul), 0 (Blanco), 1 (Rojo)  
        im = ax.imshow(diff_binary_img, cmap=cmap_binary, vmin=-1, vmax=1)
        ax.set_title(f"Bin Err: Blue=FN, Red=FP — S. {indices[i]}")
        ax.axis('off')
        output_path = os.path.splitext(save_path)[0] + f"_bin_err_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved Bin Err map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_bin_err_{i+1}.txt"
        np.savetxt(txt_output_path, diff_binary_img, fmt="%.6f")
        print(f"Saved individual Bin Err array to: {txt_output_path}")
        

        _, ax = plt.subplots(figsize=(4, 4))
        X_coarse_img = coarse_cropped_np[i, :, :, 0]
        X_Coarse_img_masked = np.where(np.abs(X_coarse_img) > error_threshold, X_coarse_img, np.nan)
        im = ax.imshow(X_Coarse_img_masked, cmap='winter')
        ax.set_title(f"X_Coarse_cropped — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("X_Coarse_cropped", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_coarse_cropped_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved X_Coarse_cropped map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_coarse_cropped_{i+1}.txt"
        np.savetxt(txt_output_path, X_Coarse_img_masked, fmt="%.6f")
        print(f"Saved individual X_Coarse_cropped array to: {txt_output_path}")

        _, ax = plt.subplots(figsize=(4, 4))
        pred_np_im = pred_np[i, :, :, 0]
        pred_np_masked = np.where(np.abs(pred_np_im) > error_threshold, pred_np_im, np.nan)
        pred_np_masked = fine_visible(pred_np_masked)
        im = ax.imshow(pred_np_masked, cmap='winter')
        ax.set_title(f"UNet Prediction — S. {indices[i]}")
        ax.axis('off')
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("Prediction", rotation=270, labelpad=15)
        output_path = os.path.splitext(save_path)[0] + f"_pred_{i+1}.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"Saved UNet prediction map to: {output_path}")
        txt_output_path = os.path.splitext(save_path)[0] + f"_pred_{i+1}.txt"
        np.savetxt(txt_output_path, pred_np_masked, fmt="%.6f")
        print(f"Saved individual UNet prediction array to: {txt_output_path}")
    return pred_np



# ============================================================================
# Gráficos del caso real
# ============================================================================

def generate_real_case_extra_visualizations(
    *,
    model,
    X_real_case,
    y_real_case,
    device,
    cfg,
    norm_params,
    save_base_path,
    batch_size=16,
    conf_matrix_limits=(0.0, 0.1, 0.5, 1.0),
    wet_limits=(0.1, 0.5, 1.0),
    use_interpolation="subgrid",  # "subgrid" or "bicubic" or None
    specific_indices_print_progress=True,
    evaluation_mask=None,
):
    """Genera gráficos comparativos de profundidad y área inundada.

    La máscara booleana se recorta al dominio representado. Las profundidades
    se desnormalizan; las predicciones se limitan a los valores configurados.
    """

    model.eval()

    # Procesa las muestras en lotes, sin alterar su orden.
    dataset = TensorDataset(X_real_case[0], X_real_case[1])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Ajusta los métodos de referencia a las dimensiones de la verdad terreno.
    target_h, target_w = y_real_case.shape[1], y_real_case.shape[2]
    resize_layer_bicubic = ResizeWithBicubic(target_h, target_w).to(device)
    resize_layer_subgrid = ResizeWithClassicalSubGrid(target_h, target_w).to(device)

    preds_list, bicubic_list, subgrid_list = [], [], []

    with torch.no_grad():
        for batch_idx, (xb0, xb1) in enumerate(loader):
            xb0, xb1 = xb0.to(device), xb1.to(device)

            pred = model(xb0, xb1)
            bicubic = resize_layer_bicubic(xb0[:, :, :, :1])
            subgrid = resize_layer_subgrid(xb0, xb1[:, :, :, :1], group_size_rows=cfg.GROUPING_PARAMETER_FOR_SUBGRID_ROWS, group_size_cols=cfg.GROUPING_PARAMETER_FOR_SUBGRID_COLS)


            preds_list.append(pred.detach().cpu().numpy())
            bicubic_list.append(bicubic.detach().cpu().numpy())
            subgrid_list.append(subgrid.detach().cpu().numpy())

            if specific_indices_print_progress:
                print(f"Processed batch {batch_idx + 1}/{len(loader)}")

    predictions_np = np.concatenate(preds_list, axis=0)
    bicubic_np = np.concatenate(bicubic_list, axis=0)
    subgrid_np = np.concatenate(subgrid_list, axis=0)
    y_np = y_real_case.detach().cpu().numpy()

    # Desnormaliza todas las capas y recorta sólo la predicción de la U-Net.
    y_min, y_max = float(norm_params[4]), float(norm_params[5])
    predictions_np = denorm_inverse_clip(predictions_np, y_min=y_min, y_max=y_max, log1p_exp1m_transform=cfg.LOG1P_EXP1M_TRANSFORM, clip_min=cfg.CLIP_VALUE_MIN, clip_max=cfg.CLIP_VALUE_MAX, clip=True)
    y_np = denorm_inverse_clip(y_np, y_min=y_min, y_max=y_max, log1p_exp1m_transform=cfg.LOG1P_EXP1M_TRANSFORM, clip=False)
    bicubic_np = denorm_inverse_clip(bicubic_np, y_min=y_min, y_max=y_max, log1p_exp1m_transform=False, clip=False)
    subgrid_np = denorm_inverse_clip(subgrid_np, y_min=y_min, y_max=y_max, log1p_exp1m_transform=False, clip=False)

    # Centra referencias e interpolaciones para alinearlas con la predicción.
    _, h_pred, w_pred, c_pred = predictions_np.shape
    y_crop = central_crop_to_match(y_np, h_pred, w_pred, c_pred)
    bicubic_crop = central_crop_to_match(bicubic_np, h_pred, w_pred, c_pred)
    subgrid_crop = central_crop_to_match(subgrid_np, h_pred, w_pred, c_pred)

    print(f"predictions shape: {predictions_np.shape}")
    print(f"y_crop shape:      {y_crop.shape}")
    print(f"bicubic_crop shape:{bicubic_crop.shape}")
    print(f"subgrid_crop shape:{subgrid_crop.shape}")

    # La máscara excluye NoData y debe seguir el mismo recorte que las capas.
    if evaluation_mask is not None:
        evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
        if evaluation_mask.shape != y_np.shape[1:3]:
            raise ValueError(
                f"Tamaño incompatible de máscara en visualizaciones adicionales: "
                f"máscara {evaluation_mask.shape}, referencia completa {y_np.shape[1:3]}"
            )
        crop_h = (y_np.shape[1] - y_crop.shape[1]) // 2
        crop_w = (y_np.shape[2] - y_crop.shape[2]) // 2
        evaluation_mask = evaluation_mask[
            crop_h:crop_h + y_crop.shape[1],
            crop_w:crop_w + y_crop.shape[2],
        ]
        if evaluation_mask.shape != y_crop.shape[1:3]:
            raise ValueError(
                f"Tamaño incompatible tras recortar la máscara adicional: "
                f"{evaluation_mask.shape}, datos {y_crop.shape[1:3]}"
            )

    # 1) Scatter + histogram
    if evaluation_mask is not None:
        domain3d = np.broadcast_to(
            evaluation_mask[None, :, :],
            y_crop.shape[:3],
        )
        sim_points = y_crop[..., 0][domain3d]
        pred_points = predictions_np[..., 0][domain3d]
    else:
        sim_points = y_crop.flatten()
        pred_points = predictions_np.flatten()

    scatter_plot_sim_vs_pred(
        sim_points=sim_points,
        pred_points=pred_points,
        variable="Depth",
        units="m",
        savepath=save_base_path + "_scatter.png"
    )
    histogram_errors_plot_sim_vs_pred(
        sim_points=sim_points,
        pred_points=pred_points,
        variable="Depth",
        units="m",
        savepath=save_base_path + "_histogram_errors.png"
    )

    # 2) Confusion matrix
    confusion_matrix_sim_vs_pred(
        sim_points=sim_points,
        pred_points=pred_points,
        variable="Depth",
        units="m",
        limits=list(conf_matrix_limits),
        savepath=save_base_path + "_confusion.png"
    )

    # 3) Wet area vs time
    n_timesteps = y_crop.shape[0]
    print(f"\nCalculating wet area for {n_timesteps} timesteps...")

    wet_areas_sim, wet_areas_pred, wet_areas_int = [], [], []

    if use_interpolation.lower() == "bicubic":
        interp_stack = bicubic_crop
    elif use_interpolation.lower() == "subgrid":
        interp_stack = subgrid_crop
    else:
        interp_stack = np.zeros_like(predictions_np) # fallback to zeros if we do not want to use interpolation

    for ti in range(n_timesteps):
        img_sim = y_crop[ti]
        img_pred = predictions_np[ti]
        img_int = interp_stack[ti]

        # ensure 2D
        if img_sim.ndim > 2: img_sim = img_sim[..., 0]
        if img_pred.ndim > 2: img_pred = img_pred[..., 0]
        if img_int.ndim > 2: img_int = img_int[..., 0]

        if evaluation_mask is not None:
            img_sim = np.where(evaluation_mask, img_sim, 0.0)
            img_pred = np.where(evaluation_mask, img_pred, 0.0)
            img_int = np.where(evaluation_mask, img_int, 0.0)

        wet_areas_sim.append(calculate_wet_area(img_sim, cfg.CELLSIZE_FINE, list(wet_limits)))
        wet_areas_pred.append(calculate_wet_area(img_pred, cfg.CELLSIZE_FINE, list(wet_limits)))
        wet_areas_int.append(calculate_wet_area(img_int, cfg.CELLSIZE_FINE, list(wet_limits)))

    wet_areas_sim = np.array(wet_areas_sim).T
    wet_areas_pred = np.array(wet_areas_pred).T
    wet_areas_int = np.array(wet_areas_int).T

    times = np.arange(1, n_timesteps + 1)

    plot_wet_area_vs_time(
        wet_areas_sim, wet_areas_pred, wet_areas_int, times,
        variable="Depth", units="m",
        limits=list(wet_limits),
        savepath=save_base_path + "_wet_area.png"
    )

    return {
        "pred": predictions_np,
        "y": y_crop,
        "bicubic": bicubic_crop,
        "subgrid": subgrid_crop,
    }


def scatter_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='scatter_plot_sim_vs_pred.png'):
    """Guarda la densidad de valores simulados frente a predichos."""
    
    # 1. Asegurar que son numpy arrays y aplanarlos (1D)
    sim_points = np.array(sim_points).flatten()
    pred_points = np.array(pred_points).flatten()

    # 2. REEMPLAZO DE NaNs POR CERO
    # np.nan_to_num reemplaza nan con 0.0 (y también maneja infinitos si los hubiera)
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)

    # 3. Comprobación de seguridad: Si no quedan datos tras limpiar, salir
    if len(sim_points) == 0:
        print("ADVERTENCIA: Los arrays de entrada están vacíos.")
        return


    min_val = min(sim_points.min(), pred_points.min())
    max_val = max(sim_points.max(), pred_points.max())

    plt.figure(figsize=(8, 8))
    
    # Hexbin maneja bien grandes cantidades de datos
    hb = plt.hexbin(pred_points, sim_points, gridsize=200, cmap='viridis', mincnt=1, bins='log')
    
    plt.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--') 
    
    plt.xlabel(f'Predicted {variable} ({units})', fontsize=18)
    plt.ylabel(f'Simulated {variable} ({units})', fontsize=18)
    plt.grid(False)

    # Cálculos para ejes (redondeos)
    x_min = round(pred_points.min(), 1)
    x_max = round(pred_points.max(), 1)
    y_min = round(sim_points.min(), 1)
    y_max = round(sim_points.max(), 1)

    # Generación de Ticks
    x_min_tick = int(np.floor(x_min))
    x_max_tick = int(np.ceil(x_max))
    if x_min_tick == x_max_tick:
        x_ticks = np.array([x_min_tick])
    else:
        x_ticks = np.linspace(x_min_tick, x_max_tick, num=5)
    
    x_ticks = np.unique(np.concatenate(([x_min_tick, x_max_tick], x_ticks))).astype(int)

    y_min_tick = int(np.floor(y_min))
    y_max_tick = int(np.ceil(y_max))
    if y_min_tick == y_max_tick:
        y_ticks = np.array([y_min_tick])
    else:
        y_ticks = np.linspace(y_min_tick, y_max_tick, num=5)
        
    y_ticks = np.unique(np.concatenate(([y_min_tick, y_max_tick], y_ticks))).astype(int)

    # Asegurar extremos
    x_ticks_full = np.unique(np.append(x_ticks, [x_min, x_max]))
    y_ticks_full = np.unique(np.append(y_ticks, [y_min, y_max]))
    
    plt.xticks(x_ticks_full, fontsize=18)
    plt.yticks(y_ticks_full, fontsize=18)

    # Estadísticas
    rho, _ = pearsonr(sim_points, pred_points)
    rmse = np.sqrt(np.mean((sim_points - pred_points) ** 2))

    # Texto de estadísticas
    plt.text(
        x_min + 0.05 * (x_max - x_min),
        y_max - 0.05 * (y_max - y_min),
        f'$\\rho$ = {rho:.3f}\nRMSE = {rmse:.3f}',
        fontsize=18,
        verticalalignment='top',
        horizontalalignment='left'
    )

    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)

    # Barra de color
    ax = plt.gca()
    cb_ax = inset_axes(ax, width="4%", height="20%", loc='lower right', borderpad=4)
    cbar = plt.colorbar(hb, cax=cb_ax)
    cbar.ax.set_title('Density', fontsize=12, fontweight='bold', pad=10)
    cbar.ax.text(-0.9, 0, 'Low', va='bottom', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.text(-0.9, 1, 'High', va='top', ha='right', fontsize=10, transform=cbar.ax.transAxes)
    cbar.ax.tick_params(labelsize=8) 
    # cbar.formatter.set_powerlimits((0, 0)) # Si queremos formatear los números (ej. notación científica o enteros)
    # cbar.update_ticks()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300, bbox_inches='tight')
    print(f"Gráfico guardado en: {savepath}")
    plt.close()


def histogram_errors_plot_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', savepath='histogram_errors_plot_sim_vs_pred.png'):
    """Guarda histogramas del error ``simulado - predicho`` en escala lineal y logarítmica."""
    
    # 1. OPTIMIZACIÓN DE DATOS (Ravel + isfinite)
    sim_points = np.ravel(sim_points)
    pred_points = np.ravel(pred_points)

    # REEMPLAZO DE NaNs POR CERO
    # np.nan_to_num reemplaza nan con 0.0 (y también maneja infinitos si los hubiera)
    sim_points = np.nan_to_num(sim_points, nan=0.0)
    pred_points = np.nan_to_num(pred_points, nan=0.0)

    if len(sim_points) == 0:
        print("ADVERTENCIA: No hay puntos válidos para graficar.")
        return

    # 2. CÁLCULO DE ESTADÍSTICAS (Una sola vez)
    errors = sim_points - pred_points
    mean_error = np.mean(errors)
    std_error = np.std(errors)
    rmse = np.sqrt(np.mean(np.square(errors)))

    # Calculamos la desviación máxima absoluta para crear un rango simétrico. Si el error es 0 perfecto, damos un pequeño margen para evitar error de ploteo
    max_abs_err = np.max(np.abs(errors))
    if max_abs_err == 0: 
        max_abs_err = 1.0

    # Definimos los bordes de los bins manualmente.
    # Usamos 51 bins (IMPAR) para que haya una barra central exacta.
    # linspace pide el número de bordes, así que pedimos 52 bordes para obtener 51 barras.
    bins_edges = np.linspace(-max_abs_err, max_abs_err, 52)

    # Preparamos el texto de estadísticas
    textstr = '\n'.join((
        f'RMSE = {rmse:.3f}',
        f'Mean = {mean_error:.3f}',
        f'Std  = {std_error:.3f}',
        f'N    = {len(errors)}'))
    
    # Preparamos los nombres de archivo
    # Separa 'carpeta/archivo' de '.png'
    base_name, ext = os.path.splitext(savepath)
    
    # Lista de configuraciones: (Es_Logaritmica, Ruta_Salida)
    configs = [
        (False, savepath),
        (True, f"{base_name}_logscale{ext}")
    ]

    # 3. BUCLE DE GRAFICADO (Genera las 2 gráficas)
    for is_log, current_savepath in configs:
        
        plt.figure(figsize=(10, 6))
        
        # plt.hist tiene un parámetro 'log' nativo que maneja las barras mejor que cambiar el eje después
        plt.hist(errors, bins=bins_edges, color='skyblue', edgecolor='black', alpha=0.7, zorder=3, log=is_log)
        
        # Líneas de referencia
        plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error', zorder=4)
        plt.axvline(x=mean_error, color='green', linestyle=':', linewidth=2, label='Mean Error', zorder=4)

        # Etiquetas y Títulos
        scale_label = " (Log Scale)" if is_log else ""
        plt.xlabel(f'Error ({variable} in {units}) [Sim - Pred]', fontsize=14)
        plt.ylabel(f'Frequency{scale_label}', fontsize=14)
        # plt.title(f'Error Distribution: {variable}{scale_label}', fontsize=14)
        
        # Ticks
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        
        # Grid (el grid menor ayuda mucho en log scale)
        if is_log:
            plt.grid(True, which="both", ls="-", alpha=0.2, zorder=0)
        else:
            plt.grid(axis='y', alpha=0.5, linestyle='--', zorder=0)

        plt.legend(fontsize=12)

        # Caja de texto (Stats)
        props = dict(boxstyle='round', facecolor='white', alpha=0.8)
        ax = plt.gca()
        ax.text(0.95, 0.95, textstr, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', horizontalalignment='right', bbox=props)

        # Guardado
        os.makedirs(os.path.dirname(current_savepath), exist_ok=True)
        plt.savefig(current_savepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfico guardado: {current_savepath}")


def confusion_matrix_sim_vs_pred(sim_points: np.ndarray, pred_points: np.ndarray, variable='depth', units='m', limits=[0.0, 0.1, 0.5, 1.0], savepath='confusion_matrix_sim_vs_pred.png'):
    """Guarda la frecuencia relativa conjunta por intervalos de profundidad."""
    extended_limits = limits + [max(sim_points.max(), pred_points.max()) + 1]
    bins = len(extended_limits) - 1

    conf_matrix, _, _ = np.histogram2d(sim_points, pred_points, bins=[extended_limits, extended_limits])
    conf_matrix_freq = conf_matrix / conf_matrix.sum()

    plt.figure(figsize=(8, 8))

    # Crear colormap personalizado que garantice blanco para 0
    colors = ['white', '#deebf7', '#9ecae1', '#3182bd', '#08519c']
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list('custom_blues', colors, N=n_bins)
    
    # Asegurar que exactamente 0 mapee a blanco
    norm = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=conf_matrix_freq.max())

    
    # Invertir el eje y para que los valores menores estén arriba
    plt.imshow(conf_matrix_freq, interpolation='nearest', cmap=cmap, origin='upper', norm=norm)

    plt.xlabel(f'Predicted {variable} ({units})', fontsize=18)
    plt.ylabel(f'Simulated {variable} ({units})', fontsize=18)
    plt.xticks(np.arange(bins) - 0.5, labels=[f'{extended_limits[i]:.2f}' for i in range(bins)], rotation=45, fontsize=18)
    plt.yticks(np.arange(bins) - 0.5, labels=[f'{extended_limits[i]:.2f}' for i in range(bins)], fontsize=18)

    for i in range(bins):
        for j in range(bins):
            freq = conf_matrix_freq[i, j]
            rgba = cmap(norm(freq))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            text_color = 'black' if luminance > 0.7 else 'white'
            plt.text(j, i, f'{freq:.3f}', ha='center', va='center', color=text_color, fontsize=18)

    plt.tight_layout()
    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300)


def plot_wet_area_vs_time(wet_areas_sim: np.ndarray, wet_areas_pred: np.ndarray, 
                    wet_areas_int: np.ndarray, times: np.ndarray, variable='Depth', units='m',
                    limits=[0.1, 0.5, 1.0], savepath='wet_area_vs_time.png'):
    """Compara áreas inundadas (km²) por intervalo de profundidad a lo largo del tiempo (h)."""
    
    n_ranges = len(limits)
    datasets = [wet_areas_sim, wet_areas_pred, wet_areas_int]
    dataset_names = ['Sim', 'Pred', 'Int']
    
    for i, dataset in enumerate(datasets):
        if dataset.shape[0] != n_ranges:
            raise ValueError(f"{dataset_names[i]} debe tener {n_ranges} filas (rangos), pero tiene {dataset.shape[0]}")
        if len(times) != dataset.shape[1]:
            raise ValueError(f"times debe tener {dataset.shape[1]} elementos para {dataset_names[i]}, pero tiene {len(times)}")
    
    _, ax = plt.subplots(figsize=(10, 8))
    colors = ["#77E5E9", "#391BE0", "#030207", "#A51392", "#460246"]
    colors = colors[:n_ranges]
    
    depth_labels = []
    for i in range(n_ranges):
        if i == n_ranges - 1:
            depth_labels.append(f'> {limits[-1]} {units}')
        else:
            depth_labels.append(f'{limits[i]} - {limits[i+1]} {units}')
    
    methodologies = [
        ('Sim.', wet_areas_sim, '-', 2.0),
        ('Pred.', wet_areas_pred, '--', 2.0),
        ('Int.', wet_areas_int, ':', 2.0)
    ]
    
    for method_name, data, line_style, line_width in methodologies:
        for i in range(n_ranges):
            ax.plot(times, data[i], 
                    color=colors[i],
                    linestyle=line_style,
                    linewidth=line_width,
                    alpha=0.9)
    
    legend_elements = []
    
    legend_elements.append(
        Rectangle((0, 0), 1, 1, fc="none", ec="none", alpha=0, label=f'{variable} ({units})')
    )
    for i in range(n_ranges):
        legend_elements.append(
            Line2D([0], [0], color=colors[i], linestyle='-', 
                  linewidth=3, label=depth_labels[i])
        )
    legend_elements.append(
        Rectangle((5, 0), 1, 1, fc="none", ec="none", alpha=0, label=f'')
    )
    for method_name, _, line_style, line_width in methodologies:
        legend_elements.append(
            Line2D([0], [0], color='black', linestyle=line_style, 
                  linewidth=line_width, label=method_name)
        )

    ax.legend(handles=legend_elements, 
             loc='upper left',
             frameon=True, 
             fancybox=True, 
             shadow=True,
             ncol=2,
             bbox_to_anchor=(0.02, 0.98),
             fontsize=14)

    ax.set_xlabel('Time (h)', fontsize=14)
    ax.set_ylabel('Area (km²)', fontsize=14)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(0, max(times))
    max_value = max(np.max(wet_areas_sim), np.max(wet_areas_pred), np.max(wet_areas_int))
    ax.set_ylim(0, max_value * 1.15)
    xticks = np.arange(0, int(times[-1]) + 1)
    if len(xticks) > 10:
        step = max(1, int(np.ceil(len(xticks) / 9)))
        xticks = np.unique(np.concatenate(([0, int(times[-1])], xticks[::step])))
    else:
        xticks = np.unique(np.concatenate(([0, int(times[-1])], xticks)))
    ax.set_xticks(xticks)
    ax.tick_params(axis='both', which='major', labelsize=14)
    plt.tight_layout()

    os.makedirs(os.path.dirname(savepath), exist_ok=True)
    plt.savefig(savepath, dpi=300, bbox_inches='tight')

    print(f"Gráfico comparativo guardado en: {savepath}")



# ============================================================================
# Auxiliares
# ============================================================================

def calculate_wet_area(image, cellsize, limits=[0.1, 0.5, 1.0]):
    """Calcula el área por intervalo de profundidad en una imagen 2D.

    ``cellsize`` se expresa en metros y las áreas devueltas en km².
    """
    
    # Validar que la imagen sea 2D
    if image.ndim != 2:
        raise ValueError("La imagen debe ser un array 2D")
    
    # Validar que cellsize sea positivo
    if cellsize <= 0:
        raise ValueError("cellsize debe ser un valor positivo")
    
    n_ranges = len(limits)
    areas = np.zeros(n_ranges)
    
    # Convierte el área de cada celda de m² a km².
    cell_area_km2 = (cellsize * cellsize) / 1_000_000  # m² to km²
    
    # Contar celdas para cada rango de profundidad/velocidad
    for i in range(n_ranges):
        if i == n_ranges - 1:
            # Último rango (especial): mayor que el último límite
            mask = (image >= limits[i])
        else:
            # Resto de rangos inicial o intermedios: entre limits[i] y limits[i+1]
            mask = (image >= limits[i]) & (image < limits[i+1])
        
        # Contar número de celdas en este rango y calcular área total
        num_cells = np.sum(mask)
        areas[i] = num_cells * cell_area_km2
    
    return areas


def central_crop_to_match(arr, target_h, target_w, target_c):
    """Recorta centrado un array NHWC a las dimensiones objetivo."""
    _, h, w, _ = arr.shape
    start_h = (h - target_h) // 2
    start_w = (w - target_w) // 2
    return arr[:, start_h:start_h + target_h, start_w:start_w + target_w, :target_c]


def denorm_inverse_clip(x, *, y_min, y_max, log1p_exp1m_transform, clip_min=None, clip_max=None, clip=True):
    """Desnormaliza al rango original, invierte ``log1p`` y aplica límites opcionales."""
    x = x * (y_max - y_min) + y_min
    if log1p_exp1m_transform:
        x = np.expm1(x)
    if clip:
        if clip_min is not None:
            x = np.clip(x, a_min=clip_min, a_max=None)
        if clip_max is not None:
            x = np.clip(x, a_min=None, a_max=clip_max)
    return x
