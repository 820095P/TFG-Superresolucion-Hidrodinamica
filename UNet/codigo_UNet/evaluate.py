import os
import time
import numpy as np
import torch
import torch.distributed as dist

from data_preparation import coerce_normalization_parameters
from unet_model import ResizeWithBicubic, ResizeWithClassicalSubGrid

def evaluate_model(model, criterion, X_test, y_test,
                           log1p_exp1m_transform=False,
                           normalization_parameters=None,
                           error_threshold=0.001,
                           device='cpu',
                           clip_value_min=None, clip_value_max=None,
                           grouping_parameter_for_subgrid_rows=1,
                           grouping_parameter_for_subgrid_cols=1,
                           save_txt_with_metrics=False,
                           save_predictions=False,
                           predictions_save_path=None,
                           measure_unet_cost=False,
                           evaluation_mask=None,
                           evaluation_mask_path=None):
    """
    Evalúa el modelo, SubGrid y bicúbica sobre muestras de dominio completo.

    Devuelve sumas y contadores que pueden agregarse entre ranks con
    ``all_reduce``. Los tensores de datos están en NHWC; las predicciones y
    referencias se recortan centralmente para hacer coincidir sus dimensiones.
    Si se solicita el TXT detallado y se proporciona ``predictions_save_path``,
    el proceso de rango 0 escribe las métricas por imagen.

    Args:
        model: Modelo evaluado.
        criterion: Función de pérdida usada para el modelo.
        X_test (tuple): Tensores de entrada gruesa y topográfica NHWC.
        y_test (torch.Tensor): Objetivos finos NHWC.
        log1p_exp1m_transform (bool): Aplica ``expm1`` tras desnormalizar.
        normalization_parameters: Parámetros para devolver los datos a su
            escala original.
        error_threshold (float): Umbral para las métricas húmedo/seco.
        device: Dispositivo de evaluación.
        clip_value_min (float | None): Límite inferior de las predicciones.
        clip_value_max (float | None): Límite superior de las predicciones.
        grouping_parameter_for_subgrid_rows (int): Filas gruesas por grupo
            para el benchmark SubGrid.
        grouping_parameter_for_subgrid_cols (int): Columnas gruesas por grupo
            para el benchmark SubGrid.
        save_txt_with_metrics (bool): Activa la escritura de métricas por imagen.
        save_predictions (bool): Solicita preparar el directorio por rango
            bajo ``predictions_save_path``.
        predictions_save_path (str | None): Carpeta base de resultados y
            prefijo del TXT detallado.
        measure_unet_cost (bool): Mide tiempo y memoria de inferencia CUDA.
        evaluation_mask (numpy.ndarray | None): Máscara booleana 2D del dominio
            válido; ``True`` incluye la celda en las métricas.
        evaluation_mask_path (str | None): Ruta informativa escrita en la
            cabecera del TXT detallado.

    Returns:
        tuple: Tres tuplas de acumuladores, para U-Net, SubGrid y bicúbica.
        Cada una contiene sumas de errores, conteos, error relativo de volumen
        y contadores TP/FP/FN; la tupla U-Net incluye además la suma de pérdidas.

    Raises:
        ValueError: Si la máscara no es 2D, contiene valores no finitos, está
            vacía, no coincide con las dimensiones de referencia o si hay
            valores no finitos dentro del dominio evaluado.
    """
    normalization_parameters = coerce_normalization_parameters(normalization_parameters)
    model.eval()
    rank = dist.get_rank() if dist.is_initialized() else 0
    if evaluation_mask is not None:
        if evaluation_mask.ndim != 2:
            raise ValueError(
                f"La máscara geográfica debe ser 2D; se recibió shape {tuple(evaluation_mask.shape)}"
            )
        if not bool(np.isfinite(evaluation_mask).all()):
            raise ValueError("La máscara geográfica contiene valores no booleanos o no finitos.")
        evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
        if evaluation_mask.sum() == 0:
            raise ValueError("La máscara geográfica está vacía.")
    # --- Preparación de Datos y DataLoader ---
    X_test_coarse_tensor, X_test_topo_tensor = X_test[0].to(device), X_test[1].to(device)
    y_test_tensor = y_test.to(device)

    test_dataset = torch.utils.data.TensorDataset(X_test_coarse_tensor, X_test_topo_tensor, y_test_tensor)

    # main.py ya reparte las muestras entre procesos.
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8, shuffle=False)

    # --- Inicialización de Acumuladores ---
    loss_sum_model, sum_sq_err_model, sum_abs_err_model, count_total_model = 0.0, 0.0, 0.0, 0
    sum_sq_err_masked_model, sum_abs_err_masked_model, count_masked_model = 0.0, 0.0, 0
    vol_rel_error_sum_model, valid_vol_count_model = 0.0, 0
    TP_model, FP_model, FN_model = 0, 0, 0

    sum_sq_err_subgrid, sum_abs_err_subgrid = 0.0, 0.0
    sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, count_masked_subgrid = 0.0, 0.0, 0
    vol_rel_error_sum_subgrid, valid_vol_count_subgrid = 0.0, 0
    TP_subgrid, FP_subgrid, FN_subgrid = 0, 0, 0

    sum_sq_err_bicubic, sum_abs_err_bicubic = 0.0, 0.0
    sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, count_masked_bicubic = 0.0, 0.0, 0
    vol_rel_error_sum_bicubic, valid_vol_count_bicubic = 0.0, 0
    TP_bicubic, FP_bicubic, FN_bicubic = 0, 0, 0

    if save_predictions and predictions_save_path is not None:
        rank_save_path = os.path.join(predictions_save_path, f"test_set_results/rank_{rank}")
        os.makedirs(rank_save_path, exist_ok=True)

    # Archivo TXT para métricas detalladas por imagen
    metrics_file = None
    if save_txt_with_metrics and predictions_save_path is not None and rank == 0:
        txt_path = predictions_save_path + "_detailed_metrics_per_image.txt"
        os.makedirs(os.path.dirname(txt_path), exist_ok=True) # asegurarse de que el directorio existe
        metrics_file = open(txt_path, "w")
        # Cabecera
        if evaluation_mask is not None:
            metrics_file.write("# Dominio de evaluación: máscara geográfica\n")
            if evaluation_mask_path:
                metrics_file.write(f"# DEM de evaluación: {evaluation_mask_path}\n")
            metrics_file.write(
                f"# Mask shape: {evaluation_mask.shape}; valid cells per field: {int(evaluation_mask.sum())}\n"
            )
        else:
            metrics_file.write("# Dominio de evaluación: rectangular\n")
        metrics_file.write(f"# {'Time step':<10} {'MAE':<15} {'CSI':<15} {'TP':<10} {'TN':<10} {'FP':<10} {'FN':<10}\n")

    subgrid_solver, bicubic_resizer = None, None
    global_sample_index = 0

    if measure_unet_cost:
        torch.cuda.synchronize(device)
        baseline_memory = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        inference_time = 0.0

    with torch.no_grad():
        for batch_idx, (coarse_batch, topo_batch_orig, fine_batch_orig) in enumerate(test_loader):
            if measure_unet_cost:
                torch.cuda.synchronize(device)
                start_time = time.perf_counter()

            outputs = model(coarse_batch, topo_batch_orig)

            if measure_unet_cost:
                torch.cuda.synchronize(device)
                inference_time += time.perf_counter() - start_time
                if batch_idx == len(test_loader) - 1:
                    peak_memory_allocated = torch.cuda.max_memory_allocated(device)
                    peak_memory_reserved = torch.cuda.max_memory_reserved(device)
                    additional_peak_memory = peak_memory_allocated - baseline_memory

            fine_batch = fine_batch_orig.clone()

            coarse_batch_processed = coarse_batch.clone()
            topo_batch_processed = topo_batch_orig.clone()

            if normalization_parameters is not None:
                Xc_min, Xc_max, Xt_min, Xt_max, y_min, y_max = normalization_parameters
                Xc_min, Xc_max = Xc_min.to(coarse_batch_processed.device), Xc_max.to(coarse_batch_processed.device)
                Xt_min, Xt_max = Xt_min.to(topo_batch_processed.device), Xt_max.to(topo_batch_processed.device)
                y_min, y_max = y_min.to(fine_batch.device), y_max.to(fine_batch.device)

                outputs = outputs * (y_max - y_min + 1e-8) + y_min
                fine_batch = fine_batch * (y_max - y_min + 1e-8) + y_min
                coarse_batch_processed = coarse_batch_processed * (Xc_max - Xc_min + 1e-8) + Xc_min
                topo_batch_processed = topo_batch_processed * (Xt_max - Xt_min + 1e-8) + Xt_min

            if log1p_exp1m_transform:
                outputs = torch.expm1(outputs)
                fine_batch = torch.expm1(fine_batch)
                coarse_batch_processed = torch.expm1(coarse_batch_processed)

            H_true, W_true = fine_batch.shape[1:3]
            if subgrid_solver is None:
                subgrid_solver = ResizeWithClassicalSubGrid(H_true, W_true).to(device)
                bicubic_resizer = ResizeWithBicubic(H_true, W_true).to(device)

            subgrid_outputs = subgrid_solver(coarse_batch_processed, topo_batch_processed[:,:,:,:1], group_size_rows=grouping_parameter_for_subgrid_rows, group_size_cols=grouping_parameter_for_subgrid_cols)
            bicubic_outputs = bicubic_resizer(coarse_batch_processed)

            if clip_value_min is not None: outputs = torch.clamp(outputs, min=clip_value_min)
            if clip_value_max is not None: outputs = torch.clamp(outputs, max=clip_value_max)

            H_pred, W_pred = outputs.shape[1:3]
            crop_h = (H_true - H_pred) // 2
            crop_w = (W_true - W_pred) // 2

            h_true = fine_batch[:, crop_h:crop_h + H_pred, crop_w:crop_w + W_pred, :]
            h_pred_model = outputs
            h_pred_subgrid = subgrid_outputs[:, crop_h:crop_h + H_pred, crop_w:crop_w + W_pred, :]
            h_pred_bicubic = bicubic_outputs[:, crop_h:crop_h + H_pred, crop_w:crop_w + W_pred, :]

            if evaluation_mask is not None:
                if evaluation_mask.shape != fine_batch.shape[1:3]:
                    raise ValueError(
                        f"Tamaño incompatible de máscara geográfica: máscara {evaluation_mask.shape}, "
                        f"referencia completa {fine_batch.shape[1:3]}"
                    )
                cropped_mask = evaluation_mask[
                    crop_h:crop_h + H_pred,
                    crop_w:crop_w + W_pred,
                ]
                if cropped_mask.shape != h_true.shape[1:3]:
                    raise ValueError(
                        f"Tamaño incompatible tras recortar la máscara: máscara "
                        f"{cropped_mask.shape}, referencia/reconstrucciones {h_true.shape[1:3]}"
                    )
                valid_mask = torch.as_tensor(
                    cropped_mask, dtype=torch.bool, device=device
                ).unsqueeze(0).unsqueeze(-1).expand(h_true.shape)
                if (
                    not torch.isfinite(h_true[valid_mask]).all()
                    or not torch.isfinite(h_pred_model[valid_mask]).all()
                    or not torch.isfinite(h_pred_subgrid[valid_mask]).all()
                    or not torch.isfinite(h_pred_bicubic[valid_mask]).all()
                ):
                    raise ValueError(
                        "NaN o infinito encontrado dentro del dominio geográfico válido "
                        "en la referencia o en una reconstrucción."
                    )
                domain_mask = valid_mask
                num_pixels = int(domain_mask.sum().item())
            else:
                domain_mask = torch.ones_like(h_true, dtype=torch.bool)
                if (
                    not torch.isfinite(h_true).all()
                    or not torch.isfinite(h_pred_model).all()
                    or not torch.isfinite(h_pred_subgrid).all()
                    or not torch.isfinite(h_pred_bicubic).all()
                ):
                    raise ValueError(
                        "NaN o infinito encontrado en la evaluación rectangular "
                        "en la referencia o en una reconstrucción."
                    )
                num_pixels = h_true.numel()

            loss_sum_model += criterion(h_pred_model, h_true).item()
            count_total_model += num_pixels
            diff_model = h_pred_model - h_true
            diff_subgrid = h_pred_subgrid - h_true
            diff_bicubic = h_pred_bicubic - h_true
            sum_sq_err_model += (diff_model[domain_mask] ** 2).sum().item()
            sum_abs_err_model += torch.abs(diff_model[domain_mask]).sum().item()
            sum_sq_err_subgrid += (diff_subgrid[domain_mask] ** 2).sum().item()
            sum_abs_err_subgrid += torch.abs(diff_subgrid[domain_mask]).sum().item()
            sum_sq_err_bicubic += (diff_bicubic[domain_mask] ** 2).sum().item()
            sum_abs_err_bicubic += torch.abs(diff_bicubic[domain_mask]).sum().item()

            if metrics_file is not None:
                batch_size_curr = h_true.shape[0]

                for i in range(batch_size_curr):
                    img_true = h_true[i]
                    img_pred = h_pred_model[i]

                    img_domain = domain_mask[i, ..., 0]
                    if evaluation_mask is not None:
                        mae_i = torch.abs(img_pred - img_true)[img_domain].mean().item()
                    else:
                        mae_i = torch.mean(torch.abs(img_pred - img_true)).item()

                    bin_true = ((img_true >= error_threshold) & img_domain.unsqueeze(-1)).int()
                    bin_pred = ((img_pred >= error_threshold) & img_domain.unsqueeze(-1)).int()

                    valid_i = img_domain.unsqueeze(-1)
                    tp_i = (valid_i & (bin_true == 1) & (bin_pred == 1)).sum().item()
                    tn_i = (valid_i & (bin_true == 0) & (bin_pred == 0)).sum().item()
                    fp_i = (valid_i & (bin_true == 0) & (bin_pred == 1)).sum().item()
                    fn_i = (valid_i & (bin_true == 1) & (bin_pred == 0)).sum().item()

                    denominator = tp_i + fp_i + fn_i
                    csi_i = (tp_i / denominator) if denominator > 0 else 1.0
                    if denominator == 0 and tn_i > 0: csi_i = 1.0

                    metrics_file.write(f"{(global_sample_index+1):<10} {mae_i:<15.6f} {csi_i:<15.4f} {tp_i:<10} {tn_i:<10} {fp_i:<10} {fn_i:<10}\n")

                    global_sample_index += 1

            wet_domain = domain_mask & (h_true >= error_threshold)
            mask = wet_domain
            if mask.sum() > 0:
                masked_pixel_count = mask.sum().item()
                count_masked_model += masked_pixel_count
                sum_sq_err_masked_model += ((h_pred_model - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_model += torch.abs((h_pred_model - h_true)[mask]).sum().item()
                count_masked_subgrid += masked_pixel_count
                sum_sq_err_masked_subgrid += ((h_pred_subgrid - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_subgrid += torch.abs((h_pred_subgrid - h_true)[mask]).sum().item()
                count_masked_bicubic += masked_pixel_count
                sum_sq_err_masked_bicubic += ((h_pred_bicubic - h_true)[mask] ** 2).sum().item()
                sum_abs_err_masked_bicubic += torch.abs((h_pred_bicubic - h_true)[mask]).sum().item()

            vol_true = torch.where(
                domain_mask,
                h_true,
                torch.zeros_like(h_true),
            ).sum(dim=[1, 2, 3])
            vol_mask = vol_true > 0
            y_true_binary = ((h_true >= error_threshold) & domain_mask).int()

            vol_pred_model = torch.where(domain_mask, h_pred_model, torch.zeros_like(h_pred_model)).sum(dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_model += (torch.abs(vol_true[vol_mask] - vol_pred_model[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_model += vol_mask.sum().item()
            y_pred_binary_model = ((h_pred_model >= error_threshold) & domain_mask).int()
            TP_model += int(((y_true_binary == 1) & (y_pred_binary_model == 1)).sum().item())
            FP_model += int(((y_true_binary == 0) & (y_pred_binary_model == 1)).sum().item())
            FN_model += int(((y_true_binary == 1) & (y_pred_binary_model == 0)).sum().item())

            vol_pred_subgrid = torch.where(domain_mask, h_pred_subgrid, torch.zeros_like(h_pred_subgrid)).sum(dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_subgrid += (torch.abs(vol_true[vol_mask] - vol_pred_subgrid[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_subgrid += vol_mask.sum().item()
            y_pred_binary_subgrid = ((h_pred_subgrid >= error_threshold) & domain_mask).int()
            TP_subgrid += int(((y_true_binary == 1) & (y_pred_binary_subgrid == 1)).sum().item())
            FP_subgrid += int(((y_true_binary == 0) & (y_pred_binary_subgrid == 1)).sum().item())
            FN_subgrid += int(((y_true_binary == 1) & (y_pred_binary_subgrid == 0)).sum().item())

            vol_pred_bicubic = torch.where(domain_mask, h_pred_bicubic, torch.zeros_like(h_pred_bicubic)).sum(dim=[1, 2, 3])
            if vol_mask.sum() > 0:
                vol_rel_error_sum_bicubic += (torch.abs(vol_true[vol_mask] - vol_pred_bicubic[vol_mask]) / vol_true[vol_mask]).sum().item()
                valid_vol_count_bicubic += vol_mask.sum().item()
            y_pred_binary_bicubic = ((h_pred_bicubic >= error_threshold) & domain_mask).int()
            TP_bicubic += int(((y_true_binary == 1) & (y_pred_binary_bicubic == 1)).sum().item())
            FP_bicubic += int(((y_true_binary == 0) & (y_pred_binary_bicubic == 1)).sum().item())
            FN_bicubic += int(((y_true_binary == 1) & (y_pred_binary_bicubic == 0)).sum().item())

    if metrics_file is not None:
        metrics_file.close()
        print(f"Métricas detalladas por imagen guardadas en: {txt_path}")

    if measure_unet_cost:
        number_of_real_case_samples = len(y_test_tensor)
        number_of_forward_batches = len(test_loader)
        print("=" * 64)
        print("UNET REAL-CASE COMPUTATIONAL COST")
        print("=" * 64)
        print(f"Samples: {number_of_real_case_samples}")
        print(f"Batch size: {test_loader.batch_size}")
        print(f"Number of forward batches: {number_of_forward_batches}")
        print(f"UNet inference time: {inference_time:.6f} s")
        print(f"Mean inference time per sample: {inference_time / number_of_real_case_samples:.6f} s")
        print(f"Baseline GPU memory allocated: {baseline_memory / (1024 ** 3):.3f} GB")
        print(f"Peak GPU memory allocated: {peak_memory_allocated / (1024 ** 3):.3f} GB")
        print(f"Additional peak GPU memory: {additional_peak_memory / (1024 ** 3):.3f} GB")
        print(f"Peak GPU memory reserved: {peak_memory_reserved / (1024 ** 3):.3f} GB")
        print("=" * 64)

    model_metrics = (loss_sum_model, sum_sq_err_model, sum_abs_err_model, float(count_total_model),
                     sum_sq_err_masked_model, sum_abs_err_masked_model, float(count_masked_model),
                     vol_rel_error_sum_model, float(valid_vol_count_model),
                     float(TP_model), float(FP_model), float(FN_model))

    subgrid_metrics = (sum_sq_err_subgrid, sum_abs_err_subgrid, float(count_total_model),
                       sum_sq_err_masked_subgrid, sum_abs_err_masked_subgrid, float(count_masked_subgrid),
                       vol_rel_error_sum_subgrid, float(valid_vol_count_subgrid),
                       float(TP_subgrid), float(FP_subgrid), float(FN_subgrid))

    bicubic_metrics = (sum_sq_err_bicubic, sum_abs_err_bicubic, float(count_total_model),
                       sum_sq_err_masked_bicubic, sum_abs_err_masked_bicubic, float(count_masked_bicubic),
                       vol_rel_error_sum_bicubic, float(valid_vol_count_bicubic),
                       float(TP_bicubic), float(FP_bicubic), float(FN_bicubic))

    return model_metrics, subgrid_metrics, bicubic_metrics

def compute_metrics(vec, *, has_loss: bool, n_batches: float, threshold: float):
    """
    Convierte los acumuladores de ``evaluate_model`` en métricas promedio.

    Args:
        vec (torch.Tensor): Acumuladores; si ``has_loss`` es verdadero,
            comienza con suma de pérdidas y contiene 12 valores. En otro caso
            contiene 11 valores.
        has_loss (bool): Indica si el vector incluye la suma de pérdidas U-Net.
        n_batches (float): Número de lotes para promediar esa pérdida.
        threshold (float): Valor incluido en las etiquetas de HIT, FAR y CSI.
            La clasificación húmedo/seco y los recuentos TP, FP y FN ya se
            calculan en ``evaluate_model``.

    Returns:
        dict: MSE, MAE, MSE/MAE en celdas húmedas, error relativo de volumen
        porcentual y HIT/FAR/CSI porcentuales. Si ``has_loss`` es verdadero,
        incluye también la pérdida original promedio.
    """
    vals = vec.tolist()
    if has_loss:
        (loss_sum, sse, sae, n_total,
         sse_m, sae_m, n_m,
         vrel_sum, vrel_n,
         TP, FP, FN) = vals
    else:
        (sse, sae, n_total,
         sse_m, sae_m, n_m,
         vrel_sum, vrel_n,
         TP, FP, FN) = vals
        loss_sum = None

    n_total = max(1.0, float(n_total))
    n_m = max(1.0, float(n_m))
    vrel_n = max(1.0, float(vrel_n))

    out = {
        "MSE": sse / n_total,
        "MAE": sae / n_total,
        "Masked MSE": sse_m / n_m,
        "Masked MAE": sae_m / n_m,
        "Volume Rel Err (%)": (vrel_sum / vrel_n) * 100.0,
    }

    if has_loss:
        out["Diagnostic Loss (Original Model Loss)"] = loss_sum / max(1.0, n_batches)

    denom_far = TP + FP
    denom_hit = TP + FN
    denom_csi = TP + FP + FN
    out[f"HIT (%) @ {threshold}"] = (TP / denom_hit) * 100.0 if denom_hit > 0 else 0.0
    out[f"FAR (%) @ {threshold}"] = (FP / denom_far) * 100.0 if denom_far > 0 else 0.0
    out[f"CSI (%) @ {threshold}"] = (TP / denom_csi) * 100.0 if denom_csi > 0 else 0.0
    return out

def print_comparison_table(summary, threshold, title="Global Test Results"):
    """Imprime una tabla de comparación a partir de diccionarios de métricas.

    Args:
        summary (dict): Mapa de nombres de modelos a sus métricas.
        threshold (float): Umbral mostrado para HIT, FAR y CSI.
        title (str): Título de la tabla.

    Returns:
        None.
    """
    cols = list(summary.keys())
    header = f"{'Metric':<20} | " + " | ".join(f"{c:^12}" for c in cols)
    line = "-" * len(header)

    def row(name, fmt="{:12.6f}"):
        vals = []
        for c in cols:
            v = summary[c].get(name, None)
            if v is None:
                vals.append(f"{'N/A':^12}")
            else:
                vals.append(fmt.format(v))
        return f"{name:<20} | " + " | ".join(vals)

    print("\n" + "=" * len(header))
    print(" " * max(0, (len(header) - len(title)) // 2) + title)
    print("=" * len(header))
    print(header)
    print(line)
    print(row("Diagnostic Loss (Original Model Loss)"))
    print(row("MSE"))
    print(row("MAE"))
    print(row("Masked MSE"))
    print(row("Masked MAE"))
    print(row("Volume Rel Err (%)", fmt="{:12.2f}"))
    print(line)
    print(f"Metrics for threshold {threshold}:")
    print(row(f"HIT (%) @ {threshold}", fmt="{:12.2f}"))
    print(row(f"FAR (%) @ {threshold}", fmt="{:12.2f}"))
    print(row(f"CSI (%) @ {threshold}", fmt="{:12.2f}"))
    print("=" * len(header) + "\n")
