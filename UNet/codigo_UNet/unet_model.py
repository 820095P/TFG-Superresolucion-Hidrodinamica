import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.distributed as dist
import numpy as np
import random
import matplotlib.pyplot as plt
import math
import os
import time
import pickle

# ================================================================
# ===== REESCALADO Y UNIÓN DE TENSORES =====
# ================================================================
class ResizeWithBicubic(nn.Module):
    """Reescala tensores NHWC mediante interpolación bicúbica y limita valores negativos.

    Args:
        target_height (int): Altura espacial de salida.
        target_width (int): Anchura espacial de salida.
    """

    def __init__(self, target_height, target_width):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def forward(self, inputs):
        """Interpola la entrada NHWC y devuelve otro tensor NHWC.

        Args:
            inputs (torch.Tensor): Tensor de forma ``(N, H, W, C)``.

        Returns:
            torch.Tensor: Tensor de forma ``(N, target_height, target_width, C)``.
        """
        inputs = inputs.permute(0, 3, 1, 2) # Convertimos a N C H W para que lo entienda PyTorch
        out = F.interpolate(inputs, size=(self.target_height, self.target_width), mode='bicubic', align_corners=False)
        out = torch.clamp(out, min=0.0) #! Aseguramos que no haya valores negativos (es necesario porque bicubic puede generar negativos aunque no haya en la entrada)
        out = out.permute(0, 2, 3, 1) # Convertimos de nuevo a N H W C para ser consistentes con nuestro formato
        return out

class ResizeWithClassicalSubGrid(nn.Module):
    """
    Distribuye la profundidad gruesa sobre el MDT fino mediante llenado por niveles.

    La entrada y la salida usan formato NHWC. El primer canal del MDT es la
    elevación empleada para resolver el nivel de agua; se exige un único canal
    para ambas entradas al calcular cada bloque.

    Args:
        target_height (int): Altura de referencia almacenada por el módulo;
            la forma de salida se deriva de ``fine_dem`` en ``forward``.
        target_width (int): Anchura de referencia almacenada por el módulo;
            la forma de salida se deriva de ``fine_dem`` en ``forward``.
    """
    def __init__(self, target_height, target_width):
        super().__init__()
        self.target_height = target_height
        self.target_width = target_width

    def _forward_single(self, coarse_depth, fine_dem):
        """
        Aplica el algoritmo a cada celda gruesa y recorta el padding replicado.

        Args:
            coarse_depth (torch.Tensor): Profundidades NHWC, con un canal.
            fine_dem (torch.Tensor): MDT NHWC, con un canal y dimensiones
                espaciales potencialmente no divisibles por las gruesas.

        Returns:
            torch.Tensor: Profundidades finas NHWC con la forma espacial de
            ``fine_dem``.

        Raises:
            AssertionError: Si los lotes o el número de canales no coinciden
                con los requisitos del algoritmo.
        """
        B_fine, H_f_target, W_f_target, C_fine = fine_dem.shape
        B_coarse, H_c, W_c, C_coarse = coarse_depth.shape
        assert C_fine == 1 and C_coarse == 1
        assert B_coarse == B_fine 
        scale_h = math.ceil(H_f_target / H_c)
        scale_w = math.ceil(W_f_target / W_c)
        H_f_needed = H_c * scale_h 
        W_f_needed = W_c * scale_w  
        pad_h = H_f_needed - H_f_target
        pad_w = W_f_needed - W_f_target
        if pad_h > 0 or pad_w > 0:
            # F.pad orden: (left, right, top, bottom)
            fine_dem_padded = F.pad(fine_dem.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode='replicate').permute(0, 2, 3, 1)
        else:
            fine_dem_padded = fine_dem

        N_sq = float(scale_h * scale_w)

        coarse_depth_nchw = coarse_depth.permute(0, 3, 1, 2)
        fine_dem_nchw = fine_dem_padded.permute(0, 3, 1, 2)
        
        coarse_depth_flat = coarse_depth_nchw.squeeze(1)
        V_target_flat = coarse_depth_flat * N_sq

        fine_dem_unfolded = fine_dem_nchw.unfold(2, scale_h, scale_h).unfold(3, scale_w, scale_w)
        z_blocks = fine_dem_unfolded.permute(0, 2, 3, 1, 4, 5).reshape(B_coarse, H_c, W_c, -1)

        # Solver de Llenado
        sorted_z, _ = torch.sort(z_blocks, dim=-1)
        z_diffs = sorted_z[..., 1:] - sorted_z[..., :-1]
        multipliers = torch.arange(1, N_sq, device=z_blocks.device, dtype=z_blocks.dtype)
        incremental_volumes = z_diffs * multipliers
        cumulative_volumes = torch.cumsum(incremental_volumes, dim=-1)
        cumulative_volumes = torch.cat([torch.zeros_like(V_target_flat.unsqueeze(-1)), cumulative_volumes], dim=-1)
        k = torch.sum(V_target_flat.unsqueeze(-1) > cumulative_volumes, dim=-1).clamp(min=1)
        k_idx = (k - 1).unsqueeze(-1)
        base_wse = torch.gather(sorted_z, -1, k_idx).squeeze(-1)
        volume_at_base = torch.gather(cumulative_volumes, -1, k_idx).squeeze(-1)
        remaining_volume = V_target_flat - volume_at_base
        additional_height = remaining_volume / k.float()
        final_wse = base_wse + additional_height

        # Calcular Salida 
        final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
        final_depths_unfolded = final_depths_blocks.view(B_coarse, H_c, W_c, scale_h, scale_w)
        out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B_fine, 1, H_f_needed, W_f_needed)
        out = out_nchw.permute(0, 2, 3, 1)
        if pad_h > 0 or pad_w > 0: # Recortar al tamaño target
            out = out[:, :H_f_target, :W_f_target, :]
        
        return out

    def forward(self, coarse_depth, fine_dem, group_size_rows, group_size_cols):
        """
        Aplica subgrid por celda o agrupando celdas gruesas rectangulares.

        Args:
            coarse_depth (torch.Tensor): Profundidades de forma
                ``(N, Hc, Wc, 1)``.
            fine_dem (torch.Tensor): Elevaciones del MDT de forma
                ``(N, Hf, Wf, 1)``.
            group_size_rows (int): Filas gruesas por grupo.
            group_size_cols (int): Columnas gruesas por grupo.

        Returns:
            torch.Tensor: Profundidades finas ``(N, Hf, Wf, 1)``. Si las
            dimensiones finas no son múltiplos de las gruesas, usa el cálculo
            individual con padding replicado.
        """
        H_c, W_c = coarse_depth.shape[1], coarse_depth.shape[2]
        H_f, W_f = fine_dem.shape[1], fine_dem.shape[2]
        
        # Si la división no es exacta (o el usuario pide M=1), forzamos el método _forward_single que está listo para padding
        if (H_f % H_c != 0) or (W_f % W_c != 0) or (group_size_rows == 1 and group_size_cols == 1):
            return self._forward_single(coarse_depth, fine_dem)

        # --- 1. Configuración y Separación del Dominio ---
        B, H_f, W_f, _ = fine_dem.shape
        _, H_c, W_c, _ = coarse_depth.shape
        scale_h = H_f // H_c
        scale_w = W_f // W_c
        
        # Calcular dimensiones del bloque principal
        H_c_main = (H_c // group_size_rows) * group_size_rows
        W_c_main = (W_c // group_size_cols) * group_size_cols
        H_f_main = H_c_main * scale_h
        W_f_main = W_c_main * scale_w
        
        final_output = torch.zeros_like(fine_dem)
        
        # --- 2. Procesar el Bloque Principal Agrupado ---
        if H_c_main > 0 and W_c_main > 0:
            coarse_main = coarse_depth[:, :H_c_main, :W_c_main, :]
            fine_main = fine_dem[:, :H_f_main, :W_f_main, :]
            
            coarse_main_nchw = coarse_main.permute(0, 3, 1, 2)
            fine_main_nchw = fine_main.permute(0, 3, 1, 2)

            # A. AGREGAR ENTRADAS - promedio en bloques rectangulares
            avg_coarse_depth = F.avg_pool2d(
                coarse_main_nchw, 
                kernel_size=(group_size_rows, group_size_cols), 
                stride=(group_size_rows, group_size_cols)
            )
            
            H_g, W_g = avg_coarse_depth.shape[2], avg_coarse_depth.shape[3]
            group_scale_h = group_size_rows * scale_h
            group_scale_w = group_size_cols * scale_w
            N_sq_grouped = float(group_scale_h * group_scale_w)

            V_target_flat = avg_coarse_depth.squeeze(1) * N_sq_grouped
            
            # Desplegar el DEM fino en super-bloques rectangulares
            fine_dem_unfolded = fine_main_nchw.unfold(2, group_scale_h, group_scale_h).unfold(3, group_scale_w, group_scale_w)
            z_blocks = fine_dem_unfolded.permute(0, 2, 3, 1, 4, 5).reshape(B, H_g, W_g, -1)

            # B. APLICAR EL SOLVER DE LLENADO A LOS BLOQUES AGRUPADOS
            sorted_z, _ = torch.sort(z_blocks, dim=-1)
            z_diffs = sorted_z[..., 1:] - sorted_z[..., :-1]
            multipliers = torch.arange(1, N_sq_grouped, device=z_blocks.device, dtype=z_blocks.dtype)
            incremental_volumes = z_diffs * multipliers
            cumulative_volumes = torch.cumsum(incremental_volumes, dim=-1)
            cumulative_volumes = torch.cat([torch.zeros_like(V_target_flat.unsqueeze(-1)), cumulative_volumes], dim=-1)
            k = torch.sum(V_target_flat.unsqueeze(-1) > cumulative_volumes, dim=-1).clamp(min=1)
            k_idx = (k - 1).unsqueeze(-1)
            base_wse = torch.gather(sorted_z, -1, k_idx).squeeze(-1)
            volume_at_base = torch.gather(cumulative_volumes, -1, k_idx).squeeze(-1)
            remaining_volume = V_target_flat - volume_at_base
            additional_height = remaining_volume / k.float()
            final_wse = base_wse + additional_height

            # C. CALCULAR Y REFORMAR SALIDA
            final_depths_blocks = torch.clamp(final_wse.unsqueeze(-1) - z_blocks, min=0)
            final_depths_unfolded = final_depths_blocks.view(B, H_g, W_g, group_scale_h, group_scale_w)
            out_nchw = final_depths_unfolded.permute(0, 1, 3, 2, 4).contiguous().view(B, 1, H_f_main, W_f_main)
            
            final_output[:, :H_f_main, :W_f_main, :] = out_nchw.permute(0, 2, 3, 1)

        # --- 3. Procesar los Remanentes (si existen) ---
        rem_H = H_c - H_c_main
        rem_W = W_c - W_c_main

        # Remanentes en el eje W (columnas derechas)
        if rem_W > 0:
            coarse_rem_W = coarse_depth[:, :H_c_main, W_c_main:, :]
            fine_rem_W = fine_dem[:, :H_f_main, W_f_main:, :]
            if coarse_rem_W.numel() > 0:
                # Para remanentes en W, usar group_size_rows x 1 (mantener agrupamiento en filas)
                # rem_output_W = self.forward(coarse_rem_W, fine_rem_W, group_size_rows, 1) #! otra vertiente de pensamiento
                rem_output_W = self.forward(coarse_rem_W, fine_rem_W, group_size_rows, rem_W) # corregido, más parecido a conservar la lógica de tamaños de bloques
                final_output[:, :H_f_main, W_f_main:, :] = rem_output_W

        # Remanentes en el eje H (filas inferiores)
        if rem_H > 0:
            coarse_rem_H = coarse_depth[:, H_c_main:, :W_c_main, :]  # Solo tomar hasta W_c_main para no solaparse
            fine_rem_H = fine_dem[:, H_f_main:, :W_f_main, :]
            if coarse_rem_H.numel() > 0:
                # Para remanentes en H, usar 1 x group_size_cols (mantener agrupamiento en columnas)
                # rem_output_H = self.forward(coarse_rem_H, fine_rem_H, 1, group_size_cols) #! otra vertiente de pensamiento
                rem_output_H = self.forward(coarse_rem_H, fine_rem_H, rem_H, group_size_cols) # corregido, más parecido a conservar la lógica de tamaños de bloques
                final_output[:, H_f_main:, :W_f_main, :] = rem_output_H

        # Esquina inferior derecha (remanentes en ambos ejes)
        if rem_H > 0 and rem_W > 0:
            coarse_rem_corner = coarse_depth[:, H_c_main:, W_c_main:, :]
            fine_rem_corner = fine_dem[:, H_f_main:, W_f_main:, :]
            if coarse_rem_corner.numel() > 0:
                # Para la esquina, usar el método single (1x1)
                # rem_output_corner = self._forward_single(coarse_rem_corner, fine_rem_corner) #! otra vertiente de pensamiento
                rem_output_corner = self.forward(coarse_rem_corner, fine_rem_corner, rem_H, rem_W) # corregido, más parecido a conservar la lógica de tamaños de bloques
                final_output[:, H_f_main:, W_f_main:, :] = rem_output_corner
                
        return final_output

class CropAndConcat(nn.Module):
    """
    Centra el recorte de ``x1`` para unirlo a ``x2`` por el eje de canales.

    Las entradas están en formato NCHW. El recorte solo se realiza cuando
    ``x1`` es mayor espacialmente; las dimensiones de lote y espacio deben
    coincidir al concatenar.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        """Alinea espacialmente los tensores y concatena sus canales.

        Args:
            x1 (torch.Tensor): Tensor NCHW que puede requerir recorte central.
            x2 (torch.Tensor): Tensor NCHW de referencia espacial.

        Returns:
            torch.Tensor: Concatenación NCHW con los canales de ``x1`` y ``x2``.
        """
        # Get sizes
        # x1: (N, C, H1, W1), x2: (N, C', H2, W2)
        x2_shape = x2.shape
        x1_shape = x1.shape

        # Calculate cropping
        height_diff = x1_shape[2] - x2_shape[2] # H1 - H2
        width_diff = x1_shape[3] - x2_shape[3]  # W1 - W2

        # Crop x1
        # PyTorch uses integer division for cropping indices
        crop_top = height_diff // 2
        crop_bottom = height_diff - crop_top # to handle odd differences
        crop_left = width_diff // 2
        crop_right = width_diff - crop_left

        # Slicing in PyTorch: tensor[N, C, H_start:H_end, W_start:W_end]
        # x1_cropped = x1[:, :, crop_top:x1_shape[2] - crop_bottom,
        #                      crop_left:x1_shape[3] - crop_right]

        # Use F.center_crop or manual slicing to achieve the center crop
        if height_diff > 0 or width_diff > 0:
            x1_cropped = x1[:, :, crop_top:crop_top + x2_shape[2],
                                 crop_left:crop_left + x2_shape[3]]
        else:
            x1_cropped = x1 # No cropping needed if x1 is smaller or equal

        # Concatenate along the channel dimension (axis=1 in PyTorch)
        return torch.cat([x1_cropped, x2], dim=1)

# ================================================================
# ===== INICIALIZACIÓN DE PESOS =====
# ================================================================
# def init_weights(m):
#     if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
#         # He Normal initialization
#         nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
#         if m.bias is not None:
#             nn.init.constant_(m.bias, 0)
#     elif isinstance(m, nn.BatchNorm2d):
#         nn.init.constant_(m.weight, 1)
#         nn.init.constant_(m.bias, 0)
        
def init_weights_relu(m):
    """Aplica inicialización Kaiming para capas seguidas de ReLU.

    Args:
        m (torch.nn.Module): Módulo convolucional que se inicializa si es
            ``Conv2d`` o ``ConvTranspose2d``.

    Returns:
        None: Modifica los pesos del módulo en el sitio.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

def init_weights_final_relu(m):  
    """Inicializa convoluciones de salida con sesgo positivo para ReLU.

    Args:
        m (torch.nn.Module): Módulo convolucional que se inicializa.

    Returns:
        None: Modifica los pesos y, si existe, el sesgo en el sitio.
    """
    if isinstance(m, nn.Conv2d):  
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')  
        if m.bias is not None:  
            nn.init.constant_(m.bias, 1.0)  # push outputs into ReLU's active region

def init_weights_leaky_relu(m, negative_slope=0.01):
    """Aplica inicialización Kaiming para convoluciones con LeakyReLU.

    Args:
        m (torch.nn.Module): Módulo convolucional que se inicializa si es
            ``Conv2d`` o ``ConvTranspose2d``.
        negative_slope (float): Pendiente negativa usada por LeakyReLU.

    Returns:
        None: Modifica los pesos del módulo en el sitio.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu', a=negative_slope)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# ================================================================
# ===== BLOQUES RESIDUALES Y VARIANTES U-NET =====
# ================================================================
class ResUnit(nn.Module):
    """
    Bloque residual con dos convoluciones y una proyección shortcut 1x1.

    La rama principal aplica BatchNorm, ReLU y convoluciones; la suma final
    alinea los canales mediante ``shortcut_conv`` y conserva el tamaño espacial.

    Args:
        C_in (int): Canales de entrada.
        C_out (int): Canales de salida de ambas ramas.
        name_prefix (str): Prefijo guardado para identificar el bloque.
    """
    def __init__(self, C_in, C_out, name_prefix='res_unit'):
        super().__init__()
        self.name_prefix = name_prefix

        self.shortcut_conv = nn.Conv2d(C_in, C_out, kernel_size=1, stride=1, padding=0)

        # First conv block
        self.bn1 = nn.BatchNorm2d(C_in) # BN before ReLU as per He initialization recommendation
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(C_in, C_out, kernel_size=3, stride=1, padding=1)

        # Second conv block
        self.bn2 = nn.BatchNorm2d(C_out)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(C_out, C_out, kernel_size=3, stride=1, padding=1)

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)

    def forward(self, x):
        """Procesa un tensor NCHW y devuelve la suma de las ramas residual y shortcut.

        Args:
            x (torch.Tensor): Entrada de forma ``(N, C_in, H, W)``.

        Returns:
            torch.Tensor: Salida de forma ``(N, C_out, H, W)``.
        """
        x_input = x # Save the input for the residual connection

        shortcut = self.shortcut_conv(x_input)

        # First conv block
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv1(x)

        # Second conv block
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.conv2(x)
                
        x = x + shortcut # Element-wise addition
        return x

# --- U-Net Model 3 niveles de profundidad ---
class UNetWithTopographicFeatures3(nn.Module):
    """U-Net de tres niveles; interpola la profundidad gruesa con bicúbica.

    Raises:
        ValueError: Si la activación de salida no está admitida.
    """
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features

        # Determine input channels for the first encoder block
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0)


        if 'leaky' in last_activation_function.lower():
            alpha = alpha_for_leaky_relu
            self.final_conv.apply(lambda m: init_weights_leaky_relu(m, negative_slope=alpha))
            self.output_activation = nn.LeakyReLU(negative_slope=alpha)
        elif 'relu' in last_activation_function.lower():
            self.final_conv.apply(init_weights_final_relu)
            self.output_activation = nn.ReLU()
        elif 'none' in last_activation_function.lower() or last_activation_function is None:
            self.output_activation = nn.Identity()
        elif 'sigmoid' in last_activation_function.lower():
            self.output_activation = nn.Sigmoid()
        elif 'tanh' in last_activation_function.lower():
            self.output_activation = nn.Tanh()
        elif 'softplus' in last_activation_function.lower():
            self.output_activation = nn.Softplus()
        else:
            raise ValueError(f"Unsupported activation function: {last_activation_function}")
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_input):
        """Procesa entradas NHWC y devuelve una predicción NHWC.

        Args:
            coarse_input (torch.Tensor): ``(N, Hc, Wc, Cc)``.
            fine_topographical_input (torch.Tensor): Topografía
                ``(N, Hf, Wf, C_topo)``.

        Returns:
            torch.Tensor: ``(N, Hout, Wout, output_channels)``.
        """
        # PyTorch needs (N, Cc, Hc, Wc)

        # Bicubic interpolation (ResizeWithBicubic)
        # target_height and target_width are derived from fine_topographical_input
        fine_grid_height = fine_topographical_input.shape[1]
        fine_grid_width = fine_topographical_input.shape[2]
        bicubic_resizer = ResizeWithBicubic(fine_grid_height, fine_grid_width).to(coarse_input.device)
        coarse_input_interpolated_nhwc = bicubic_resizer(coarse_input)

        coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
        fine_topographical_input_nchw = fine_topographical_input.permute(0, 3, 1, 2)

        # Concatenate main input and topographic features
        input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_input_nchw], dim=1)

        # ENCODER PATH
        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        # Bottleneck
        bottleneck = self.bottleneck(pool3)

        # DECODER PATH
        up3 = self.up3(bottleneck)
        up3 = F.interpolate(up3, size=enc_res3.shape[-2:], mode='bilinear', align_corners=False)
        merge3 = self.crop_concat3(enc_res3, up3)
        dec_res3 = self.dec_res3(merge3)
        up2 = self.up2(dec_res3)
        up2 = F.interpolate(up2, size=enc_res2.shape[-2:], mode='bilinear', align_corners=False)
        merge2 = self.crop_concat2(enc_res2, up2)
        dec_res2 = self.dec_res2(merge2)
        up1 = self.up1(dec_res2)
        up1 = F.interpolate(up1, size=enc_res1.shape[-2:], mode='bilinear', align_corners=False)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        # Final layers
        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Permute back to (N, H, W, C) if needed for consistency with original output
        # Or keep as (N, C, H, W) for further PyTorch processing
        output = output.permute(0, 2, 3, 1)  # Convert to (N, H, W, C) for output consistency
        return output


class UNetWithTopographicFeatures3_SG(nn.Module):
    """U-Net de tres niveles con interpolación hidrológica SubGrid.

    Raises:
        ValueError: Si la activación de salida no está admitida.
    """
    def __init__(self, last_activation_function, alpha_for_leaky_relu=0.01, coarse_input_channels=1, output_channels=1, fine_grid_topographic_features=None, group_size_rows=1, group_size_cols=1):
        super().__init__()
        self.coarse_input_channels = coarse_input_channels
        self.output_channels = output_channels
        self.fine_grid_topographic_features = fine_grid_topographic_features
        self.group_size_rows = group_size_rows
        self.group_size_cols = group_size_cols

        # Determine input channels for the first encoder block
        initial_input_channels = coarse_input_channels + fine_grid_topographic_features

        # Encoder Path
        # Level 1
        self.enc_res1 = ResUnit(initial_input_channels, 64, 'enc_res1')
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 2
        self.enc_res2 = ResUnit(64, 128, 'enc_res2')
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Level 3
        self.enc_res3 = ResUnit(128, 256, 'enc_res3')
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Bottleneck
        self.bottleneck = ResUnit(256, 512, 'bottleneck_res')

        # Decoder Path
        # Level 3 decoder
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2, padding=0)
        self.crop_concat3 = CropAndConcat()
        self.dec_res3 = ResUnit(256 + 256, 256, 'dec_res3') # Channels: up3 output + enc_res3 output

        # Level 2 decoder
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2, padding=0)
        self.crop_concat2 = CropAndConcat()
        self.dec_res2 = ResUnit(128 + 128, 128, 'dec_res2') # Channels: up2 output + enc_res2 output

        # Level 1 decoder
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0)
        self.crop_concat1 = CropAndConcat()
        self.dec_res1 = ResUnit(64 + 64, 64, 'dec_res1') # Channels: up1 output + enc_res1 output

        # Apply He initialization to all layers as they are followed by ReLU
        self.apply(init_weights_relu)
        
        # Final layers
        self.final_conv = nn.Conv2d(64, output_channels, kernel_size=1, stride=1, padding=0)


        if 'leaky' in last_activation_function.lower():
            alpha = alpha_for_leaky_relu
            self.final_conv.apply(lambda m: init_weights_leaky_relu(m, negative_slope=alpha))
            self.output_activation = nn.LeakyReLU(negative_slope=alpha)
        elif 'relu' in last_activation_function.lower():
            self.final_conv.apply(init_weights_final_relu)
            self.output_activation = nn.ReLU()
        elif 'none' in last_activation_function.lower() or last_activation_function is None:
            self.output_activation = nn.Identity()
        elif 'sigmoid' in last_activation_function.lower():
            self.output_activation = nn.Sigmoid()
        elif 'tanh' in last_activation_function.lower():
            self.output_activation = nn.Tanh()
        elif 'softplus' in last_activation_function.lower():
            self.output_activation = nn.Softplus()
        else:
            raise ValueError(f"Unsupported activation function for last layer of the UNet: {last_activation_function}")
            
        # self.output_activation = nn.SiLU()
        # self.output_activation = nn.GELU()
        # self.apply(init_weights_relu) # descomment if RELU
        # self.output_activation = nn.ReLU(inplace=True) # descomment if RELU

        

    def forward(self, coarse_input, fine_topographical_inputs):
        """Procesa entradas NHWC y devuelve una predicción NHWC.

        Args:
            coarse_input (torch.Tensor): ``(N, Hc, Wc, Cc)``.
            fine_topographical_inputs (torch.Tensor): Topografía
                ``(N, Hf, Wf, C_topo)``.

        Returns:
            torch.Tensor: Predicción ``(N, Hout, Wout, output_channels)``.

        SubGrid usa el primer canal topográfico como MDT; todos los canales
        topográficos se concatenan después a la entrada de la red.
        """
        # PyTorch needs (N, Cc, Hc, Wc)

        # SubGrid algorithm (ResizeWithClassicalSubGrid)
        # target_height and target_width are derived from fine_topographical_inputs
        fine_grid_height = fine_topographical_inputs.shape[1]
        fine_grid_width = fine_topographical_inputs.shape[2]
        subgrid_resizer = ResizeWithClassicalSubGrid(fine_grid_height, fine_grid_width).to(coarse_input.device)
        coarse_input_interpolated_nhwc = subgrid_resizer(coarse_input, fine_topographical_inputs[:,:,:,:1], group_size_rows=self.group_size_rows, group_size_cols=self.group_size_cols)  # Only DEM (first) channel is needed for subgrid

        coarse_input_interpolated_nchw = coarse_input_interpolated_nhwc.permute(0, 3, 1, 2)
        fine_topographical_inputs_nchw = fine_topographical_inputs.permute(0, 3, 1, 2)

        # Concatenate main input and topographic features
        input_concatenated = torch.cat([coarse_input_interpolated_nchw, fine_topographical_inputs_nchw], dim=1)

        # ENCODER PATH
        enc_res1 = self.enc_res1(input_concatenated)
        pool1 = self.pool1(enc_res1)
        enc_res2 = self.enc_res2(pool1)
        pool2 = self.pool2(enc_res2)
        enc_res3 = self.enc_res3(pool2)
        pool3 = self.pool3(enc_res3)

        # Bottleneck
        bottleneck = self.bottleneck(pool3)

        # DECODER PATH
        up3 = self.up3(bottleneck)
        up3 = F.interpolate(up3, size=enc_res3.shape[-2:], mode='bilinear', align_corners=False)
        merge3 = self.crop_concat3(enc_res3, up3)

        dec_res3 = self.dec_res3(merge3)

        up2 = self.up2(dec_res3)
        up2 = F.interpolate(up2, size=enc_res2.shape[-2:], mode='bilinear', align_corners=False)
        merge2 = self.crop_concat2(enc_res2, up2)

        dec_res2 = self.dec_res2(merge2)

        up1 = self.up1(dec_res2)
        up1 = F.interpolate(up1, size=enc_res1.shape[-2:], mode='bilinear', align_corners=False)
        merge1 = self.crop_concat1(enc_res1, up1)
        dec_res1 = self.dec_res1(merge1)

        # Final layers
        output = self.final_conv(dec_res1)
        output = self.output_activation(output)

        # Permute back to (N, H, W, C) if needed for consistency with original output
        # Or keep as (N, C, H, W) for further PyTorch processing
        output = output.permute(0, 2, 3, 1)  # Convert to (N, H, W, C) for output consistency
        return output

# ================================================================
# ===== FUNCIONES DE PÉRDIDA =====
# ================================================================

class MAESoftCSILoss(nn.Module):
    """Combina MAE con ``alpha_softcsi * (1 - SoftCSI)``.

    El umbral se aplica directamente a los valores recibidos y es el centro
    de la transición sigmoide húmedo/seco, no un umbral binario duro.
    """
    def __init__(self, alpha_softcsi=1.0, threshold=1e-3, eps=1e-6, smooth_factor=1e-2):
        """
        Inicializa la pérdida combinada MAE y SoftCSI.

        Args:
            alpha_softcsi (float): Peso del término ``1 - SoftCSI``.
            threshold (float): Centro de la transición sigmoide húmedo/seco.
            eps (float): Estabilizador del denominador de SoftCSI.
            smooth_factor (float): Escala de suavizado alrededor del umbral.
        """
        super(MAESoftCSILoss, self).__init__()
        self.alpha_softcsi = alpha_softcsi
        self.threshold = threshold
        self.eps = eps
        self.smooth_factor = smooth_factor

    def forward(self, y_pred, y_true):
        """Calcula MAE más el término SoftCSI; requiere formas iguales.

        Args:
            y_pred (torch.Tensor): Predicciones.
            y_true (torch.Tensor): Valores de referencia.

        Returns:
            torch.Tensor: Pérdida combinada escalar.

        Raises:
            ValueError: Si las formas de predicción y referencia difieren.
        """
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shapes no coinciden al calcular la Loss: pred={y_pred.shape}, true={y_true.shape}")

        # --- MAE ---
        mae_loss = torch.mean(torch.abs(y_pred - y_true))

        # --- SoftCSI ---
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)

        wet_true = torch.sigmoid((y_true_flat - self.threshold) / self.smooth_factor)
        wet_pred = torch.sigmoid((y_pred_flat - self.threshold) / self.smooth_factor)

        intersection = torch.sum(wet_true * wet_pred)
        union = torch.sum(wet_true) + torch.sum(wet_pred) - intersection

        soft_csi = intersection / (union + self.eps)
        softcsi_loss = 1.0 - soft_csi

        # --- Total ---
        total_loss = mae_loss + self.alpha_softcsi * softcsi_loss
        return total_loss

# ================================================================
# ===== SEMILLAS =====
# ================================================================
def set_seed(seed):
    """Fija semillas y activa las opciones deterministas de PyTorch/cuDNN.

    Args:
        seed (int): Semilla para Python, NumPy y PyTorch.

    Returns:
        None: Actualiza el estado aleatorio global y la configuración del
        proceso.
    """
    random.seed(seed) # Python
    np.random.seed(seed) # Numpy
    torch.manual_seed(seed) # PyTorch CPU
    torch.cuda.manual_seed(seed) # PyTorch GPU
    torch.cuda.manual_seed_all(seed)  # PyTorch multi-GPU
    torch.backends.cudnn.deterministic = True # cuDNN deterministic ops
    torch.backends.cudnn.benchmark = False # # si True, hace que cuDNN busque automáticamente la implementación más rápida para las convoluciones, pero esas elecciones no son deterministas
    torch.use_deterministic_algorithms(True) # Force PyTorch to use deterministic algorithms
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # Needed for deterministic cublas (optional)

def seed_worker(worker_id):
    """Inicializa las semillas de Python y NumPy en un worker del DataLoader.

    Args:
        worker_id (int): Identificador del worker; PyTorch determina la semilla
            inicial a partir de él.

    Returns:
        None.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ================================================================
# ===== ENTRENAMIENTO E HISTORIAL =====
# ================================================================
def train_model(
    model, optimizer, criterion, 
    X_train, y_train, X_val, y_val, 
    total_pixels_to_crop_on_each_dim,
    error_threshold=0.001,
    clip_value_min=None, clip_value_max=None,
    log1p_exp1m_transform=False,
    epochs=50, batch_size=32, early_stopping_patience=10,
    model_save_path='best_unet_model_pytorch.pth',
    device='cpu',
    y_min=None, y_max=None,
    MASK_FINE_MAP_TO_THRESHOLD=False,
    world_size=1, rank=0, SEED=42
):
    """
    Entrena la U-Net con reducción de tasa de aprendizaje y early stopping.

    ``X_train`` y ``X_val`` contienen los tensores grueso y topográfico en
    formato NHWC; ``y_train`` y ``y_val`` son los objetivos finos NHWC. Los
    objetivos se recortan al tamaño de salida del modelo antes de calcular la
    pérdida.

    Args:
        model: Modelo que recibe ``(coarse, topo)`` y devuelve predicciones NHWC.
        optimizer: Optimizador de PyTorch.
        criterion: Función de pérdida.
        X_train (tuple): Tensores de entrada grueso y topográfico de entrenamiento.
        y_train (torch.Tensor): Objetivos finos de entrenamiento.
        X_val (tuple): Tensores de entrada grueso y topográfico de validación.
        y_val (torch.Tensor): Objetivos finos de validación.
        total_pixels_to_crop_on_each_dim (int): Parámetro conservado por
            compatibilidad; no se consulta en la implementación actual.
        error_threshold (float): Umbral para activar el enmascarado opcional.
        clip_value_min (float | None): Límite inferior para la validación
            desnormalizada.
        clip_value_max (float | None): Límite superior para la validación
            desnormalizada.
        log1p_exp1m_transform (bool): Si se aplica la transformación inversa
            ``expm1`` en validación.
        epochs (int): Número máximo de épocas.
        batch_size (int): Tamaño de lote.
        early_stopping_patience (int): Épocas sin mejora antes de detenerse.
        model_save_path (str): Ruta donde se guarda el ``state_dict`` del
            modelo cuando mejora la pérdida de validación.
        device: Dispositivo de entrenamiento.
        y_min, y_max: Extremos de normalización del objetivo; también se
            requieren si se activa ``MASK_FINE_MAP_TO_THRESHOLD``.
        MASK_FINE_MAP_TO_THRESHOLD (bool): Pone a cero valores de entrenamiento
            por debajo del umbral convertido al espacio normalizado.
        world_size (int): Número de procesos que sincronizan las métricas.
        rank (int): Rango del proceso; solo el rango 0 escribe el checkpoint.
        SEED (int): Semilla del generador de lotes.

    Returns:
        dict: Historial con ``loss_sync``, ``val_loss_sync``,
        ``val_denorm_mae_sync`` y ``lr``.

    Raises:
        AssertionError: Si se solicita el enmascarado sin proporcionar
            ``y_min`` y ``y_max``.
    """
    # Mantener los datos en CPU; moveremos cada batch individualmente al device
    X_train_coarse_tensor = X_train[0].cpu()
    X_train_topo_tensor = X_train[1].cpu()
    y_train_tensor = y_train.cpu()
    X_val_coarse_tensor = X_val[0].cpu()
    X_val_topo_tensor = X_val[1].cpu()
    y_val_tensor = y_val.cpu()

    if y_min is not None and y_max is not None:
        y_min = y_min.to(y_train_tensor.device)
        y_max = y_max.to(y_train_tensor.device)

    if MASK_FINE_MAP_TO_THRESHOLD:
        assert y_min is not None and y_max is not None, "Se requiere y_min y y_max para aplicar el umbral en datos normalizados."
        norm_threshold = (error_threshold - y_min) / (y_max - y_min + 1e-8) # convertimos el error_threshold al espacio normalizado
        y_train_tensor = torch.where(y_train_tensor < norm_threshold, torch.tensor(0.0, dtype=y_train_tensor.dtype), y_train_tensor)

    g = torch.Generator()
    g.manual_seed(SEED)

    # Crear Datasets y DataLoaders
    train_dataset = torch.utils.data.TensorDataset(X_train_coarse_tensor, X_train_topo_tensor, y_train_tensor)
    # train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) #! no lo usamos porque dividimos datos en el main
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g, persistent_workers=True, prefetch_factor=2)

    val_dataset = torch.utils.data.TensorDataset(X_val_coarse_tensor, X_val_topo_tensor, y_val_tensor)
    # val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False) #! no lo usamos porque dividimos datos en el main
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=g, persistent_workers=True, prefetch_factor=2)
    
    # Para monitorizar y ver evolución de las métricas
    best_val_loss = torch.tensor(float('inf')).to(device)
    patience_counter = torch.tensor(0).to(device)
    history = {
        'loss_sync': [], 'val_loss_sync': [],
        # 'mse_sync': [], 'val_mse_sync': [],
        # 'mae_sync': [], 'val_mae_sync': [],
        # 'val_denorm_loss_sync': [],
        # 'val_denorm_mse_sync': [],
        'val_denorm_mae_sync': [],
        'lr': []
    }

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.75, patience=5, min_lr=1e-10)

    start_time = time.time()
    if rank == 0:
        print("🚀 Starting training...")
        print(f"📊 Training data (rank {rank}): {len(train_dataset)} samples")
        print(f"📊 Validation data (rank {rank}): {len(val_dataset)} samples")
        print(f"⚙️  Batch size: {batch_size}")
        print(f"🔄 Max epochs: {epochs}")
        print(f"📉 Initial learning rate: {optimizer.param_groups[0]['lr']:.9f}")
        print(f"Using device (rank {rank}): {device}")
        print("-" * 50)

    for epoch in range(epochs):

        model.train() #! training
        running_loss = 0.0
        # running_mse = 0.0
        # running_mae = 0.0

        for batch_idx, (coarse_batch, topo_batch, fine_batch) in enumerate(train_loader):
            coarse_batch = coarse_batch.to(device, non_blocking=True)
            topo_batch = topo_batch.to(device, non_blocking=True)
            fine_batch = fine_batch.to(device, non_blocking=True)
    
            optimizer.zero_grad()
            outputs = model(coarse_batch, topo_batch)

            # Crop the target to match output dimensions when the size difference is odd.
            H_pred, W_pred = outputs.shape[1:3]
            H_true_y, W_true_y = fine_batch.shape[1:3]
            crop_h_y = (H_true_y - H_pred) // 2
            crop_w_y = (W_true_y - W_pred) // 2
            fine_batch = fine_batch[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]

            # Normalized metrics (for training it is enough, we do not care about denormalized ones until validation)
            loss = criterion(outputs, fine_batch)
            # mse_batch = F.mse_loss(outputs, fine_batch)
            # mae_batch = F.l1_loss(outputs, fine_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) #! we clip the gradient to avoid it from exploding
            optimizer.step()

            running_loss += loss.item()
            # running_mse += mse_batch
            # running_mae += mae_batch

        avg_train_loss = running_loss / len(train_loader)
        # avg_train_mse = running_mse / len(train_loader)
        # avg_train_mae = running_mae / len(train_loader)

        model.eval() #! validation

        val_running_loss = 0.0
        val_running_denorm_loss = 0.0
        # val_running_denorm_mse = 0.0
        val_running_denorm_mae = 0.0

        with torch.no_grad():
            for batch_idx, (coarse_batch_val, topo_batch_val, fine_batch_val) in enumerate(val_loader):
                coarse_batch_val = coarse_batch_val.to(device, non_blocking=True)
                topo_batch_val = topo_batch_val.to(device, non_blocking=True)
                fine_batch_val = fine_batch_val.to(device, non_blocking=True)

                val_outputs = model(coarse_batch_val, topo_batch_val)

                # Crop the target to match output dimensions when the size difference is odd.
                H_pred, W_pred = val_outputs.shape[1:3]
                H_true_y, W_true_y = fine_batch_val.shape[1:3]
                crop_h_y = (H_true_y - H_pred) // 2
                crop_w_y = (W_true_y - W_pred) // 2
                fine_batch_val = fine_batch_val[:, crop_h_y:H_true_y - crop_h_y, crop_w_y:W_true_y - crop_w_y, :]

                val_loss = criterion(val_outputs, fine_batch_val)

                # Denormalized metrics, and inverse transform to original scale and clip negatives to zero (optional)
                val_outputs_denorm = val_outputs
                fine_batch_val_denorm = fine_batch_val
                if y_min is not None and y_max is not None:
                    y_min = y_min.to(val_outputs.device)
                    y_max = y_max.to(val_outputs.device)
                    val_outputs_denorm = val_outputs * (y_max - y_min + 1e-8) + y_min
                    fine_batch_val_denorm = fine_batch_val * (y_max - y_min + 1e-8) + y_min

                if log1p_exp1m_transform:
                    val_outputs_denorm = torch.expm1(val_outputs_denorm)
                    fine_batch_val_denorm = torch.expm1(fine_batch_val_denorm)

                if clip_value_min is not None:
                    val_outputs_denorm = torch.clamp(val_outputs_denorm, min=clip_value_min)
                if clip_value_max is not None:
                    val_outputs_denorm = torch.clamp(val_outputs_denorm, max=clip_value_max)

                val_denorm_loss = criterion(val_outputs_denorm, fine_batch_val_denorm)
                # val_denorm_mse = F.mse_loss(val_outputs_denorm, fine_batch_val_denorm).item()
                val_denorm_mae = F.l1_loss(val_outputs_denorm, fine_batch_val_denorm).item()

                val_running_loss += val_loss.item()
                val_running_denorm_loss += val_denorm_loss.item()
                # val_running_denorm_mse += val_denorm_mse
                val_running_denorm_mae += val_denorm_mae
                

        avg_val_loss = val_running_loss / len(val_loader)
        avg_val_denorm_loss = val_running_denorm_loss / len(val_loader)
        # avg_val_denorm_mse = val_running_denorm_mse / len(val_loader)
        avg_val_denorm_mae = val_running_denorm_mae / len(val_loader)

        #! === SINCRONIZAR entre todos los ranks ===
        # Train
        avg_train_loss_tensor = torch.tensor(avg_train_loss).to(device)
        dist.all_reduce(avg_train_loss_tensor, op=dist.ReduceOp.SUM)
        avg_train_loss_sync = avg_train_loss_tensor.item() / world_size

        # avg_train_denorm_mae_tensor = torch.tensor(avg_train_denorm_mae).to(device)
        # dist.all_reduce(avg_train_denorm_mae_tensor, op=dist.ReduceOp.SUM)
        # avg_train_denorm_mae_sync = avg_train_denorm_mae_tensor.item() / world_size

        # avg_train_denorm_mse_tensor = torch.tensor(avg_train_denorm_mse).to(device)
        # dist.all_reduce(avg_train_denorm_mse_tensor, op=dist.ReduceOp.SUM)
        # avg_train_denorm_mse_sync = avg_train_denorm_mse_tensor.item() / world_size

        # Validation
        avg_val_loss_tensor = torch.tensor(avg_val_loss).to(device)
        dist.all_reduce(avg_val_loss_tensor, op=dist.ReduceOp.SUM)
        avg_val_loss_sync = avg_val_loss_tensor.item() / world_size

        avg_val_denorm_mae_tensor = torch.tensor(avg_val_denorm_mae).to(device)
        dist.all_reduce(avg_val_denorm_mae_tensor, op=dist.ReduceOp.SUM)
        avg_val_denorm_mae_sync = avg_val_denorm_mae_tensor.item() / world_size

        # avg_val_denorm_mse_tensor = torch.tensor(avg_val_denorm_mse).to(device)
        # dist.all_reduce(avg_val_denorm_mse_tensor, op=dist.ReduceOp.SUM)
        # avg_val_denorm_mse_sync = avg_val_denorm_mse_tensor.item() / world_size

        # Hacemos el scheduler con la avg_val_loss_sync para que se base en el rendimiento global del modelo
        scheduler.step(avg_val_loss_sync)

        #! === EARLY STOPPING sincronizado ===
        if avg_val_loss_sync < best_val_loss.item():
            best_val_loss = torch.tensor(avg_val_loss_sync).to(device)
            patience_counter = torch.tensor(0).to(device)
            
            if rank == 0: # solo rank 0 guarda el modelo
                torch.save(model.module.state_dict(), model_save_path)
                print(f"Epoch {epoch+1}/{epochs}: val_loss improved to {best_val_loss.item():.9f}, saving model.")
        else:
            patience_counter += 1
            if patience_counter.item() >= early_stopping_patience:
                if rank == 0:
                    print(f"⏹️ Early stopping triggered at epoch {epoch+1}/{epochs}")
                break
        
        #! === LOGGING y guardar HISTORY sincronizado ===
        if rank == 0:
            # now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            # print(f"📅 Current date/time: {now_str}")
            print(f'Epoch {epoch+1}/{epochs}, Sync Val Loss: {avg_val_loss_sync:.9f}, '
                  f'Best Val Loss: {best_val_loss.item():.9f}, '
                  f'Sync Val Denorm MAE: {avg_val_denorm_mae_sync:.9f}, '
                  f'Patience: {patience_counter.item()}/{early_stopping_patience}, '
                  f'lr: {optimizer.param_groups[0]["lr"]:.9f}')

        history['loss_sync'].append(avg_train_loss_sync)
        # history['mse_sync'].append(avg_train_mse_sync)
        # history['mae_sync'].append(avg_train_mae_sync)

        history['val_loss_sync'].append(avg_val_loss_sync)
        # history['val_denorm_loss_sync'].append(avg_val_denorm_loss_sync)
        # history['val_denorm_mse_sync'].append(avg_val_denorm_mse_sync)
        history['val_denorm_mae_sync'].append(avg_val_denorm_mae_sync)

        history['lr'].append(optimizer.param_groups[0]['lr'])

        dist.barrier()

    if rank == 0:
        print(f"✅ Training completed (rank {rank})")
        end_time = time.time()
        elapsed = end_time - start_time
        print("-" * 50)
        print(f"⏱️  Training started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        print(f"⏱️  Training ended at:   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        print(f"⏱️  Total training time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    return history

def plot_training_history(history, save_path='results/training_history'):
    """
    Dibuja y guarda las curvas principales del historial de entrenamiento.

    Args:
        history (dict): Historial devuelto por ``train_model``.
        save_path (str): Prefijo de las rutas de salida.

    Returns:
        None.

    Escribe ``<save_path>_history_plot.png`` y serializa el diccionario en
    ``<save_path>_history.pkl``.
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('PyTorch U-Net Training History', fontsize=16)

    # Loss (denormalized)
    axes[0, 0].plot(history['loss_sync'], label='Training Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss_sync'], label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # MSE (denormalized)
    axes[0, 1].axis('off')
    # axes[0, 1].plot(history['denorm_mse_sync'], label='Training MSE', linewidth=2)
    # axes[0, 1].plot(history['val_denorm_mse_sync'], label='Validation MSE', linewidth=2)
    # axes[0, 1].set_title('Mean Squared Error')
    # axes[0, 1].set_xlabel('Epoch')
    # axes[0, 1].set_ylabel('MSE')
    # axes[0, 1].set_yscale('log')
    # axes[0, 1].legend()
    # axes[0, 1].grid(True, alpha=0.3)

    # MAE (denormalized)
    # axes[1, 0].plot(history['denorm_mae_sync'], label='Training MAE', linewidth=2)
    axes[1, 0].plot(history['val_denorm_mae_sync'], label='Validation MAE', linewidth=2)
    axes[1, 0].set_title('Mean Absolute Error')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MAE')
    axes[1, 0].set_yscale('log')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Learning Rate
    axes[1, 1].plot(history['lr'], linewidth=2, color='red')
    axes[1, 1].set_title('Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_yscale('log')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    fig_path = save_path + '_history_plot.png'
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved training plot to: {fig_path}")

    # Save training history as PKL
    history_path = save_path + '_history.pkl'
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Saved training history to: {history_path}")

    best_epoch = int(np.argmin(history['val_loss_sync']) + 1)
    best_val_loss = min(history['val_loss_sync'])
    print(f"\nBest epoch: {best_epoch} (val_loss_sync: {best_val_loss:.9f})")
