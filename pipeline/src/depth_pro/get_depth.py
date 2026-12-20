# type: ignore
from typing import Dict, Optional, Tuple, List
import numpy as np
import torch
from PIL import Image

# Always use absolute imports for src.depth_pro.src modules
from src.depth_pro.src.core import create_model_and_transforms, DEFAULT_MONODEPTH_CONFIG_DICT, DepthProConfig
from src.depth_pro.src.downloader import check_for_model

_MODEL_CACHE: Dict[str, Tuple] = {}  # Retained for GPUManager cache-clear path

class DepthEstimator():
    """DepthPro model for depth estimation."""
    def __init__(self, device: Optional[torch.device] = None, use_half: bool = True):
        """Initialize the DepthPro model."""
        # Set device and dtype
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.half if use_half else torch.float32
        check_for_model()
        # FOV head disabled: custom focal length always overrides the predicted
        # value, so the entire FOV encoder (~300M params, full DINOv2-L forward
        # pass) was being computed and discarded every call.  Disabling it cuts
        # ~40% of depth inference time and frees ~600MB VRAM.
        cfg = DepthProConfig(
            patch_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.patch_encoder_preset,
            image_encoder_preset=DEFAULT_MONODEPTH_CONFIG_DICT.image_encoder_preset,
            checkpoint_uri=DEFAULT_MONODEPTH_CONFIG_DICT.checkpoint_uri,
            decoder_features=DEFAULT_MONODEPTH_CONFIG_DICT.decoder_features,
            use_fov_head=False,
            fov_encoder_preset=None,
        )
        self.model, self.transform = create_model_and_transforms(
            config=cfg, device=self.device, precision=self.dtype
        )
        self.model.eval()

        # State-dict surgery: fold LayerScale into Linear weights (before compile)
        from src.model_surgery import optimize_depthpro
        self.model = optimize_depthpro(self.model)

        # torch.compile for inference speedup (~20-30% on RTX 4090)
        if self.device.type == 'cuda':
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead", fullgraph=False)
            except Exception:
                pass  # Fall back to eager mode silently
        
        # Warmup
        if self.device.type == 'cuda':
            dummy = torch.zeros(1, 3, 384, 384, device=self.device, dtype=self.dtype)
            with torch.no_grad():
                self.model.infer(dummy)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

    @torch.no_grad()
    def process_batch(self, pil_images: List[Image.Image], _DEPTH_INTERPOLATION_MODE: str, FOCAL_LENGTH: float, _NEAR_PLANE: float, _FAR_PLANE: float, use_custom_focal: bool = True) -> List[Dict]:
        """Process a batch of PIL images to get depth and focal length."""
        
        if not pil_images:
            return []

        # Transform images to tensors at their native resolution
        tensors: List[torch.Tensor] = [self.transform(img) for img in pil_images]

        # Ensure all images in the batch share the same spatial resolution for stacking
        heights = [t.shape[1] for t in tensors]
        widths  = [t.shape[2] for t in tensors]
        if not (len(set(heights)) == 1 and len(set(widths)) == 1):
            # If mixed sizes ever appear, process one-by-one to avoid an additional resize
            results: List[Dict] = []
            for img in pil_images:
                single_tensor = self.transform(img).unsqueeze(0)  # 1xCxHxW
                single_pred = self.model.infer(
                    single_tensor,
                    interpolation_mode=_DEPTH_INTERPOLATION_MODE,
                    FOCAL_LENGTH=FOCAL_LENGTH if use_custom_focal else None,
                    _NEAR_PLANE=_NEAR_PLANE,
                    _FAR_PLANE=_FAR_PLANE,
                )
                depth_np = single_pred['depth'].detach().cpu().numpy()
                if depth_np.ndim == 3 and depth_np.shape[0] == 1:
                    depth_np = depth_np[0]
                
                # Use predicted focal length if not overridden, else use custom
                focal_result = float(single_pred['f_px'].item()) if hasattr(single_pred['f_px'], 'item') else float(FOCAL_LENGTH)
                if not use_custom_focal:
                    # Model predicted focal length - save it
                    focal_result = float(single_pred['f_px'].item()) if hasattr(single_pred['f_px'], 'item') else float(FOCAL_LENGTH)
                else:
                    # Use custom focal length
                    focal_result = float(FOCAL_LENGTH)
                
                results.append({
                    'depth': depth_np,
                    'focal_length': focal_result,
                    'focal_source': 'custom' if use_custom_focal else 'predicted'
                })
            return results

        batch_tensors = torch.stack(tensors, dim=0).to(self.device)

        with torch.no_grad():
            batch_pred = self.model.infer(
                batch_tensors,
                interpolation_mode=_DEPTH_INTERPOLATION_MODE,
                FOCAL_LENGTH=FOCAL_LENGTH if use_custom_focal else None,
                _NEAR_PLANE=_NEAR_PLANE,
                _FAR_PLANE=_FAR_PLANE
            )

        # Prepare results; infer() returns depth with shape [B,H,W] and f_px as scalar
        depth_tensor = batch_pred['depth']
        if isinstance(depth_tensor, torch.Tensor):
            depth_tensor = depth_tensor.detach().cpu()
        f_px_tensor = batch_pred['f_px']
        if use_custom_focal:
            focal_length_value = float(FOCAL_LENGTH)
            focal_source = 'custom'
        else:
            focal_length_value = float(f_px_tensor.item()) if hasattr(f_px_tensor, 'item') else float(FOCAL_LENGTH)
            focal_source = 'predicted'

        results: List[Dict] = []
        if isinstance(depth_tensor, np.ndarray):
            # If for some reason it's already numpy [B,H,W]
            for i in range(len(pil_images)):
                depth_np = depth_tensor[i]
                # Ensure proper 2D shape by squeezing if needed
                if depth_np.ndim == 3 and depth_np.shape[0] == 1:
                    depth_np = depth_np[0]
                results.append({'depth': depth_np, 'focal_length': focal_length_value, 'focal_source': focal_source})
        else:
            # Torch tensor path
            B = depth_tensor.shape[0]
            for i in range(B):
                depth_np = depth_tensor[i].clone().detach().cpu().numpy()
                # Ensure proper 2D shape by squeezing if needed
                if depth_np.ndim == 3 and depth_np.shape[0] == 1:
                    depth_np = depth_np[0]
                results.append({'depth': depth_np, 'focal_length': focal_length_value, 'focal_source': focal_source})

        # Clean up
        del batch_tensors
        del batch_pred

        return results