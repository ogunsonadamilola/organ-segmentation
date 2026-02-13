# diffusion_utils.py
import torch
import math

# ==================================================
# Beta schedule (linear, stable for segmentation)
# ==================================================
def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

# ==================================================
# Diffusion class (DDPM + DDIM)
# ==================================================
class Diffusion:
    def __init__(self, timesteps=1000, device="cuda"):
        self.timesteps = timesteps
        self.device = device

        self.betas = linear_beta_schedule(timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

    # ==================================================
    # Forward diffusion q(x_t | x_0)
    # ==================================================
    def q_sample(self, x0, t, noise=None):
        """
        x0: ground-truth mask (B,1,H,W)
        t: timestep tensor (B,)
        """
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_ab = self.sqrt_alpha_bar[t][:, None, None, None]
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t][:, None, None, None]

        return sqrt_ab * x0 + sqrt_1mab * noise

    # ==================================================
    # Predict x0 from noise (for DDIM)
    # ==================================================
    def predict_x0(self, xt, t, eps):
        sqrt_ab = self.sqrt_alpha_bar[t][:, None, None, None]
        sqrt_1mab = self.sqrt_one_minus_alpha_bar[t][:, None, None, None]
        return (xt - sqrt_1mab * eps) / sqrt_ab

    # ==================================================
    # DDIM sampling step
    # ==================================================
    def ddim_step(self, model, xt, t, t_prev, cond):
        """
        model: diffusion network
        xt: current noisy mask
        cond: conditioning input (CT + coarse mask)
        """
        eps = model(xt, t, cond)

        x0 = self.predict_x0(xt, t, eps)

        alpha_prev = self.alpha_bar[t_prev][:, None, None, None]
        alpha_t = self.alpha_bar[t][:, None, None, None]

        xt_prev = (
            torch.sqrt(alpha_prev) * x0 +
            torch.sqrt(1 - alpha_prev) * eps
        )
        return xt_prev
