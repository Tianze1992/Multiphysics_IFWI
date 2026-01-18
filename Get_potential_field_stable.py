import torch
import torch.nn.functional as F

def get_potential_field_5_stable(sigma, A, S_v, device):
    nz, nx = sigma.shape
    A = A.to(device)
    S_v = S_v.to(device)

    Potential = torch.linalg.solve(A, S_v) # Suggested to use iterative solver on GPU to solve the equation
    print("this is the shape pf the Potential", Potential.shape)
    n_field = (Potential.squeeze()).shape[-1]
    Potential_padded = F.pad(Potential.reshape(nz-1, nx-2, n_field).permute(2,0,1), pad=(1, 1, 0, 1), mode='replicate')
    Potential_v = Potential_padded.reshape((nz*nx), n_field)
    return Potential_v, Potential_padded

